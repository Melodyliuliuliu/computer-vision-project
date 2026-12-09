"""
Core of the activation patching: where activations are read and written, where the source
activations come from, and the probe readout. No Goal Force import here, so the logic can
be tested on CPU with a stand-in model (selftest.py).

Site (same convention as probing/extract_activations.py and probing/steer_run.py)
  L{n}  residual stream ENTERING DiT block n, i.e. a forward PRE-hook on blocks[n] (after
        the ControlNet residual of block n-1). L{len(blocks)} = input of the output head.
  Hooks are installed on the same layer index of BOTH experts (dit = high noise, steps
  0-20 with 50 steps; dit2 = low noise, steps 21-49); only the expert that runs fires.

One patched model call (per denoising step in the window, per CFG pass)
  1. capture: run the SAME model call (expert, timestep, text, image, control signal) on
     the SOURCE latents; the hook at each patched layer stores the source's residual
     stream on the region's tokens.
  2. patch:   run the model call on the generation's own latents; at each patched layer
     the hook rewrites the region's tokens:
        full       h <- h_src
        subspace   h <- h + ((h_src - h) @ U) @ U.T      (= probing/check_patch.py: patch)
                   U = probing's speed direction (mode `speed`) or one of its random unit
                   directions (mode `rand<i>`): only the component along U comes from the
                   source; the other 5119 dimensions stay the generation's own.
  The output of 2 is what the sampler uses.

Sources (what "clean" means)
  gt      the ground-truth video on the flow-matching path of THIS generation's noise:
              x_t = (1 - sigma_t) * z_gt + sigma_t * noise
          noise = the generation's initial noise (pipeline input `noise`); z_gt = VAE(GT
          video). This is how Goal Force was trained (FlowMatchScheduler.add_noise), and at
          step 0 (sigma = 1) source and generation coincide.
  seed<K> another seed's generation of the same input (trajectory from the baseline
          stage): failure -> failure control.
  self    the generation's own latents: capture == patch, the video must not change.

Probe readout (ProbeReader)
  At the probe's site (hi.L36, step 15, cond pass, from probing's speed.json) the residual
  stream is pooled over each object's first-frame box per latent frame - the `obj`
  pooling of probing/extract_activations.py - and passed through the probe exactly as
  probing/check_patch.readout does ((h - mean)/std -> PCA -> linear): predicted
  log(1+speed) per object and latent frame. Every forward through the site is recorded
  with a tag: `gen` (the generation, after any patch at that site), `source` (a patch's
  capture pass), `gt` (the GT path, check-gt stage).
"""
from __future__ import annotations

import numpy as np


class StepCounter:
    """Wraps pipe.model_fn. The pipeline calls it once per CFG pass per denoising step
    (cond first, then uncond), so a new timestep value = a new step."""

    def __init__(self, dit2=None):
        self.dit2 = dit2
        self.step, self.call, self.last_t = -1, 0, None
        self.step_info = {}

    def update(self, kw):
        t = float(kw["timestep"].flatten()[0])
        if t != self.last_t:
            self.step, self.call, self.last_t = self.step + 1, 0, t
            expert = "lo" if (self.dit2 is not None and kw.get("dit") is self.dit2) else "hi"
            self.step_info[self.step] = {"timestep": t, "expert": expert}
        else:
            self.call += 1


def install_wrapper(pipe, wrapper_factory):
    """pipe.model_fn = wrapper_factory(original); returns an undo function."""
    orig = pipe.model_fn
    pipe.model_fn = wrapper_factory(orig)

    def undo():
        pipe.model_fn = orig
    return undo


def sigma_at(torch, scheduler, timestep):
    t = timestep.flatten()[0].float().cpu()
    return float(scheduler.sigmas[torch.argmin((scheduler.timesteps - t).abs())])


class GTPathSource:
    """x_t = (1 - sigma_t) z_gt + sigma_t noise, sigma_t from the pipeline's scheduler."""
    name = "gt"

    def __init__(self, torch, z_gt, scheduler):
        self.torch, self.z_gt, self.scheduler = torch, z_gt, scheduler

    def latents(self, step, kw):
        torch = self.torch
        noise = kw.get("noise")
        if noise is None:
            raise RuntimeError("model_fn got no `noise` kwarg; cannot build the GT path")
        sigma = sigma_at(torch, self.scheduler, kw["timestep"])
        lat = kw["latents"]
        z = self.z_gt.to(device=lat.device, dtype=torch.float32)
        if z.shape != lat.shape:
            raise RuntimeError(f"GT latent shape {tuple(z.shape)} != generation latent shape {tuple(lat.shape)}")
        x = (1 - sigma) * z + sigma * noise.to(device=lat.device, dtype=torch.float32)
        return x.to(lat.dtype)


class TrajectorySource:
    """Latents of a recorded generation, step by step (cond-pass input of each step)."""

    def __init__(self, name, traj):
        self.name, self.traj = name, traj

    def latents(self, step, kw):
        lat = kw["latents"]
        return self.traj[step].to(device=lat.device, dtype=lat.dtype)


class SelfSource:
    name = "self"

    def latents(self, step, kw):
        return kw["latents"]


class Patcher:
    """Pre-hooks on `layers` of every expert in `experts` (list of (blocks, head)) plus a
    model_fn wrapper that runs capture-then-patch on the steps in `steps`.
    basis: None (full patch) or a (D, r) tensor with orthonormal columns (subspace patch).
    reader: a ProbeReader whose tag is set to `source` during the capture pass."""

    def __init__(self, torch, experts, layers, steps, token_idx, source, passes="both",
                 basis=None, buffer_device=None, dit2=None, reader=None, log_diff=True):
        self.torch = torch
        self.layers, self.steps, self.passes = list(layers), set(steps), passes
        self.idx_np = np.asarray(token_idx, dtype=np.int64)
        self.idx = {}
        self.source = source
        self.basis = basis
        self.buffer_device = buffer_device             # None = same device as the activation
        self.counter = StepCounter(dit2)
        self.reader = reader
        self.mode, self.buf = None, {}
        self.log_diff = log_diff
        self.diff_log = []
        self.handles = []
        for blocks, head in experts:
            nb = len(blocks)
            for L in self.layers:
                if L < nb:
                    mod = blocks[L]
                elif L == nb and head is not None:
                    mod = head
                else:
                    raise ValueError(f"layer {L} out of range (blocks: {nb})")
                self.handles.append(mod.register_forward_pre_hook(self._hook(L)))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _idx(self, device):
        k = str(device)
        if k not in self.idx:
            self.idx[k] = self.torch.as_tensor(self.idx_np, device=device)
        return self.idx[k]

    def _hook(self, L):
        def fn(module, args):
            if self.mode is None:
                return None
            x = args[0]
            idx = self._idx(x.device)
            if self.mode == "capture":
                v = x[0].index_select(0, idx).detach()
                self.buf[L] = v.to(self.buffer_device) if self.buffer_device is not None else v.clone()
                return None
            src = self.buf[L].to(device=x.device)
            tgt = x[0].index_select(0, idx)
            t32 = tgt.float()
            if self.basis is None:
                new = src.to(x.dtype)
            else:
                U = self.basis.to(device=x.device, dtype=self.torch.float32)
                new = (t32 + ((src.float() - t32) @ U) @ U.T).to(x.dtype)
            if self.log_diff and self.counter.call == 0:
                den = t32.norm(dim=-1).mean() + 1e-8
                self.diff_log.append({"step": self.counter.step, "layer": L,
                                      "rel_diff": float((src.float() - t32).norm(dim=-1).mean() / den),
                                      "rel_change": float((new.float() - t32).norm(dim=-1).mean() / den)})
            x2 = x.clone()
            x2[0].index_copy_(0, idx, new)
            return (x2,) + tuple(args[1:])
        return fn

    def wrap(self, fn):
        def wrapped(*a, **kw):
            self.counter.update(kw)
            active = self.counter.step in self.steps and (self.passes == "both" or self.counter.call == 0)
            if not active:
                return fn(*a, **kw)
            src_lat = self.source.latents(self.counter.step, kw)
            self.mode = "capture"
            if self.reader is not None:
                self.reader.tag = "source"
            try:
                fn(*a, **{**kw, "latents": src_lat})
                missing = [L for L in self.layers if L not in self.buf]
                if missing:
                    raise RuntimeError(f"capture did not reach layers {missing}")
                self.mode = "patch"
                if self.reader is not None:
                    self.reader.tag = "gen"
                return fn(*a, **kw)
            finally:
                self.mode = None
                self.buf.clear()
                if self.reader is not None:
                    self.reader.tag = "gen"
        return wrapped


class ProbeReader:
    """Reads the probe at one site and step (cond pass) on every forward through it,
    tagged gen / source / gt. Install its wrapper OUTERMOST (it counts the pipeline's
    calls) and its hook AFTER the Patcher's (so it sees the patched stream).
    z: mean (D,), std (D,), pca (K, D), coef (1, K), intercept (1,) - probing's speed.npz.
    obj_tokens: {object: (r0, r1, c0, c1)} token box; grid = (F, TOK_H, TOK_W)."""

    def __init__(self, torch, experts, layer, step, z, obj_tokens, grid, expert="hi", dit2=None):
        self.torch, self.layer, self.step = torch, layer, step
        self.z = {k: np.asarray(z[k], np.float64) for k in ("mean", "std", "pca", "coef", "intercept")}
        self.obj_tokens, self.grid = obj_tokens, grid
        self.counter = StepCounter(dit2)
        self.tag = "gen"
        self.records = []
        blocks, head = experts[0] if expert == "hi" else experts[1]
        mod = blocks[layer] if layer < len(blocks) else head
        self.handle = mod.register_forward_pre_hook(self._hook)

    def remove(self):
        self.handle.remove()

    def predict(self, pooled):
        """pooled (n, D) raw activations -> probe output (n,), as check_patch.readout."""
        z = self.z
        f = ((pooled - z["mean"]) / z["std"]) @ z["pca"].T
        return (f @ z["coef"].T + z["intercept"]).reshape(-1)

    def _hook(self, module, args):
        if self.counter.step != self.step or self.counter.call != 0:
            return None
        x = args[0][0]
        F, Hh, Ww = self.grid
        if x.shape[0] != F * Hh * Ww:
            raise RuntimeError(f"probe site has {x.shape[0]} tokens, expected {F * Hh * Ww}")
        xg = x.detach().float().reshape(F, Hh, Ww, -1)
        out = {}
        for o, (r0, r1, c0, c1) in self.obj_tokens.items():
            pooled = xg[:, r0:r1, c0:c1].mean((1, 2)).cpu().numpy().astype(np.float64)   # (F, D)
            out[o] = [round(float(v), 5) for v in self.predict(pooled)]
        self.records.append({"tag": self.tag, "step": self.counter.step, "pred_log_speed": out})
        return None

    def wrap(self, fn):
        def wrapped(*a, **kw):
            self.counter.update(kw)
            return fn(*a, **kw)
        return wrapped

    def summary(self):
        """{tag: {object: probe prediction per latent frame}} (first record of each tag)."""
        out = {}
        for r in self.records:
            out.setdefault(r["tag"], r["pred_log_speed"])
        return out


class TrajectoryRecorder:
    """model_fn wrapper that stores the latents entering every step (cond pass)."""

    def __init__(self, dit2=None, steps=None):
        self.counter = StepCounter(dit2)
        self.steps = None if steps is None else set(steps)
        self.traj = {}

    def wrap(self, fn):
        def wrapped(*a, **kw):
            self.counter.update(kw)
            s = self.counter.step
            if self.counter.call == 0 and (self.steps is None or s in self.steps):
                self.traj[s] = kw["latents"].detach().to("cpu").clone()
            return fn(*a, **kw)
        return wrapped


class StopSampling(Exception):
    pass


class X0Probe:
    """For the GT check: at each step in `steps`, run both CFG passes on the GT-path
    latents, combine them with the pipeline's cfg_scale and store the predicted clean
    latent x0_hat = x_t - sigma_t * v (flow matching: v = noise - x0). Raises
    StopSampling after the last step so no full video is generated.
    reader: a ProbeReader whose tag is set to `gt` during the GT-path forwards."""

    def __init__(self, torch, source, steps, scheduler, reader=None):
        self.torch, self.source, self.scheduler, self.reader = torch, source, scheduler, reader
        self.steps = sorted(steps)
        self.counter = StepCounter()
        self.pending, self.x0 = {}, {}

    def wrap(self, fn):
        def wrapped(*a, **kw):
            self.counter.update(kw)
            s = self.counter.step
            if s in self.steps:
                x = self.source.latents(s, kw)
                if self.reader is not None:
                    self.reader.tag = "gt"
                try:
                    v = fn(*a, **{**kw, "latents": x}).float()
                finally:
                    if self.reader is not None:
                        self.reader.tag = "gen"
                if self.counter.call == 0:
                    self.pending[s] = (x.float(), v)
                    if kw.get("cfg_scale", 5.0) == 1.0:
                        self._finish(s, v, kw)
                else:
                    self._finish(s, v, kw)
            elif s > self.steps[-1]:
                raise StopSampling
            return fn(*a, **kw)
        return wrapped

    def _finish(self, s, v_uncond, kw):
        x, v_cond = self.pending.pop(s)
        cfg = float(kw.get("cfg_scale", 5.0))
        v = v_uncond + cfg * (v_cond - v_uncond) if cfg != 1.0 else v_cond
        sigma = sigma_at(self.torch, self.scheduler, kw["timestep"])
        self.x0[s] = {"sigma": sigma, "x0_hat": (x - sigma * v).cpu()}


def parse_range(s):
    """'10-20' or '10,12,15' or '0-4,8' -> sorted list of ints."""
    out = set()
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(out)
