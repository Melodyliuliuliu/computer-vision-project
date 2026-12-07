"""
Core of the activation patching: where activations are read and written, and where the
source activations come from. No Goal Force import here, so the logic can be tested on
CPU with a stand-in model (selftest.py).

Site (same convention as probing/extract_activations.py and probing/steer_run.py)
  L{n}  residual stream ENTERING DiT block n, i.e. a forward PRE-hook on blocks[n] (after
        the ControlNet residual of block n-1). L{len(blocks)} = input of the output head.
  Hooks are installed on the same layer index of BOTH experts (dit = high noise, steps
  0-20 with 50 steps; dit2 = low noise, steps 21-49); only the expert that runs a step
  fires.

One patched model call (per denoising step in --steps, per CFG pass)
  1. capture: run the SAME model call (same expert, timestep, text, image, control
     signal) on the SOURCE latents; the hook at each patched layer stores the source's
     residual stream on the region's tokens.
  2. patch:   run the model call on the generation's own latents; at each patched layer
     the hook overwrites the region's tokens with the stored source tokens.
  The output of 2 is what the sampler uses. Patching at several layers means the region
  is forced to the source state at every one of them.

Sources (what "clean" means)
  gt      the ground-truth video on the flow-matching path of THIS generation's noise:
              x_t = (1 - sigma_t) * z_gt + sigma_t * noise
          noise = the generation's initial noise (pipeline input `noise`), so at step 0
          (sigma = 1) source and generation are identical, and z_gt = VAE(GT video). This
          is exactly how Goal Force was trained (FlowMatchScheduler.add_noise), so the
          source latents are in the training distribution at every sigma.
  seed<K> another seed's generation of the same input (its own trajectory, recorded by
          the baseline stage): failure -> failure control.
  self    the generation's own latents: capture == patch, so the video must equal the
          unpatched baseline (checks the plumbing).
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
        t = kw["timestep"].flatten()[0].float().cpu()
        sigma = float(self.scheduler.sigmas[torch.argmin((self.scheduler.timesteps - t).abs())])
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
    """Pre-hooks on `layers` of every expert in `experts` (lists of blocks modules) plus a
    model_fn wrapper that runs capture-then-patch on the steps in `steps`."""

    def __init__(self, torch, experts, layers, steps, token_idx, source, passes="both",
                 buffer_device=None, dit2=None, log_diff=True):
        self.torch = torch
        self.layers, self.steps, self.passes = list(layers), set(steps), passes
        self.idx_np = np.asarray(token_idx, dtype=np.int64)
        self.idx = {}                                  # device -> LongTensor
        self.source = source
        self.buffer_device = buffer_device             # None = same device as the activation
        self.counter = StepCounter(dit2)
        self.mode, self.buf = None, {}
        self.log_diff = log_diff
        self.diff_log = []                              # per (step, pass, layer): |src - tgt| / |tgt| on region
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
            # patch
            src = self.buf[L].to(device=x.device, dtype=x.dtype)
            if self.log_diff and self.counter.call == 0:
                tgt = x[0].index_select(0, idx).float()
                d = float((src.float() - tgt).norm(dim=-1).mean() / (tgt.norm(dim=-1).mean() + 1e-8))
                self.diff_log.append({"step": self.counter.step, "layer": L, "rel_diff": d})
            x2 = x.clone()
            x2[0].index_copy_(0, idx, src)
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
            try:
                fn(*a, **{**kw, "latents": src_lat})
                missing = [L for L in self.layers if L not in self.buf]
                if missing:
                    raise RuntimeError(f"capture did not reach layers {missing}")
                self.mode = "patch"
                return fn(*a, **kw)
            finally:
                self.mode = None
                self.buf.clear()
        return wrapped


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
    StopSampling after the last step so no full video is generated."""

    def __init__(self, torch, source, steps, scheduler):
        self.torch, self.source, self.scheduler = torch, source, scheduler
        self.steps = sorted(steps)
        self.counter = StepCounter()
        self.pending, self.x0 = {}, {}

    def wrap(self, fn):
        def wrapped(*a, **kw):
            self.counter.update(kw)
            s = self.counter.step
            if s in self.steps:
                x = self.source.latents(s, kw)
                v = fn(*a, **{**kw, "latents": x}).float()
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
        torch = self.torch
        x, v_cond = self.pending.pop(s)
        cfg = float(kw.get("cfg_scale", 5.0))
        v = v_uncond + cfg * (v_cond - v_uncond) if cfg != 1.0 else v_cond
        t = kw["timestep"].flatten()[0].float().cpu()
        sigma = float(self.scheduler.sigmas[torch.argmin((self.scheduler.timesteps - t).abs())])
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
