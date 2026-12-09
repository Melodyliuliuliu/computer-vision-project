"""
Core of the pair patching: record a generation's residual stream at the probe's site,
write a cached source into another generation, read the probe. No Goal Force import, so
everything here is tested on CPU with a stand-in model (selftest.py).

Site (as probing/extract_activations.py and probing/steer_run.py)
  hi.L{n}: residual stream ENTERING block n of the high-noise expert (forward PRE-hook on
  pipe.dit.blocks[n], after the ControlNet residual of block n-1). The token sequence is
  (latent frame, row, col) = 21 x 30 x 52, flattened in that order.

Source = another generation's OWN run (cached), not a re-run under this generation's
conditioning: the source activations are exactly what probing read from that generation
(same seed, same pipeline). ActivationRecorder stores, at the site, for every step in the
window and every recorded CFG pass:
  proj[step, pass]   h @ B for every token, B = (D, k) = [U, random_U[0..]]   (tiny)
  full[step, pass]   h on the tokens `full_idx` (the objects to be patched)   (stream dtype, bf16)

CachedPatcher writes the source into the target generation on token set `idx`:
  subspace (basis column j, unit u_j):  h <- h + (s_src - h @ u_j) u_j^T
                                         = h + ((h_src - h) @ u) u^T   (probing/check_patch.patch)
  full:                                 h <- h_src
  self (source = the target's own cache) leaves the run unchanged.

ProbeReader: at hi.L36@s15 (cond pass) pools the stream over each object's first-frame
box per latent frame and applies the probe as probing/check_patch.readout does:
predicted log(1+speed) per object and latent frame. Installed after the patcher, it sees
the patched stream.
"""
from __future__ import annotations

import numpy as np


class StepCounter:
    """Wraps pipe.model_fn. The pipeline calls it once per CFG pass per denoising step
    (cond first, then uncond); a new timestep value = a new step."""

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

    def wrap(self, fn):
        def wrapped(*a, **kw):
            self.update(kw)
            return fn(*a, **kw)
        return wrapped


def install_wrapper(pipe, wrapper_factory):
    """pipe.model_fn = wrapper_factory(original); returns an undo function."""
    orig = pipe.model_fn
    pipe.model_fn = wrapper_factory(orig)

    def undo():
        pipe.model_fn = orig
    return undo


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


def basis_from_npz(z):
    """probing's speed.npz -> (names, (D, k) float32 matrix of unit columns): speed = U, rand<i>."""
    cols = [np.asarray(z["U"], np.float64).reshape(-1)]
    names = ["speed"]
    for i, r in enumerate(np.asarray(z["random_U"], np.float64)):
        cols.append(r.reshape(-1))
        names.append(f"rand{i}")
    B = np.stack([c / np.linalg.norm(c) for c in cols], 1).astype(np.float32)
    return names, B


def _key(step, call):
    return f"{step}_{call}"


class _SiteHook:
    """Pre-hook on one block of the high-noise expert + a step counter."""

    def __init__(self, blocks, layer, steps, passes, dit2=None):
        self.counter = StepCounter(dit2)
        self.steps = set(steps)
        self.passes = passes                       # "cond" or "both"
        self.handle = blocks[layer].register_forward_pre_hook(self._hook)

    def remove(self):
        self.handle.remove()

    def wrap(self, fn):
        return self.counter.wrap(fn)

    def active(self):
        c = self.counter
        return c.step in self.steps and (self.passes == "both" or c.call == 0)


class ActivationRecorder(_SiteHook):
    """Records proj (all tokens, along basis B) and full (tokens full_idx) at the site."""

    def __init__(self, torch, blocks, layer, steps, basis, full_idx=None, passes="both", dit2=None):
        super().__init__(blocks, layer, steps, passes, dit2)
        self.torch = torch
        self.B = torch.as_tensor(basis, dtype=torch.float32)
        self.full_idx = None if full_idx is None or len(full_idx) == 0 else np.asarray(full_idx, np.int64)
        self.proj, self.full = {}, {}

    def _hook(self, module, args):
        if not self.active():
            return None
        torch = self.torch
        x = args[0][0].detach()
        k = _key(self.counter.step, self.counter.call)
        B = self.B.to(x.device)
        self.proj[k] = torch.cat([x[i:i + 8192].float() @ B for i in range(0, x.shape[0], 8192)]).cpu()
        if self.full_idx is not None:
            idx = torch.as_tensor(self.full_idx, device=x.device)
            self.full[k] = x.index_select(0, idx).cpu().clone()          # the stream's dtype (bf16 in Goal Force)
        return None

    def cache(self, meta):
        return {"meta": meta, "proj": self.proj, "full": self.full,
                "full_idx": self.full_idx, "basis": self.B.numpy()}


class CachedPatcher(_SiteHook):
    """Writes a cached source into the generation on tokens idx at the site.
    mode: 'full' or a basis column name (speed, rand<i>)."""

    def __init__(self, torch, blocks, layer, steps, idx, cache, mode, basis_names, passes="cond",
                 dit2=None, log_diff=True):
        super().__init__(blocks, layer, steps, passes, dit2)
        self.torch = torch
        self.idx_np = np.asarray(idx, np.int64)
        self.cache, self.mode = cache, mode
        self.log_diff, self.diff_log = log_diff, []
        if mode == "full":
            fi = cache["full_idx"]
            if fi is None:
                raise ValueError("source cache has no full activations")
            pos = {int(t): i for i, t in enumerate(fi)}
            miss = [int(t) for t in self.idx_np if int(t) not in pos]
            if miss:
                raise ValueError(f"{len(miss)} patch tokens not in the source's full cache")
            self.rows = np.array([pos[int(t)] for t in self.idx_np], np.int64)
            self.j = None
        else:
            if mode not in basis_names:
                raise ValueError(f"mode {mode} not in {basis_names}")
            self.j = basis_names.index(mode)
            self.B = torch.as_tensor(np.asarray(cache["basis"]), dtype=torch.float32)
            got = cache["basis"].shape[1]
            if got != len(basis_names):
                raise ValueError(f"cache basis has {got} columns, expected {len(basis_names)}")

    def _hook(self, module, args):
        if not self.active():
            return None
        torch = self.torch
        k = _key(self.counter.step, self.counter.call)
        if k not in self.cache["proj"]:
            raise RuntimeError(f"source cache has no step {self.counter.step} pass {self.counter.call}")
        x = args[0]
        idx = torch.as_tensor(self.idx_np, device=x.device)
        tgt = x[0].index_select(0, idx)
        t32 = tgt.float()
        if self.mode == "full":
            src = self.cache["full"][k][torch.as_tensor(self.rows)].to(device=x.device)
            new = src.to(x.dtype)
            src32 = src.float()
        else:
            B = self.B.to(x.device)
            u = B[:, self.j]
            s_src = self.cache["proj"][k][torch.as_tensor(self.idx_np), self.j].to(device=x.device)
            s_tgt = (t32 @ B)[:, self.j]                       # same op as the recorder's
            new = (t32 + (s_src - s_tgt)[:, None] * u[None]).to(x.dtype)
            src32 = None
        if self.log_diff and self.counter.call == 0:
            with torch.no_grad():
                den = t32.norm(dim=-1).mean() + 1e-8
                e = {"step": self.counter.step, "rel_change": float((new.float() - t32).norm(dim=-1).mean() / den)}
                if src32 is not None:
                    e["rel_diff"] = float((src32 - t32).norm(dim=-1).mean() / den)
            self.diff_log.append(e)
        x2 = x.clone()
        x2[0].index_copy_(0, idx, new)
        return (x2,) + tuple(args[1:])


class ProbeReader:
    """Probe readout at one site and step (cond pass). Install its hook AFTER a patcher's
    (hooks run in registration order) so it sees the patched stream.
    z: probing's speed.npz (mean, std, pca, coef, intercept). obj_tokens: {object: (r0, r1, c0, c1)}."""

    def __init__(self, torch, blocks, layer, step, z, obj_tokens, grid, dit2=None):
        self.torch, self.step = torch, step
        self.z = {k: np.asarray(z[k], np.float64) for k in ("mean", "std", "pca", "coef", "intercept")}
        self.obj_tokens, self.grid = obj_tokens, grid
        self.counter = StepCounter(dit2)
        self.pred = None
        self.handle = blocks[layer].register_forward_pre_hook(self._hook)

    def remove(self):
        self.handle.remove()

    def wrap(self, fn):
        return self.counter.wrap(fn)

    def predict(self, pooled):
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
            pooled = xg[:, r0:r1, c0:c1].mean((1, 2)).cpu().numpy().astype(np.float64)
            out[o] = [round(float(v), 5) for v in self.predict(pooled)]
        self.pred = out
        return None
