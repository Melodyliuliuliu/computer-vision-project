"""
CPU self-test of pair patching with a stand-in model (no Goal Force weights needed).

The stand-in mimics what the hooks see in Goal Force: two experts (high noise first),
blocks reading a (1, N, D) residual stream with N = 21 x 30 x 52 tokens in (frame, row,
col) order, a sampler calling model_fn twice per step (cond, uncond) with CFG, and the real
FlowMatchScheduler from goal-force/diffsynth. Generations A and B differ in their
conditioning (as a factual / counterfactual pair) and share the seed.

Checks
  1. recording does not change the run; it stores proj (all tokens) and full (given tokens)
     on exactly the window's steps and passes
  2. self patch (source = own cache), modes speed / rand0 / full, reproduces the run
  3. speed patch B -> A, first patched step: on the region, h @ U equals B's cached value,
     the orthogonal complement is A's own; tokens outside the region are A's; steps before
     the window follow A's trajectory exactly; the run changes
  4. rand mode writes along the random column, not along U
  5. full patch: region tokens equal B's cached activations
  6. passes: cond-only patch leaves the uncond pass untouched
  7. probe readout = probing/check_patch.readout on the pooled stream; with the probe's
     readout along U, a speed patch at the probe's step makes the patched object's readout
     (frames 1-20) equal B's recorded readout, and leaves other objects' readout alone
  8. regions: frame 0 never in a region; shared_objects drops a moved object
  9. plan stage on probing's labels: both directions present, d antisymmetric, |d| >= min

Run:  python experiments/patching/selftest.py
"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "probing"))
from check_patch import readout as cp_readout  # noqa: E402
from common import TOK_H, TOK_W  # noqa: E402
from patcher import ActivationRecorder, CachedPatcher, ProbeReader, install_wrapper  # noqa: E402
from regions import LAT_F, flat_index, object_mask, shared_objects, union_mask  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "flow_match", HERE.parents[1] / "goal-force" / "diffsynth" / "schedulers" / "flow_match.py")
fm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fm)

F, C, D, NB, STEPS, SITE = LAT_F, 4, 8, 6, 12, 3
N = F * TOK_H * TOK_W
WINDOW = [3, 4, 5]                # high-noise steps of the stand-in (boundary below)
PROBE_STEP = 4
torch.manual_seed(0)
FAILS = []


def check(ok, msg):
    print(("[ok] " if ok else "[FAIL] ") + msg)
    if not ok:
        FAILS.append(msg)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(D, D)
        self.mix = nn.Parameter(torch.tensor(0.05))

    def forward(self, x, t):
        return x + torch.tanh(self.lin(x)) * 0.1 + self.mix * x.mean(1, keepdim=True) + 0.001 * t


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(C, D)
        self.blocks = nn.ModuleList([Block() for _ in range(NB)])
        self.head = nn.Linear(D, C)


def model_fn(dit=None, latents=None, timestep=None, cond=1.0, shift=0.0, **kw):
    x = latents.flatten(2).transpose(1, 2)
    h = dit.inp(x) * cond + shift
    t = float(timestep.flatten()[0]) / 1000
    for b in dit.blocks:
        h = b(h, t)
    return dit.head(h).transpose(1, 2).reshape(latents.shape)


class Pipe:
    def __init__(self):
        self.dit, self.dit2 = Expert(), Expert()
        self.scheduler = fm.FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
        self.model_fn = model_fn
        self.lat_log = []

    def __call__(self, seed, shift, cfg_scale=5.0, boundary=0.6):
        self.scheduler.set_timesteps(STEPS, shift=5.0)
        g = torch.Generator().manual_seed(seed)
        lat = torch.randn(1, C, F, TOK_H, TOK_W, generator=g)
        self.lat_log = []
        dit = self.dit
        for i, t in enumerate(self.scheduler.timesteps):
            if t.item() < boundary * 1000:
                dit = self.dit2
            self.lat_log.append(lat.clone())
            ts = t.unsqueeze(0)
            vp = self.model_fn(dit=dit, latents=lat, timestep=ts, cond=1.0, shift=shift)
            vn = self.model_fn(dit=dit, latents=lat, timestep=ts, cond=0.7, shift=shift)
            lat = self.scheduler.step(vn + cfg_scale * (vp - vn), self.scheduler.timesteps[i], lat)
        return lat


class Tap:
    """Records the stream entering blocks[SITE] of the high-noise expert (after earlier hooks)."""

    def __init__(self, pipe):
        self.calls = []
        self.h = pipe.dit.blocks[SITE].register_forward_pre_hook(lambda m, a: self.calls.append(a[0][0].detach().clone()))

    def remove(self):
        self.h.remove()

    def wrap(self, fn):
        return fn


def run(pipe, shift, hooks=()):
    undos = [install_wrapper(pipe, h.wrap) for h in hooks]
    try:
        return pipe(seed=5, shift=shift)
    finally:
        for u in reversed(undos):
            u()
        for h in hooks:
            h.remove()


def steps_hi(pipe):
    pipe.scheduler.set_timesteps(STEPS, shift=5.0)
    return [i for i, t in enumerate(pipe.scheduler.timesteps) if t.item() >= 0.6 * 1000]


def main():
    pipe = Pipe()
    hi = steps_hi(pipe)
    assert set(WINDOW) <= set(hi), (WINDOW, hi)
    SA, SB = 0.0, 0.3                                    # conditioning of A and B
    # basis: U and two random unit directions; probe readout along U
    g = np.random.RandomState(1)
    U = g.randn(D)
    U /= np.linalg.norm(U)
    R = g.randn(2, D)
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    names = ["speed", "rand0", "rand1"]
    B = np.stack([U, R[0], R[1]], 1).astype(np.float32)
    z = {"mean": g.randn(D) * 0.1, "std": np.ones(D), "pca": np.eye(D), "coef": (-0.2 * U)[None], "intercept": np.array([0.3])}

    boxes = {"Obj": (5, 10, 10, 16), "Other": (5, 10, 30, 36)}
    idx = flat_index(object_mask(boxes["Obj"]))
    full_idx = flat_index(union_mask(boxes.values()))

    # 1. record
    base_A = run(pipe, SA)
    lat_A = list(pipe.lat_log)
    recA = ActivationRecorder(torch, pipe.dit.blocks, SITE, WINDOW, B, full_idx, "both", pipe.dit2)
    rdA = ProbeReader(torch, pipe.dit.blocks, SITE, PROBE_STEP, z, boxes, (F, TOK_H, TOK_W), pipe.dit2)
    outA = run(pipe, SA, [recA, rdA])
    check(torch.equal(outA, base_A), "1a recording leaves the run unchanged")
    check(sorted(recA.proj) == sorted(f"{s}_{c}" for s in WINDOW for c in (0, 1)), "1b cached steps x passes = window x both")
    k0 = f"{WINDOW[0]}_0"
    check(recA.proj[k0].shape == (N, 3) and recA.full[k0].shape == (len(full_idx), D), "1c proj all tokens, full on given tokens")
    cacheA = recA.cache({})
    recB = ActivationRecorder(torch, pipe.dit.blocks, SITE, WINDOW, B, full_idx, "both", pipe.dit2)
    rdB = ProbeReader(torch, pipe.dit.blocks, SITE, PROBE_STEP, z, boxes, (F, TOK_H, TOK_W), pipe.dit2)
    run(pipe, SB, [recB, rdB])
    cacheB = recB.cache({})

    # 2. self patch
    for m in ("speed", "rand0", "full"):
        p = CachedPatcher(torch, pipe.dit.blocks, SITE, WINDOW, idx, cacheA, m, names, "both", pipe.dit2)
        out = run(pipe, SA, [p])
        err = float((out - base_A).abs().max())
        check(err < 1e-5, f"2 self patch ({m}) reproduces the run (max |diff| {err:.1e})")

    # 3. speed patch B -> A
    p = CachedPatcher(torch, pipe.dit.blocks, SITE, WINDOW, idx, cacheB, "speed", names, "both", pipe.dit2)
    tap = Tap(pipe)                                      # registered after the patcher: sees the patched stream
    out = run(pipe, SA, [p, tap])
    lat_P = list(pipe.lat_log)
    # tap.calls: 2 per high-noise step; the first patched step's cond pass
    h = tap.calls[2 * WINDOW[0]][idx].float()
    hA = recA_full_at(pipe, SA, WINDOW[0])[idx].float()
    U_t = torch.as_tensor(U, dtype=torch.float32)
    sB = cacheB["proj"][k0][torch.as_tensor(idx), 0]
    check(torch.allclose(h @ U_t, sB, atol=1e-5), "3a region: h @ U = source's cached value")
    Q = lambda a: a - (a @ U_t)[:, None] * U_t[None]  # noqa: E731
    check(torch.allclose(Q(h), Q(hA), atol=1e-5), "3b region: orthogonal complement = target's own")
    outside = np.setdiff1d(np.arange(N), idx)
    hall = tap.calls[2 * WINDOW[0]]
    check(torch.allclose(hall[outside], recA_full_at(pipe, SA, WINDOW[0])[outside], atol=1e-6), "3c tokens outside the region untouched")
    check(all(torch.equal(lat_P[s], lat_A[s]) for s in range(WINDOW[0] + 1)), "3d trajectory before the window = target's")
    check(float((out - base_A).abs().max()) > 1e-4, "3e the patch changes the run")
    check(len(p.diff_log) == len(WINDOW) and all("rel_change" in e for e in p.diff_log), "3f one change entry per patched step")

    # 4. rand mode
    p = CachedPatcher(torch, pipe.dit.blocks, SITE, WINDOW, idx, cacheB, "rand0", names, "both", pipe.dit2)
    tap = Tap(pipe)
    run(pipe, SA, [p, tap])
    h = tap.calls[2 * WINDOW[0]][idx].float()
    r0 = torch.as_tensor(R[0], dtype=torch.float32)
    check(torch.allclose(h @ r0, cacheB["proj"][k0][torch.as_tensor(idx), 1], atol=1e-5)
          and torch.allclose(h @ U_t, hA @ U_t - (hA @ r0 - h @ r0) * float(r0 @ U_t), atol=1e-5),
          "4 rand0 writes along random_U[0] only")

    # 5. full
    p = CachedPatcher(torch, pipe.dit.blocks, SITE, WINDOW, idx, cacheB, "full", names, "both", pipe.dit2)
    tap = Tap(pipe)
    run(pipe, SA, [p, tap])
    pos = np.searchsorted(full_idx, idx)
    check(torch.allclose(tap.calls[2 * WINDOW[0]][idx], cacheB["full"][k0][torch.as_tensor(pos)].float(), atol=1e-6),
          "5 full: region = source's cached activations")

    # 6. cond only
    p = CachedPatcher(torch, pipe.dit.blocks, SITE, WINDOW, idx, cacheB, "speed", names, "cond", pipe.dit2)
    tap = Tap(pipe)
    run(pipe, SA, [p, tap])
    hc, hu = tap.calls[2 * WINDOW[0]], tap.calls[2 * WINDOW[0] + 1]
    hA_u = recA_full_at(pipe, SA, WINDOW[0], call=1)
    check(torch.allclose(hc[idx].float() @ U_t, sB, atol=1e-5) and torch.allclose(hu, hA_u, atol=1e-6),
          "6 passes=cond: cond pass patched, uncond pass untouched (first step)")

    # 7. probe readout
    tok = boxes["Obj"]
    hgA = recA_full_at(pipe, SA, PROBE_STEP).reshape(F, TOK_H, TOK_W, D)
    pooled = hgA[:, tok[0]:tok[1], tok[2]:tok[3]].mean((1, 2)).numpy().astype(np.float64)
    ref = cp_readout(pooled, z).reshape(-1)
    check(np.allclose(rdA.pred["Obj"], ref, atol=1e-4), "7a readout = check_patch.readout on the pooled stream")
    p = CachedPatcher(torch, pipe.dit.blocks, SITE, WINDOW, idx, cacheB, "speed", names, "both", pipe.dit2)
    rd = ProbeReader(torch, pipe.dit.blocks, SITE, PROBE_STEP, z, boxes, (F, TOK_H, TOK_W), pipe.dit2)
    run(pipe, SA, [p, rd])
    got, want = np.array(rd.pred["Obj"][1:]), np.array(rdB.pred["Obj"][1:])
    check(np.allclose(got, want, atol=1e-3), f"7b speed patch: patched object reads like the source (max err {np.abs(got - want).max():.1e})")
    check(not np.allclose(rdA.pred["Obj"][1:], rdB.pred["Obj"][1:], atol=1e-3), "7c A and B read differently (test is not vacuous)")

    # 8. regions
    check(not object_mask(boxes["Obj"])[0].any(), "8a frame 0 in no region")
    ba = {"X": [0.1, 0.2, 0.3, 0.5], "Y": [0.5, 0.6, 0.3, 0.5]}
    bb = {"X": [0.1, 0.2, 0.3, 0.5], "Y": [0.7, 0.8, 0.3, 0.5]}
    check(shared_objects(ba, bb) == ["X"], "8b shared_objects drops a moved object")

    # 9. plan stage
    import patch_run
    with tempfile.TemporaryDirectory() as td:
        patch_run.main(["plan", "--out-dir", td, "--min-diff", "0.1"])
        plan = pd.read_csv(Path(td) / "plan.csv")
        both = plan.groupby(["pair_id", "object"]).d.agg(["count", "sum"])
        check(len(plan) > 0 and (both["count"] == 2).all() and np.allclose(both["sum"], 0, atol=1e-3)
              and (plan.d.abs() >= 0.1).all(), f"9 plan: {len(plan)} rows, both directions, d antisymmetric, |d| >= 0.1")

    print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)


_cache = {}


def recA_full_at(pipe, shift, step, call=0):
    """Unpatched stream at the site for (shift, step, call): all tokens."""
    key = (shift, step, call)
    if key not in _cache:
        tap = Tap(pipe)
        run(pipe, shift, [tap])
        for s in range(len(tap.calls) // 2):
            for c in (0, 1):
                _cache[(shift, s, c)] = tap.calls[2 * s + c]
    return _cache[key]


if __name__ == "__main__":
    main()
