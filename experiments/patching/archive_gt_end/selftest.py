"""
CPU self-test of the patching logic with a stand-in model (no Goal Force weights needed).

The stand-in mimics what the hooks see in Goal Force: two experts (high noise for the
first steps, low noise after), each a stack of blocks reading a (1, N, D) residual stream
with N = 21 x 30 x 52 tokens in (frame, row, col) order, plus an output head; a sampler
that calls model_fn twice per step (cond, then uncond) and combines them with CFG; and
the real FlowMatchScheduler from goal-force/diffsynth.

Checks
  1. source `self` (all blocks on upstream, and head on all) reproduces the unpatched run exactly
  2. GT patch at one block / window: at that block the region equals the GT-path
     activation, tokens outside the region are untouched at that block, and steps
     before the window follow the baseline trajectory exactly
  3. head + region all: the model's prediction equals the source's prediction
  4. trajectory source = the recorded latents of another seed
  5. X0Probe recovers z_gt exactly when the model is a perfect denoiser toward z_gt
  6. subspace patch (mode speed / rand): along U the region takes the source's value,
     the orthogonal complement and every token outside the region stay the generation's
     (the identities of probing/check_patch.py)
  7. probe readout: equals probing/check_patch.readout on the object-pooled stream; the
     capture pass is tagged `source`; a patch along the probe's own readout direction
     makes the patched objects read like the source (frames 1-20)
  8. regions: disjoint, frame 0 empty

Run:  python experiments/patching/selftest.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "probing"))
from check_patch import identity_errors, readout as cp_readout  # noqa: E402
from common import GF_EXP, TOK_H, TOK_W, box_to_tokens, load_jobs  # noqa: E402
from patcher import (GTPathSource, Patcher, ProbeReader, SelfSource, StopSampling,  # noqa: E402
                     TrajectoryRecorder, TrajectorySource, X0Probe, install_wrapper)
from regions import build_regions, chain_order, flat_index  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "flow_match", HERE.parents[2] / "goal-force" / "diffsynth" / "schedulers" / "flow_match.py")
fm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fm)

F, C, D, NB, STEPS = 21, 4, 8, 6, 12
N = F * TOK_H * TOK_W
torch.manual_seed(0)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(D, D)
        self.mix = nn.Parameter(torch.tensor(0.05))

    def forward(self, x, t):
        # token-local update + a global (attention-like) term so that tokens interact
        return x + torch.tanh(self.lin(x)) * 0.1 + self.mix * x.mean(1, keepdim=True) + 0.001 * t


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(D, C)

    def forward(self, x, t):
        return self.lin(x)


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(C, D)
        self.blocks = nn.ModuleList([Block() for _ in range(NB)])
        self.head = Head()


def model_fn(dit=None, latents=None, timestep=None, cond=1.0, **kw):
    x = latents.flatten(2).transpose(1, 2)                # (1, N, C), (f, h, w) order
    h = dit.inp(x) * cond
    t = float(timestep.flatten()[0]) / 1000
    for b in dit.blocks:
        h = b(h, t)
    v = dit.head(h, t)
    return v.transpose(1, 2).reshape(latents.shape)


class Pipe:
    def __init__(self):
        self.dit, self.dit2 = Expert(), Expert()
        self.scheduler = fm.FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
        self.model_fn = model_fn

    def __call__(self, seed, cfg_scale=5.0, boundary=0.875):
        self.scheduler.set_timesteps(STEPS, shift=5.0)
        g = torch.Generator().manual_seed(seed)
        noise = torch.randn(1, C, F, TOK_H, TOK_W, generator=g)
        lat = noise.clone()
        dit = self.dit
        for i, t in enumerate(self.scheduler.timesteps):
            if t.item() < boundary * 1000:
                dit = self.dit2
            ts = t.unsqueeze(0)
            vp = self.model_fn(dit=dit, latents=lat, timestep=ts, cond=1.0, noise=noise, cfg_scale=cfg_scale)
            vn = self.model_fn(dit=dit, latents=lat, timestep=ts, cond=0.7, noise=noise, cfg_scale=cfg_scale)
            v = vn + cfg_scale * (vp - vn)
            lat = self.scheduler.step(v, self.scheduler.timesteps[i], lat)
        return lat


def experts(pipe):
    return [(pipe.dit.blocks, pipe.dit.head), (pipe.dit2.blocks, pipe.dit2.head)]


def run(pipe, seed, wrapper=None):
    undo = install_wrapper(pipe, wrapper) if wrapper else (lambda: None)
    try:
        with torch.no_grad():
            return pipe(seed)
    finally:
        undo()


class Spy:
    """Records the input of one block at one step (cond pass) of whatever model runs."""

    def __init__(self, pipe, layer, step):
        self.layer, self.step, self.counter_step, self.call, self.last = layer, step, -1, 0, None
        self.seen = []
        self.h = [pipe.dit.blocks[layer].register_forward_pre_hook(self.fn),
                  pipe.dit2.blocks[layer].register_forward_pre_hook(self.fn)]

    def fn(self, m, args):
        self.seen.append(args[0][0].detach().clone())

    def remove(self):
        for h in self.h:
            h.remove()


def main():
    torch.set_grad_enabled(False)
    job = {j["gen_id"]: j for j in load_jobs(GF_EXP / "rerender" / "inputs_P1")}["straight_domino_line__factual__rr"]
    regions, info = build_regions(job["boxes"])
    up = flat_index(regions["upstream"])
    allr = flat_index(regions["all"])
    pipe = Pipe()
    z_gt = torch.randn(1, C, F, TOK_H, TOK_W) * 0.5
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'ok' if cond else 'FAIL'}] {name} {detail}")

    base = run(pipe, 5)

    # 1. self source
    for layers, idx, label in ((list(range(NB)), up, "all blocks, upstream"), ([NB], allr, "head, all")):
        p = Patcher(torch, experts(pipe), layers, range(STEPS), idx, SelfSource(), dit2=pipe.dit2)
        out = run(pipe, 5, p.wrap)
        p.remove()
        check(f"self source ({label}) reproduces the baseline exactly", torch.equal(out, base))

    # 2. GT patch at one block / window
    L, W = 3, [4, 5]
    rec = TrajectoryRecorder(dit2=pipe.dit2)
    run(pipe, 5, rec.wrap)
    p = Patcher(torch, experts(pipe), [L], W, up, GTPathSource(torch, z_gt, pipe.scheduler), dit2=pipe.dit2)
    seen_patched = []

    def spy_after(m, args):            # registered after the patcher's hook: sees the patched input
        if p.mode == "patch" and p.counter.step == W[0] and p.counter.call == 0:
            seen_patched.append(args[0][0].clone())
    hs = [pipe.dit.blocks[L].register_forward_pre_hook(spy_after), pipe.dit2.blocks[L].register_forward_pre_hook(spy_after)]
    rec2 = TrajectoryRecorder(dit2=pipe.dit2)
    run(pipe, 5, lambda fn: rec2.wrap(p.wrap(fn)))
    p.remove()
    for h in hs:
        h.remove()
    # reference activations at block L, step W[0]: GT path (source) and the generation's own latents
    lat_gen = rec2.traj[W[0]]
    noise = torch.randn(1, C, F, TOK_H, TOK_W, generator=torch.Generator().manual_seed(5))
    pipe.scheduler.set_timesteps(STEPS, shift=5.0)
    sig = float(pipe.scheduler.sigmas[W[0]])
    x_gt = (1 - sig) * z_gt + sig * noise
    t = pipe.scheduler.timesteps[W[0]].unsqueeze(0)
    dit = pipe.dit if t.item() >= 875 else pipe.dit2
    ref = {}
    for name, lat in (("gt", x_gt), ("gen", lat_gen)):
        s = Spy(pipe, L, W[0])
        model_fn(dit=dit, latents=lat, timestep=t, cond=1.0)
        s.remove()
        ref[name] = s.seen[0]
    hp = seen_patched[0]
    mask = np.zeros(N, bool)
    mask[up] = True
    check("patched block input equals the GT-path activation on the region",
          torch.allclose(hp[mask], ref["gt"][mask], atol=1e-6))
    check("patched block input is untouched outside the region",
          torch.allclose(hp[~mask], ref["gen"][~mask], atol=1e-6))
    check("steps before the window follow the baseline trajectory exactly",
          all(torch.equal(rec2.traj[s], rec.traj[s]) for s in range(W[0] + 1)))
    check("the step after the window differs from the baseline",
          not torch.equal(rec2.traj[W[-1] + 1], rec.traj[W[-1] + 1]))
    check("rel_diff logged for every patched (step, layer)", len(p.diff_log) == len(W))

    # 3. head + all = source prediction
    preds = {}

    def grab(tag):
        def factory(fn):
            def w(*a, **kw):
                out = fn(*a, **kw)
                if kw.get("cond") == 1.0:
                    preds.setdefault(tag, []).append(out.clone())
                return out
            return w
        return factory
    src7 = TrajectoryRecorder(dit2=pipe.dit2)
    run(pipe, 7, src7.wrap)
    p = Patcher(torch, experts(pipe), [NB], [6], allr, TrajectorySource("seed7", src7.traj), dit2=pipe.dit2)
    rec3 = TrajectoryRecorder(dit2=pipe.dit2)
    run(pipe, 5, lambda fn: rec3.wrap(grab("patched")(p.wrap(fn))))
    p.remove()
    t6 = pipe.scheduler.timesteps[6].unsqueeze(0)
    dit6 = pipe.dit if t6.item() >= 875 else pipe.dit2
    v_src = model_fn(dit=dit6, latents=src7.traj[6], timestep=t6, cond=1.0)
    v_pat = preds["patched"][6]
    fr = np.zeros((F, TOK_H, TOK_W), bool)
    fr[1:] = True
    m5 = torch.as_tensor(fr)[None, None].expand_as(v_src)
    check("head + all: prediction equals the source's (frames 1-20)", torch.allclose(v_pat[m5], v_src[m5], atol=1e-6))
    # 4. trajectory source used the other seed's latents
    check("trajectory source differs from the generation's own latents",
          not torch.equal(src7.traj[6], rec3.traj[6]))

    # 5. X0Probe with a perfect denoiser toward z_gt
    sched = pipe.scheduler

    def perfect(dit=None, latents=None, timestep=None, noise=None, **kw):
        return noise - z_gt                       # v = noise - x0 on the GT path

    pipe.model_fn = perfect
    probe = X0Probe(torch, GTPathSource(torch, z_gt, sched), [2, 5], sched)
    try:
        run(pipe, 5, probe.wrap)
    except StopSampling:
        pass
    pipe.model_fn = model_fn
    check("X0Probe: x0_hat == z_gt for a perfect denoiser",
          all(torch.allclose(probe.x0[s]["x0_hat"], z_gt, atol=1e-5) for s in (2, 5)))

    # 6. subspace patch
    U = torch.randn(D, 1)
    U = U / U.norm()
    L6, W6 = 2, [3, 4]
    rec_b = TrajectoryRecorder(dit2=pipe.dit2)
    run(pipe, 5, rec_b.wrap)
    p = Patcher(torch, experts(pipe), [L6], W6, up, GTPathSource(torch, z_gt, pipe.scheduler), basis=U, dit2=pipe.dit2)
    seen6 = []

    def spy6(m, args):
        if p.mode == "patch" and p.counter.step == W6[0] and p.counter.call == 0:
            seen6.append(args[0][0].clone())
    hs = [pipe.dit.blocks[L6].register_forward_pre_hook(spy6), pipe.dit2.blocks[L6].register_forward_pre_hook(spy6)]
    run(pipe, 5, p.wrap)
    p.remove()
    for h in hs:
        h.remove()
    t6_ = pipe.scheduler.timesteps[W6[0]].unsqueeze(0)
    dit6_ = pipe.dit if t6_.item() >= 875 else pipe.dit2
    sig6 = float(pipe.scheduler.sigmas[W6[0]])
    x_gt6 = (1 - sig6) * z_gt + sig6 * noise
    ref6 = {}
    for name, lat in (("gt", x_gt6), ("gen", rec_b.traj[W6[0]])):
        sp = Spy(pipe, L6, W6[0])
        model_fn(dit=dit6_, latents=lat, timestep=t6_, cond=1.0)
        sp.remove()
        ref6[name] = sp.seen[0]
    pat = seen6[0]
    err = identity_errors(ref6["gen"][mask].numpy(), ref6["gt"][mask].numpy(), pat[mask].numpy(), U.numpy())
    check("subspace patch: component along U = source's, complement = generation's",
          err["subspace_matches_cf"] < 1e-5 and err["complement_matches_orig"] < 1e-5,
          f"({err['subspace_matches_cf']:.1e}, {err['complement_matches_orig']:.1e})")
    check("subspace patch: tokens outside the region untouched", torch.allclose(pat[~mask], ref6["gen"][~mask], atol=1e-6))

    # 7. probe readout
    K = 4
    zprobe = {"mean": np.random.default_rng(1).normal(size=D), "std": np.random.default_rng(2).uniform(0.5, 2, D),
              "pca": np.linalg.qr(np.random.default_rng(3).normal(size=(D, K)))[0].T,
              "coef": np.random.default_rng(4).normal(size=(1, K)), "intercept": np.array([0.3])}
    chain = chain_order(job["boxes"])
    obj_tok = {o: box_to_tokens(job["boxes"][o]) for o in chain}
    LR, SR = 4, 3

    def pooled_readout(h):
        hg = h.reshape(F, TOK_H, TOK_W, D).double().numpy()
        return {o: cp_readout(hg[:, r0:r1, c0:c1].mean((1, 2)), zprobe).reshape(-1) for o, (r0, r1, c0, c1) in obj_tok.items()}

    rd = ProbeReader(torch, experts(pipe), LR, SR, zprobe, obj_tok, (F, TOK_H, TOK_W), dit2=pipe.dit2)
    rec7 = TrajectoryRecorder(dit2=pipe.dit2)
    run(pipe, 5, lambda fn: rd.wrap(rec7.wrap(fn)))
    rd.remove()
    tR = pipe.scheduler.timesteps[SR].unsqueeze(0)
    ditR = pipe.dit if tR.item() >= 875 else pipe.dit2
    sp = Spy(pipe, LR, SR)
    model_fn(dit=ditR, latents=rec7.traj[SR], timestep=tR, cond=1.0)
    sp.remove()
    exp_gen = pooled_readout(sp.seen[0])
    got = rd.summary()["gen"]
    check("probe readout == check_patch.readout on object-pooled stream",
          len(rd.records) == 1 and all(np.allclose(got[o], exp_gen[o], atol=1e-4) for o in chain))
    # patch along the probe's own readout direction at its site: patched objects read like the source
    w = (zprobe["pca"].T @ zprobe["coef"].T) / zprobe["std"][:, None]
    Uw = torch.as_tensor(w / np.linalg.norm(w), dtype=torch.float32)
    p = Patcher(torch, experts(pipe), [LR], [SR], up, GTPathSource(torch, z_gt, pipe.scheduler), basis=Uw, dit2=pipe.dit2)
    rd = ProbeReader(torch, experts(pipe), LR, SR, zprobe, obj_tok, (F, TOK_H, TOK_W), dit2=pipe.dit2)
    p.reader = rd
    run(pipe, 5, lambda fn: rd.wrap(p.wrap(fn)))
    p.remove()
    rd.remove()
    sm = rd.summary()
    check("probe readout: tags gen and source recorded", set(sm) == {"gen", "source"})
    ups = [o for o in chain[:-1]]
    check("patch along the readout direction: upstream dominoes read like the source (frames 1-20)",
          all(np.allclose(sm["gen"][o][1:], sm["source"][o][1:], atol=1e-3) for o in ups))
    check("... and the end domino does not", not np.allclose(sm["gen"][chain[-1]][1:], sm["source"][chain[-1]][1:], atol=1e-3))

    # 8. regions
    r = regions
    check("regions disjoint (upstream / end)", not (r["upstream"] & r["end"]).any())
    check("frame 0 is in no region", not any(v[0].any() for v in r.values()))
    print(info["n_tokens"])
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
