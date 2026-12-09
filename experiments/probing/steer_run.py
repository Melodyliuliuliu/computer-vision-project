"""
Steer Goal Force along the probed speed direction and save the resulting videos.

One model load, several conditions. In each condition a forward PRE-hook on block L
(default 36) of the high-noise expert adds

    delta = alpha * scale * d

to the residual stream entering that block, only
  * at denoising steps --steps (default 10-20, all high-noise expert),
  * in the conditional pass of classifier-free guidance (--passes cond, the pass the probe
    was trained on; `both` also changes the unconditional pass),
  * on the tokens of ONE object's first-frame box (the same box the probe pooled over),
    in latent frames --frames (default 1-20; frame 0 is the clean first frame, which the
    sampler writes back every step).

Directions d (unit vectors, from the subspace .npz):
  readout   readout / |readout|: raises the probe's speed prediction (note: the file's U
            points the other way, toward LOWER speed)
  randomK   random_U[K] (K = 0..9): control direction of the same length
Scale: alpha is in label standard deviations. scale = SD(log(1+speed)) / |readout|, so a
shift of alpha raises the probe's prediction by alpha SDs if the model kept it (2.58 for
results_rr/subspaces_speed_L36/speed.npz).

Conditions: comma-separated `direction:alpha[@Object]`, e.g.
    readout:0                 baseline (hook installed, nothing added)
    readout:2                 +2 SD of speed on the force-receiving object (the CSV trigger)
    random0:2                 same length, random direction
    readout:2@Domino_Purple   positive control on another object
The object defaults to the generation's trigger (the object the force is applied to).

Each condition writes <video-dir>/<stem>.mp4 and <log-dir>/<stem>.json, stem =
<gen_id>__steer_<direction>_a<alpha>_<object>__seed<seed>. The log has, for every hooked
step: the probe's prediction for every object before and after the shift (so you can see
the shift the model actually received; bf16 rounds small changes), the target region's mean
token norm and |delta|, and the expert that ran the step.

Sweep (the dose-response set-up, as probing: all four scenes' factual generations, seed 5):
    --gen-ids factual            the four <scene>__factual__rr generations (or explicit gen ids)
    --alphas 0,1,2,4 --directions readout,random0 [--objects Obj ...]
  builds readout:0 once and direction:alpha for every alpha > 0, on the trigger (or each of
  --objects). --conditions, if given, replaces the sweep.

Usage (goalforce env, AutoDL / any CUDA machine with goal-force/ weights):
    python experiments/probing/steer_run.py --gen-ids factual --alphas 0,1,2,4 \
        --directions readout,random0 \
        --video-dir /root/autodl-tmp/steer/videos --log-dir /root/autodl-tmp/steer/logs
    python experiments/probing/steer_run.py \
        --gen-id straight_domino_line__move__edit_012_obj03__cf__rr \
        --conditions readout:0,readout:2,random0:2,readout:2@Domino_Purple \
        --video-dir /root/autodl-tmp/steer/videos --log-dir /root/autodl-tmp/steer/logs
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import GF_EXP, GOAL_FORCE, NUM_FRAMES, TOK_H, TOK_W, box_to_tokens, load_jobs  # noqa: E402

DEFAULT_SUBSPACE = HERE / "results_rr" / "subspaces_speed_L36" / "speed.npz"
DEFAULT_LABELS = HERE / "results_rr" / "labels" / "object_frames.csv"
COND_RE = re.compile(r"^(readout|random\d+):(-?\d+(?:\.\d+)?)(?:@(.+))?$")


def parse_range(s):
    """'10-20' or '10,12,15' -> sorted list of ints."""
    out = set()
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(out)


def parse_conditions(spec):
    conds = []
    for c in spec.split(","):
        m = COND_RE.match(c.strip())
        if not m:
            raise SystemExit(f"bad condition '{c}': use direction:alpha[@Object], direction = readout or randomK")
        conds.append({"direction": m.group(1), "alpha": float(m.group(2)), "object": m.group(3)})
    return conds


def load_probe(path, labels_csv, scale=None):
    d = np.load(path)
    r = d["readout"][:, 0].astype(np.float64)
    probe = {"readout": r, "mean": d["mean"].astype(np.float64), "intercept": float(d["intercept"][0]),
             "random_U": d["random_U"][:, :, 0].astype(np.float64), "U": d["U"][:, 0].astype(np.float64)}
    if scale is None:
        lab = pd.read_csv(labels_csv)
        if "participant" in lab:
            lab = lab[lab.participant != "bystander"]
        label_sd = float(np.log1p(lab["speed"]).std())
        scale = label_sd / float(np.linalg.norm(r))
        probe["label_sd"] = label_sd
    probe["scale"] = float(scale)
    return probe


def direction_vector(probe, name):
    if name == "readout":
        v = probe["readout"]
    else:
        k = int(name.removeprefix("random"))
        v = probe["random_U"][k]
    return v / np.linalg.norm(v)


def stem_for(gen_id, cond, obj, seed):
    a = f"{cond['alpha']:g}".replace("-", "m").replace(".", "p")
    return f"{gen_id}__steer_{cond['direction']}_a{a}_{obj}__seed{seed}"


class Steerer:
    """Counts denoising steps / CFG passes exactly like extract_activations.Recorder and adds
    `delta` to the target tokens in the hooked block's input."""

    def __init__(self, torch, probe, delta, target_slice, frames, steps, passes, monitor):
        self.torch = torch
        self.delta_np = delta                        # (D,) float64, may be all zero
        self.delta = None                            # torch tensor, made on first use
        self.target = target_slice                   # (r0, r1, c0, c1)
        self.f0, self.f1 = frames[0], frames[-1] + 1
        self.steps, self.passes = set(steps), passes
        self.monitor = monitor                       # {object: (r0, r1, c0, c1)}
        self.r = torch.tensor(probe["readout"], dtype=torch.float32)
        self.mu = torch.tensor(probe["mean"], dtype=torch.float32)
        self.b = probe["intercept"]
        self.step, self.call, self.last_t = -1, 0, None
        self.dit2 = None
        self.step_info, self.log = {}, []

    def wrap_model_fn(self, fn):
        def wrapped(*a, **kw):
            t = float(kw["timestep"].flatten()[0])
            if t != self.last_t:
                self.step, self.call, self.last_t = self.step + 1, 0, t
                expert = "lo" if kw["dit"] is self.dit2 else "hi"
                self.step_info[self.step] = {"timestep": t, "expert": expert}
            else:
                self.call += 1
            return fn(*a, **kw)
        wrapped.__wrapped__ = fn
        return wrapped

    def _pred(self, v):
        """Probe prediction per object from a (F, H, W, D) view, frames f0..f1, pooled."""
        out = {}
        for name, (r0, r1, c0, c1) in self.monitor.items():
            h = v[self.f0:self.f1, r0:r1, c0:c1].float().mean((0, 1, 2)).cpu()
            out[name] = float((h - self.mu) @ self.r) + self.b
        return out

    def hook(self, module, args):
        torch = self.torch
        if self.step not in self.steps:
            return None
        cond_pass = self.call == 0
        if self.passes == "cond" and not cond_pass:
            return None
        x = args[0]
        N, D = x.shape[1], x.shape[2]
        assert N % (TOK_H * TOK_W) == 0, f"unexpected token count {N}"
        F = N // (TOK_H * TOK_W)
        v = x[0].view(F, TOK_H, TOK_W, D)
        entry = {"step": self.step, "pass": "cond" if cond_pass else "uncond",
                 "expert": self.step_info[self.step]["expert"]}
        r0, r1, c0, c1 = self.target
        if cond_pass:
            entry["pred_before"] = self._pred(v)
            entry["target_token_norm"] = float(v[self.f0:self.f1, r0:r1, c0:c1].float().norm(dim=-1).mean())
        if not np.any(self.delta_np):
            self.log.append(entry)
            return None
        if self.delta is None:
            self.delta = torch.tensor(self.delta_np, dtype=x.dtype, device=x.device)
        x2 = x.clone()
        v2 = x2[0].view(F, TOK_H, TOK_W, D)
        v2[self.f0:self.f1, r0:r1, c0:c1] += self.delta
        if cond_pass:
            entry["pred_after"] = self._pred(v2)
        entry["delta_norm"] = float(np.linalg.norm(self.delta_np))
        self.log.append(entry)
        return (x2,) + tuple(args[1:])


def sweep_conditions(alphas, directions, objects):
    """readout:0 once, then direction:alpha for every alpha > 0, per object (None = trigger)."""
    out = []
    for obj in objects:
        at = f"@{obj}" if obj else ""
        if 0 in alphas:
            out.append(f"readout:0{at}")
        out += [f"{d}:{a:g}{at}" for a in alphas if a != 0 for d in directions]
    return ",".join(dict.fromkeys(out))


def resolve_gen_ids(spec, jobs):
    """'factual' -> each scene's plain factual generation; otherwise gen ids as given."""
    out = []
    for g in spec:
        if g == "factual":
            out += sorted(j for j in jobs if j.endswith("__factual__rr") and "__mass__" not in j)
        else:
            out.append(g)
    return list(dict.fromkeys(out))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-ids", "--gen-id", dest="gen_ids", nargs="+", required=True,
                    help="CSV stems in the manifest, or `factual` for the four scenes' factual generations")
    ap.add_argument("--conditions", default=None, help="explicit direction:alpha[@Object] list (replaces the sweep)")
    ap.add_argument("--alphas", default="0,2", help="sweep: alphas in label SDs")
    ap.add_argument("--directions", default="readout,random0", help="sweep: readout and/or randomK")
    ap.add_argument("--objects", nargs="*", default=None, help="sweep: objects to steer (default: the trigger)")
    ap.add_argument("--inputs-dir", type=Path, default=GF_EXP / "rerender" / "inputs_P1")
    ap.add_argument("--subspace", type=Path, default=DEFAULT_SUBSPACE)
    ap.add_argument("--labels", type=Path, default=DEFAULT_LABELS, help="for the label SD (steering scale)")
    ap.add_argument("--scale", type=float, default=None, help="override: activation shift per alpha")
    ap.add_argument("--layer", type=int, default=36)
    ap.add_argument("--steps", default="10-20")
    ap.add_argument("--frames", default="1-20", help="latent frames to change (0-20)")
    ap.add_argument("--passes", choices=["cond", "both"], default="cond")
    ap.add_argument("--video-dir", type=Path, required=True)
    ap.add_argument("--log-dir", type=Path, required=True)
    ap.add_argument("--ckpt", default="checkpoints/goal_force/step-3000.safetensors", help="relative to goal-force/")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--num-steps", type=int, default=50)
    ap.add_argument("--vram-limit", type=float, default=16.0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="resolve jobs, boxes and conditions, then stop")
    return ap.parse_args()


def main():
    args = parse_args()
    jobs = {j["gen_id"]: j for j in load_jobs(args.inputs_dir)}
    gen_ids = resolve_gen_ids(args.gen_ids, jobs)
    bad = [g for g in gen_ids if g not in jobs]
    if bad:
        raise SystemExit(f"{bad} not in {args.inputs_dir}/manifest.csv; e.g. {sorted(jobs)[:4]}")
    probe = load_probe(args.subspace, args.labels, args.scale)
    steps, frames = parse_range(args.steps), parse_range(args.frames)
    if not (0 < frames[0] and frames[-1] < NUM_FRAMES // 4 + 1):
        raise SystemExit("--frames must lie in 1..20 (frame 0 is rewritten by the sampler)")
    spec = args.conditions or sweep_conditions([float(a) for a in args.alphas.split(",")],
                                               [d.strip() for d in args.directions.split(",")],
                                               args.objects or [None])
    print(f"site hi.L{args.layer}, steps {steps[0]}-{steps[-1]}, latent frames {frames[0]}-{frames[-1]}, "
          f"passes {args.passes}, scale {probe['scale']:.3f} per alpha, seed {args.seed}")
    plan = []
    for g in gen_ids:
        job = jobs[g]
        slices = {n: box_to_tokens(b) for n, b in job["boxes"].items()}
        slices = {n: s for n, s in slices.items() if s is not None}
        print(f"{g}: trigger {job['trigger']}, objects {sorted(slices)}")
        for c in parse_conditions(spec):
            c["object"] = c["object"] or job["trigger"]
            if c["object"] not in slices:
                print(f"  skip {c['direction']}:{c['alpha']:g}@{c['object']}: object not in {g}")
                continue
            c["stem"] = stem_for(g, c, c["object"], args.seed)
            done = (args.log_dir / f"{c['stem']}.json").exists() and not args.overwrite
            print(f"  {c['stem']}: {c['direction']} alpha {c['alpha']:g} on {c['object']} tokens "
                  f"{slices[c['object']]}{'  [done]' if done else ''}")
            if not done:
                plan.append((job, slices, c))
    if args.dry_run or not plan:
        print(f"{len(plan)} runs to do" if plan else "all conditions done")
        return
    args.video_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)

    from extract_activations import NEGATIVE_PROMPT, load_pipe, make_dataset
    for job, _, _ in plan:
        job["csv"] = os.path.abspath(job["csv"])
    os.chdir(GOAL_FORCE)
    sys.path.insert(0, str(GOAL_FORCE))
    import torch
    from diffsynth import save_video
    from src.goal_force.utils import safe_collate

    pipe, zero_conv_l1 = load_pipe(args.ckpt, args.vram_limit)
    if args.layer >= len(pipe.dit.blocks):
        raise SystemExit(f"--layer must be < {len(pipe.dit.blocks)}")
    data_cache = {}
    for job, slices, c in plan:
        t0 = time.time()
        if job["gen_id"] not in data_cache:
            data_cache.clear()
            data_cache[job["gen_id"]] = safe_collate([make_dataset(job["csv"])[0]])
        data = data_cache[job["gen_id"]]
        delta = c["alpha"] * probe["scale"] * direction_vector(probe, c["direction"])
        st = Steerer(torch, probe, delta, slices[c["object"]], frames, steps, args.passes, slices)
        st.dit2 = pipe.dit2
        handle = pipe.dit.blocks[args.layer].register_forward_pre_hook(st.hook)
        pipe.model_fn = st.wrap_model_fn(pipe.model_fn)
        try:
            video = pipe(prompt=data["prompt"], negative_prompt=NEGATIVE_PROMPT,
                         input_image=data["video"][0].convert("RGB"), num_frames=NUM_FRAMES,
                         seed=args.seed, tiled=True, controlnet=True, num_inference_steps=args.num_steps,
                         control_signal_video=data["control_video"].to("cuda:0"))
        finally:
            handle.remove()
            pipe.model_fn = pipe.model_fn.__wrapped__
        vpath = args.video_dir / f"{c['stem']}.mp4"
        save_video(video, str(vpath), fps=15, quality=5)

        cond_log = [e for e in st.log if e["pass"] == "cond"]
        shift = [e["pred_after"][c["object"]] - e["pred_before"][c["object"]] for e in cond_log if "pred_after" in e]
        lo_steps = sorted(s for s in steps if st.step_info.get(s, {}).get("expert") != "hi")
        rec = {
            "gen_id": job["gen_id"], "stem": c["stem"], "video": str(vpath), "scene_id": job["scene_id"],
            "condition": {k: c[k] for k in ("direction", "alpha", "object")},
            "site": f"hi.L{args.layer}", "steps": steps, "frames": frames, "passes": args.passes,
            "scale": probe["scale"], "label_sd": probe.get("label_sd"),
            "delta_norm": float(np.linalg.norm(delta)), "target_tokens": slices[c["object"]],
            "intended_pred_shift": c["alpha"] * probe.get("label_sd", np.nan) if c["direction"] == "readout" else None,
            "achieved_pred_shift_mean": float(np.mean(shift)) if shift else 0.0,
            "hooked_steps_not_high_noise": lo_steps,
            "seed": args.seed, "num_steps": args.num_steps, "zero_conv_l1": zero_conv_l1,
            "subspace": str(args.subspace), "step_info": st.step_info, "per_step": st.log,
        }
        (args.log_dir / f"{c['stem']}.json").write_text(json.dumps(rec, indent=1))
        msg = f"[{c['stem']}] {time.time() - t0:.0f}s, |delta| {rec['delta_norm']:.2f}"
        if shift:
            msg += f", probe shift on {c['object']} {rec['achieved_pred_shift_mean']:+.3f}"
        if lo_steps:
            msg += f", WARNING: steps {lo_steps} ran on the low-noise expert, where this hook is not installed"
        print(msg)


if __name__ == "__main__":
    main()
