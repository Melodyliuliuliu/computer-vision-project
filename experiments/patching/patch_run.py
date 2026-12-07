"""
Activation patching of Goal Force on straight_domino_line: put the ground-truth video's
residual stream into a generation where the last domino wrongly stays standing, and see
whether the last domino then falls. Architecture and reasoning: README.md in this folder.

Three stages, one model load each:

  baseline   Generate the unpatched video for each seed and record its latent trajectory
             (needed for the failure -> failure control). Then run measure_patch.py
             --baseline to see which seeds fail (last domino does not move).
  check-gt   Check that the GT video lines up with the generation: frame count and size,
             first frame vs the CSV image, and, at a few steps, the model's clean-video
             prediction x0_hat from the GT-path latents (decoded to mp4; latent error vs
             z_gt). If x0_hat does not look like the GT video, the conditioning does not
             match and patching results are not interpretable.
  patch      Run patching conditions on failing seeds.

Condition syntax: source|layers|steps|region
  source   gt | seed<K> (another seed's trajectory, from the baseline stage) | self
  layers   comma list / ranges of block indices (pre-hook on blocks[L]), `all` (every block)
           or `head` (input of the output head: with region `all` this is the same as
           taking the source's whole prediction, and needs no per-layer buffers)
  steps    denoising steps, e.g. 5-9 (0-20 high-noise expert, 21-49 low-noise with 50 steps)
  region   upstream | end | background | all | shuffled   (regions.py)
e.g. gt|all|5-9|upstream,  gt|20|5-9|upstream,  seed7|20|5-9|upstream,  gt|head|5-9|all

Presets (--preset, instead of or in addition to --conditions):
  sanity       self|all|0-49|upstream and self|head|0-49|all (both must reproduce the
               baseline exactly) and gt|head|0-49|all (should reproduce the GT video)
  step-sweep   for each window in --windows: gt|all|W|upstream (upstream forced to GT at
               every block) and gt|head|W|all (the whole prediction from GT: upper bound)
  layer-sweep  for each layer in --sweep-layers: gt|L|<--steps>|upstream
  regions      at --layers / --steps: gt on upstream, end, background, shuffled, all, and
               seed<--control-seed> on upstream

Usage (goalforce env, AutoDL / any CUDA machine with goal-force/ weights):
    python experiments/patching/patch_run.py baseline --seeds 5,6,7,8,9 --out-dir /root/autodl-tmp/patch
    python experiments/patching/measure_patch.py --out-dir /root/autodl-tmp/patch --baseline
    python experiments/patching/patch_run.py check-gt --seeds 5 --out-dir /root/autodl-tmp/patch
    python experiments/patching/patch_run.py patch --seeds 5,6 --preset sanity --out-dir /root/autodl-tmp/patch
    python experiments/patching/patch_run.py patch --seeds 5,6,7 --preset step-sweep --out-dir /root/autodl-tmp/patch
Add --dry-run to resolve inputs, regions and conditions without a GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "probing"))
from common import GF_EXP, GOAL_FORCE, HEIGHT, NUM_FRAMES, WIDTH, load_jobs  # noqa: E402
from patcher import (GTPathSource, Patcher, SelfSource, StopSampling, TrajectoryRecorder,  # noqa: E402
                     TrajectorySource, X0Probe, install_wrapper, parse_range)
from regions import REGION_NAMES, build_regions, flat_index  # noqa: E402

DEFAULT_GEN = "straight_domino_line__factual__rr"
GT_DIR = HERE / "gt_videos"
N_BLOCKS = 40                       # Wan2.2 A14B; checked against the loaded model
HIDDEN = 5120
DEFAULT_WINDOWS = "0-4,5-9,10-14,15-20,21-29,30-39,40-49"
DEFAULT_SWEEP_LAYERS = "0,4,8,12,16,20,24,28,32,36,39"


# ---------------------------------------------------------------- conditions

def parse_condition(spec, n_blocks=N_BLOCKS):
    parts = [p.strip() for p in spec.split("|")]
    if len(parts) != 4:
        raise SystemExit(f"bad condition '{spec}': use source|layers|steps|region")
    source, layers, steps, region = parts
    if not (source in ("gt", "self") or (source.startswith("seed") and source[4:].isdigit())):
        raise SystemExit(f"bad source '{source}' in '{spec}': gt, self or seed<K>")
    if region not in REGION_NAMES:
        raise SystemExit(f"bad region '{region}' in '{spec}': one of {REGION_NAMES}")
    if layers == "all":
        lay = list(range(n_blocks))
    elif layers == "head":
        lay = [n_blocks]
    else:
        lay = parse_range(layers)
    return {"spec": spec, "source": source, "layers_spec": layers, "layers": lay,
            "steps_spec": steps, "steps": parse_range(steps), "region": region}


def preset_conditions(a):
    out = []
    for p in a.preset or []:
        if p == "sanity":
            out += ["self|all|0-49|upstream", "self|head|0-49|all", "gt|head|0-49|all"]
        elif p == "step-sweep":
            for w in a.windows.split(","):
                out += [f"gt|all|{w}|upstream", f"gt|head|{w}|all"]
        elif p == "layer-sweep":
            if not a.steps:
                raise SystemExit("--preset layer-sweep needs --steps (a window from the step sweep, e.g. 5-9)")
            out += [f"gt|{L}|{a.steps}|upstream" for L in parse_range(a.sweep_layers)]
        elif p == "regions":
            if not (a.layers and a.steps):
                raise SystemExit("--preset regions needs --layers and --steps")
            out += [f"gt|{a.layers}|{a.steps}|{r}" for r in ("upstream", "end", "background", "shuffled", "all")]
            if a.control_seed is not None:
                out.append(f"seed{a.control_seed}|{a.layers}|{a.steps}|upstream")
        else:
            raise SystemExit(f"unknown preset {p}")
    return out


def stem_for(gen_id, seed, c):
    lay = c["layers_spec"].replace(",", "_")
    st = c["steps_spec"].replace(",", "_")
    return f"{gen_id}__seed{seed}__{c['source']}_L{lay}_s{st}_{c['region']}"


# ---------------------------------------------------------------- GT video

def read_gt_video(path, warn):
    import cv2
    from PIL import Image
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise SystemExit(f"no frames in {path}")
    h, w = frames[0].shape[:2]
    info = {"path": str(path), "fps": fps, "n_frames": len(frames), "size": [w, h]}
    if len(frames) < NUM_FRAMES:
        raise SystemExit(f"GT video has {len(frames)} frames, Goal Force generates {NUM_FRAMES}")
    if len(frames) > NUM_FRAMES:
        warn(f"GT video has {len(frames)} frames; using the first {NUM_FRAMES}")
        frames = frames[:NUM_FRAMES]
    if (w, h) != (WIDTH, HEIGHT):
        warn(f"GT video is {w}x{h}; resizing to {WIDTH}x{HEIGHT}")
        frames = [cv2.resize(f, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA) for f in frames]
    pil = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
    return pil, info


def first_frame_diff(gt_frame, csv_path):
    import pandas as pd
    from PIL import Image
    img = pd.read_csv(csv_path).iloc[0]["image"]
    cands = [Path(csv_path).parent / "images" / img, Path(csv_path).parent / img]
    path = next((c for c in cands if c.exists()), None)
    if path is None:
        raise SystemExit(f"conditioning image {img} not found in {[str(c.parent) for c in cands]}")
    ref = Image.open(path).convert("RGB").resize((WIDTH, HEIGHT))
    return float(np.abs(np.asarray(gt_frame, np.float32) - np.asarray(ref, np.float32)).mean())


def gt_cache_path(dirs, gt_path):
    """z_gt cache, keyed by the GT file's name, size and mtime (a new render -> new cache)."""
    st = gt_path.stat()
    return dirs["cache"] / f"z_gt__{gt_path.stem}__{st.st_size}_{int(st.st_mtime)}.pt"


def encode_gt(pipe, frames, cache_path):
    import torch
    if cache_path.exists():
        return torch.load(cache_path)
    pipe.load_models_to_device(["vae"])
    video = pipe.preprocess_video(frames)
    z = pipe.vae.encode(video, device=pipe.device, tiled=True, tile_size=(30, 52), tile_stride=(15, 26))
    z = z.to(dtype=torch.float32).cpu()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(z, cache_path)
    return z


# ---------------------------------------------------------------- pipeline

def setup_pipe(job, ckpt, vram_limit):
    from extract_activations import load_pipe, make_dataset
    csv = os.path.abspath(job["csv"])
    os.chdir(GOAL_FORCE)
    sys.path.insert(0, str(GOAL_FORCE))
    from src.goal_force.utils import safe_collate
    pipe, zc = load_pipe(ckpt, vram_limit)
    data = safe_collate([make_dataset(csv)[0]])
    nb = len(pipe.dit.blocks)
    if nb != N_BLOCKS:
        print(f"note: model has {nb} blocks (expected {N_BLOCKS})")
    return pipe, data, zc


def run_pipe(pipe, data, seed, num_steps):
    from extract_activations import NEGATIVE_PROMPT
    return pipe(prompt=data["prompt"], negative_prompt=NEGATIVE_PROMPT,
                input_image=data["video"][0].convert("RGB"), num_frames=NUM_FRAMES,
                seed=seed, tiled=True, controlnet=True, num_inference_steps=num_steps,
                control_signal_video=data["control_video"].to("cuda:0"))


def experts_of(pipe):
    ex = [(pipe.dit.blocks, getattr(pipe.dit, "head", None))]
    if getattr(pipe, "dit2", None) is not None:
        ex.append((pipe.dit2.blocks, getattr(pipe.dit2, "head", None)))
    return ex


# ---------------------------------------------------------------- stages

def stage_baseline(a, job, dirs):
    import torch
    from diffsynth import save_video
    todo = [s for s in a.seeds if a.overwrite or not (dirs["logs"] / f"baseline__seed{s}.json").exists()]
    print(f"baseline: seeds {a.seeds}, to run {todo}")
    if a.dry_run or not todo:
        return
    pipe, data, zc = setup_pipe(job, a.ckpt, a.vram_limit)
    for seed in todo:
        t0 = time.time()
        rec = TrajectoryRecorder(dit2=pipe.dit2)
        undo = install_wrapper(pipe, rec.wrap)
        try:
            video = run_pipe(pipe, data, seed, a.num_steps)
        finally:
            undo()
        vpath = dirs["videos"] / f"{job['gen_id']}__seed{seed}__baseline.mp4"
        save_video(video, str(vpath), fps=15, quality=5)
        tpath = dirs["cache"] / f"traj_seed{seed}.pt"
        torch.save({k: v.to(torch.bfloat16) for k, v in rec.traj.items()}, tpath)
        log = {"kind": "baseline", "gen_id": job["gen_id"], "seed": seed, "video": str(vpath),
               "trajectory": str(tpath), "num_steps": a.num_steps, "step_info": rec.counter.step_info,
               "zero_conv_l1": zc}
        (dirs["logs"] / f"baseline__seed{seed}.json").write_text(json.dumps(log, indent=1))
        print(f"[baseline seed {seed}] {time.time() - t0:.0f}s -> {vpath.name}")


def stage_check_gt(a, job, dirs, gt_path):
    if a.dry_run and not gt_path.exists():
        print("check-gt: GT video missing, nothing to check in a dry run")
        return
    import torch
    warns = []
    frames, info = read_gt_video(gt_path, warns.append)
    info["first_frame_mean_abs_diff_vs_csv_image"] = first_frame_diff(frames[0], job["csv"])
    for w in warns:
        print("WARNING:", w)
    print(f"GT video: {info}")
    if info["first_frame_mean_abs_diff_vs_csv_image"] > 3.0:
        print("WARNING: GT frame 0 differs from the conditioning image by "
              f"{info['first_frame_mean_abs_diff_vs_csv_image']:.1f}/255 on average; check render settings")
    steps = parse_range(a.check_steps)
    if a.dry_run:
        return
    from diffsynth import save_video
    pipe, data, zc = setup_pipe(job, a.ckpt, a.vram_limit)
    z_gt = encode_gt(pipe, frames, gt_cache_path(dirs, gt_path))
    seed = a.seeds[0]
    probe = X0Probe(torch, GTPathSource(torch, z_gt, pipe.scheduler), steps, pipe.scheduler)
    undo = install_wrapper(pipe, probe.wrap)
    try:
        run_pipe(pipe, data, seed, a.num_steps)
    except StopSampling:
        pass
    finally:
        undo()
    out = {"gt_video": info, "seed": seed, "warnings": warns, "steps": {}}
    pipe.load_models_to_device(["vae"])
    for s, r in sorted(probe.x0.items()):
        x0 = r["x0_hat"]
        rel = float((x0 - z_gt).norm() / z_gt.norm())
        per_frame = [float((x0[:, :, f] - z_gt[:, :, f]).norm() / z_gt[:, :, f].norm()) for f in range(z_gt.shape[2])]
        vid = pipe.vae.decode(x0.to(device=pipe.device, dtype=pipe.torch_dtype), device=pipe.device,
                              tiled=True, tile_size=(30, 52), tile_stride=(15, 26))
        vid = pipe.vae_output_to_video(vid)
        vpath = dirs["videos"] / f"check_gt__x0hat_step{s}.mp4"
        save_video(vid, str(vpath), fps=15, quality=5)
        out["steps"][s] = {"sigma": r["sigma"], "latent_rel_err": rel, "latent_rel_err_per_frame": per_frame,
                           "video": str(vpath)}
        print(f"step {s:2d} sigma {r['sigma']:.3f}: |x0_hat - z_gt| / |z_gt| = {rel:.3f} -> {vpath.name}")
    pipe.load_models_to_device([])
    (dirs["logs"] / "check_gt.json").write_text(json.dumps(out, indent=1))
    print("Look at the x0_hat videos: from mid sigma on they should show the GT motion "
          "(last domino falling). Error should fall as sigma falls.")


def stage_patch(a, job, dirs, gt_path, regions, rinfo):
    import torch
    specs = preset_conditions(a) + ([c for c in a.conditions.split(",") if c.strip()] if a.conditions else [])
    if not specs:
        raise SystemExit("no conditions: give --conditions and/or --preset")
    conds = [parse_condition(s) for s in dict.fromkeys(specs)]
    for c in conds:
        c["n_tokens"] = int(regions[c["region"]].sum())
        if c["source"].startswith("seed"):
            k = int(c["source"][4:])
            if k in a.seeds:
                print(f"note: {c['spec']} uses seed {k}, which is also a target seed; it is skipped for that seed")
    runs = [(seed, c) for seed in a.seeds for c in conds if c["source"] != f"seed{seed}"]
    print(f"{len(runs)} runs ({len(a.seeds)} seeds x {len(conds)} conditions)")
    for seed, c in runs:
        est = len(c["layers"]) * c["n_tokens"] * HIDDEN * 2 / 1e9
        print(f"  seed {seed}: {c['spec']:28s} {c['n_tokens']:6d} tokens, {len(c['layers'])} layers, "
              f"buffer {est:.1f} GB")
    if a.dry_run:
        return
    todo = [(s, c) for s, c in runs if a.overwrite or not (dirs["logs"] / f"{stem_for(job['gen_id'], s, c)}.json").exists()]
    if not todo:
        print("all runs done")
        return
    from diffsynth import save_video
    pipe, data, zc = setup_pipe(job, a.ckpt, a.vram_limit)
    z_gt = None
    if any(c["source"] == "gt" for _, c in todo):
        warns = []
        frames, _ = read_gt_video(gt_path, warns.append)
        for w in warns:
            print("WARNING:", w)
        z_gt = encode_gt(pipe, frames, gt_cache_path(dirs, gt_path))
    trajs = {}
    for seed, c in todo:
        t0 = time.time()
        if c["source"] == "gt":
            src = GTPathSource(torch, z_gt, pipe.scheduler)
        elif c["source"] == "self":
            src = SelfSource()
        else:
            k = int(c["source"][4:])
            if k not in trajs:
                tp = dirs["cache"] / f"traj_seed{k}.pt"
                if not tp.exists():
                    raise SystemExit(f"{c['spec']}: no trajectory for seed {k}; run `baseline --seeds {k}` first")
                trajs[k] = torch.load(tp)
            src = TrajectorySource(c["source"], trajs[k])
        est = len(c["layers"]) * c["n_tokens"] * HIDDEN * 2 / 1e9
        buf_dev = "cpu" if (a.buffer == "cpu" or (a.buffer == "auto" and est > a.gpu_buffer_gb)) else None
        idx = flat_index(regions[c["region"]])
        p = Patcher(torch, experts_of(pipe), c["layers"], c["steps"], idx, src, passes=a.passes,
                    buffer_device=buf_dev, dit2=pipe.dit2)
        undo = install_wrapper(pipe, p.wrap)
        try:
            video = run_pipe(pipe, data, seed, a.num_steps)
        finally:
            undo()
            p.remove()
        stem = stem_for(job["gen_id"], seed, c)
        vpath = dirs["videos"] / f"{stem}.mp4"
        save_video(video, str(vpath), fps=15, quality=5)
        diff = {}
        for e in p.diff_log:
            diff.setdefault(e["step"], {})[e["layer"]] = round(e["rel_diff"], 4)
        log = {"kind": "patch", "gen_id": job["gen_id"], "stem": stem, "seed": seed, "video": str(vpath),
               "condition": {k: c[k] for k in ("spec", "source", "layers_spec", "layers", "steps_spec", "steps", "region", "n_tokens")},
               "regions": rinfo, "passes": a.passes, "num_steps": a.num_steps, "buffer_device": buf_dev or "gpu",
               "step_info": p.counter.step_info, "rel_diff_src_vs_tgt": diff, "zero_conv_l1": zc,
               "gt_video": str(gt_path) if c["source"] == "gt" else None}
        (dirs["logs"] / f"{stem}.json").write_text(json.dumps(log, indent=1))
        print(f"[{stem}] {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- main

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=["baseline", "check-gt", "patch"])
    ap.add_argument("--gen-id", default=DEFAULT_GEN)
    ap.add_argument("--inputs-dir", type=Path, default=GF_EXP / "rerender" / "inputs_P1")
    ap.add_argument("--gt-video", type=Path, default=None,
                    help=f"default: {GT_DIR.relative_to(HERE.parents[1])}/<gen-id without __rr>.mp4")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seeds", default="5", help="e.g. 5,6,7 or 5-9")
    ap.add_argument("--conditions", default=None, help="comma list of source|layers|steps|region")
    ap.add_argument("--preset", nargs="*", default=None, choices=["sanity", "step-sweep", "layer-sweep", "regions"])
    ap.add_argument("--windows", default=DEFAULT_WINDOWS, help="step windows for --preset step-sweep")
    ap.add_argument("--sweep-layers", default=DEFAULT_SWEEP_LAYERS)
    ap.add_argument("--layers", default=None, help="for --preset regions")
    ap.add_argument("--steps", default=None, help="for --preset layer-sweep / regions, e.g. 5-9")
    ap.add_argument("--control-seed", type=int, default=None, help="failing seed used as the failure->failure source")
    ap.add_argument("--check-steps", default="2,5,10,15,20,30,40")
    ap.add_argument("--frames", default="1-20", help="latent frames the regions cover (0-20)")
    ap.add_argument("--pad", type=int, default=1)
    ap.add_argument("--guard", type=int, default=1)
    ap.add_argument("--end-object", default=None)
    ap.add_argument("--passes", choices=["both", "cond"], default="both")
    ap.add_argument("--buffer", choices=["auto", "gpu", "cpu"], default="auto")
    ap.add_argument("--gpu-buffer-gb", type=float, default=4.0)
    ap.add_argument("--ckpt", default="checkpoints/goal_force/step-3000.safetensors", help="relative to goal-force/")
    ap.add_argument("--num-steps", type=int, default=50)
    ap.add_argument("--vram-limit", type=float, default=16.0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    a.seeds = parse_range(a.seeds)
    return a


def main():
    a = parse_args()
    jobs = {j["gen_id"]: j for j in load_jobs(a.inputs_dir)}
    if a.gen_id not in jobs:
        raise SystemExit(f"{a.gen_id} not in {a.inputs_dir}/manifest.csv")
    job = jobs[a.gen_id]
    gt_path = (a.gt_video or GT_DIR / f"{a.gen_id.removesuffix('__rr')}.mp4").resolve()
    a.out_dir = a.out_dir.resolve()
    dirs = {k: a.out_dir / k for k in ("videos", "logs", "cache")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    regions, rinfo = build_regions(job["boxes"], frames=parse_range(a.frames), pad=a.pad,
                                   guard=a.guard, end_object=a.end_object)
    print(f"{a.gen_id}: trigger {job['trigger']}, chain {rinfo['chain']}, end {rinfo['end']}")
    print(f"region tokens: {rinfo['n_tokens']}")
    if a.stage != "baseline":
        print(f"GT video: {gt_path} ({'found' if gt_path.exists() else 'MISSING'})")
        if not gt_path.exists() and not a.dry_run:
            raise SystemExit(f"GT video not found: {gt_path} (see {GT_DIR}/README.md)")
    if a.stage == "baseline":
        stage_baseline(a, job, dirs)
    elif a.stage == "check-gt":
        stage_check_gt(a, job, dirs, gt_path)
    else:
        stage_patch(a, job, dirs, gt_path, regions, rinfo)


if __name__ == "__main__":
    main()
