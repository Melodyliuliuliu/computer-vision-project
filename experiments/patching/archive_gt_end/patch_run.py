"""
Activation patching of Goal Force on straight_domino_line, tied to the probing result:
is the speed direction that probing found at hi.L36@s15 the variable through which the
collision reaches the last domino?

A failing generation (the last domino stays up although it falls in the physics ground
truth) gets, at the probe's site and steps, the ground-truth video's residual stream -
either the whole token (`full`) or only its component along the probe's speed direction
(`speed`), or along a random direction (`rand<i>`, control) - on the upstream dominoes or
on the end domino. Every run also records the probe's readout (predicted log speed of
each domino) at hi.L36@s15, so the representation can be compared with the video.
Architecture and reasoning: README.md in this folder.

Stages (one model load each):
  baseline   generate the unpatched video for each seed, record its latent trajectory
             (for the failure -> failure control) and the probe readout
  check-gt   check the GT video against the generation (frame count, size, first frame,
             the model's clean-video prediction x0_hat on the GT path) and record the
             probe readout on the GT path
  patch      run patching conditions

Condition: source|layers|steps|region[|mode]
  source   gt | seed<K> (another seed's trajectory, from the baseline stage) | self
  layers   block indices (pre-hook on blocks[L]), `all` (every block) or `head`
  steps    denoising steps, e.g. 10-20 (0-20 = high-noise expert with 50 steps)
  region   upstream | end | all   (regions.py)
  mode     full (default) | speed | rand<i>   (subspace modes: probe site only)
e.g.  gt|36|10-20|upstream|speed   gt|36|10-20|end|full   gt|36|10-20|upstream|rand0

Presets:
  sanity   self|all|0-49|upstream, self|head|0-49|all (both must reproduce the baseline
           exactly), gt|head|0-49|all (should reproduce the GT video)
  probe    at the probe's layer (36) and --steps (default 10-20, where the probe reads
           speed at R2 0.75-0.80): for region upstream and end, modes full, speed and
           rand0..rand<--n-rand - 1>; with --control-seed K also seedK|36|<steps>|upstream|speed

Usage (goalforce env; experiments/ next to goal-force/):
    python experiments/patching/patch_run.py baseline --seeds 5 --out-dir $OUT
    python experiments/patching/patch_run.py check-gt --seeds 5 --out-dir $OUT
    python experiments/patching/patch_run.py patch --seeds 5 --preset sanity --out-dir $OUT
    python experiments/patching/patch_run.py patch --seeds 5 --preset probe --out-dir $OUT
Add --dry-run to resolve inputs, regions and conditions without a GPU.
Two GPUs: run two processes, CUDA_VISIBLE_DEVICES=0 ... --shard 0/2 and
CUDA_VISIBLE_DEVICES=1 ... --shard 1/2 (same conditions, same --out-dir); each takes half
of the runs. Each process holds its own copy of the model in CPU RAM.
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
sys.path.insert(0, str(HERE.parents[1] / "probing"))
from common import GF_EXP, GOAL_FORCE, HEIGHT, NUM_FRAMES, TOK_H, TOK_W, WIDTH, box_to_tokens, load_jobs  # noqa: E402
from patcher import (GTPathSource, Patcher, ProbeReader, SelfSource, StopSampling,  # noqa: E402
                     TrajectoryRecorder, TrajectorySource, X0Probe, install_wrapper, parse_range)
from regions import LAT_F, REGION_NAMES, build_regions, chain_order, flat_index  # noqa: E402

DEFAULT_GEN = "straight_domino_line__factual__rr"
GT_DIR = HERE / "gt_videos"
SUBSPACE = HERE.parents[1] / "probing" / "results_rr" / "subspaces_speed_L36" / "speed.npz"
N_BLOCKS = 40                       # Wan2.2 A14B; checked against the loaded model
HIDDEN = 5120


# ---------------------------------------------------------------- probe subspace

def load_subspace(path):
    z = np.load(path)
    info = json.loads(Path(path).with_suffix(".json").read_text())
    if info.get("expert") != "hi":
        raise SystemExit(f"{path}: probe trained on expert {info.get('expert')}; this script assumes hi")
    return z, info


def basis_for(mode, z):
    """mode -> (D, 1) float32 numpy basis, or None for full."""
    if mode == "full":
        return None
    if mode == "speed":
        U = z["U"]
    elif mode.startswith("rand"):
        i = int(mode[4:])
        if i >= len(z["random_U"]):
            raise SystemExit(f"{mode}: speed.npz has {len(z['random_U'])} random directions")
        U = z["random_U"][i]
    else:
        raise SystemExit(f"unknown mode {mode}")
    U = np.asarray(U, np.float32).reshape(-1, 1)
    return U / np.linalg.norm(U)


# ---------------------------------------------------------------- conditions

def parse_condition(spec, n_blocks=N_BLOCKS):
    parts = [p.strip() for p in spec.split("|")]
    if len(parts) == 4:
        parts.append("full")
    if len(parts) != 5:
        raise SystemExit(f"bad condition '{spec}': use source|layers|steps|region[|mode]")
    source, layers, steps, region, mode = parts
    if not (source in ("gt", "self") or (source.startswith("seed") and source[4:].isdigit())):
        raise SystemExit(f"bad source '{source}' in '{spec}': gt, self or seed<K>")
    if region not in REGION_NAMES:
        raise SystemExit(f"bad region '{region}' in '{spec}': one of {REGION_NAMES}")
    if not (mode in ("full", "speed") or (mode.startswith("rand") and mode[4:].isdigit())):
        raise SystemExit(f"bad mode '{mode}' in '{spec}': full, speed or rand<i>")
    if layers == "all":
        lay = list(range(n_blocks))
    elif layers == "head":
        lay = [n_blocks]
    else:
        lay = parse_range(layers)
    return {"spec": "|".join(parts), "source": source, "layers_spec": layers, "layers": lay,
            "steps_spec": steps, "steps": parse_range(steps), "region": region, "mode": mode}


def check_subspace_site(c, sinfo, allow_any):
    """Subspace modes only where the direction was found: probe layer, high-noise steps."""
    if c["mode"] == "full" or allow_any:
        return
    if c["layers"] != [sinfo["layer"]]:
        raise SystemExit(f"{c['spec']}: the speed direction was found at L{sinfo['layer']} only "
                         f"(use that layer, or --allow-any-site)")
    if max(c["steps"]) > 20:
        raise SystemExit(f"{c['spec']}: steps > 20 run on the low-noise expert; the direction is from the "
                         f"high-noise one (or --allow-any-site)")


def preset_conditions(a, sinfo):
    out = []
    L = sinfo["layer"]
    for p in a.preset or []:
        if p == "sanity":
            out += ["self|all|0-49|upstream|full", "self|head|0-49|all|full", "gt|head|0-49|all|full"]
        elif p == "probe":
            modes = ["full", "speed"] + [f"rand{i}" for i in range(a.n_rand)]
            for region in ("upstream", "end"):
                out += [f"gt|{L}|{a.steps}|{region}|{m}" for m in modes]
            if a.control_seed is not None:
                out.append(f"seed{a.control_seed}|{L}|{a.steps}|upstream|speed")
        else:
            raise SystemExit(f"unknown preset {p}")
    return out


def stem_for(gen_id, seed, c):
    lay = c["layers_spec"].replace(",", "_")
    st = c["steps_spec"].replace(",", "_")
    return f"{gen_id}__seed{seed}__{c['source']}_L{lay}_s{st}_{c['region']}_{c['mode']}"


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
    tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")   # atomic: parallel shards may race
    torch.save(z, tmp)
    os.replace(tmp, cache_path)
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


def make_reader(a, pipe, job, z, sinfo):
    """ProbeReader at the probe's site, on the chain dominoes; None with --no-readout."""
    if a.no_readout:
        return None
    import torch
    chain = chain_order(job["boxes"])
    obj_tokens = {o: box_to_tokens(job["boxes"][o]) for o in chain}
    return ProbeReader(torch, experts_of(pipe), sinfo["layer"], sinfo["step"], z, obj_tokens,
                       (LAT_F, TOK_H, TOK_W), expert="hi", dit2=pipe.dit2)


def reader_log(reader, sinfo):
    if reader is None:
        return None
    return {"site": sinfo["key"], "layer": sinfo["layer"], "step": sinfo["step"],
            "label": "log(1+speed), object-pooled over the first-frame box", "by_tag": reader.summary()}


def run_with(pipe, data, seed, num_steps, wrappers):
    """Install model_fn wrappers innermost first (the last one is outermost) and run."""
    undos = [install_wrapper(pipe, w) for w in wrappers]
    try:
        return run_pipe(pipe, data, seed, num_steps)
    finally:
        for u in reversed(undos):
            u()


# ---------------------------------------------------------------- stages

def stage_baseline(a, job, dirs, z, sinfo):
    import torch
    todo = [s for s in a.seeds if a.overwrite or not (dirs["logs"] / f"baseline__seed{s}.json").exists()]
    print(f"baseline: seeds {a.seeds}, to run {todo}")
    if a.dry_run or not todo:
        return
    from diffsynth import save_video
    pipe, data, zc = setup_pipe(job, a.ckpt, a.vram_limit)
    for seed in todo:
        t0 = time.time()
        rec = TrajectoryRecorder(dit2=pipe.dit2)
        reader = make_reader(a, pipe, job, z, sinfo)
        try:
            video = run_with(pipe, data, seed, a.num_steps, [rec.wrap] + ([reader.wrap] if reader else []))
        finally:
            if reader:
                reader.remove()
        vpath = dirs["videos"] / f"{job['gen_id']}__seed{seed}__baseline.mp4"
        save_video(video, str(vpath), fps=15, quality=5)
        tpath = dirs["cache"] / f"traj_seed{seed}.pt"
        torch.save({k: v.to(torch.bfloat16) for k, v in rec.traj.items()}, tpath)
        log = {"kind": "baseline", "gen_id": job["gen_id"], "seed": seed, "video": str(vpath),
               "trajectory": str(tpath), "num_steps": a.num_steps, "step_info": rec.counter.step_info,
               "probe_readout": reader_log(reader, sinfo), "zero_conv_l1": zc, "seconds": round(time.time() - t0)}
        (dirs["logs"] / f"baseline__seed{seed}.json").write_text(json.dumps(log, indent=1))
        print(f"[baseline seed {seed}] {time.time() - t0:.0f}s -> {vpath.name}")


def stage_check_gt(a, job, dirs, gt_path, z, sinfo):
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
    steps = sorted(set(parse_range(a.check_steps)) | {sinfo["step"]})
    if a.dry_run:
        return
    from diffsynth import save_video
    pipe, data, zc = setup_pipe(job, a.ckpt, a.vram_limit)
    z_gt = encode_gt(pipe, frames, gt_cache_path(dirs, gt_path))
    seed = a.seeds[0]
    reader = make_reader(a, pipe, job, z, sinfo)
    probe = X0Probe(torch, GTPathSource(torch, z_gt, pipe.scheduler), steps, pipe.scheduler, reader=reader)
    try:
        run_with(pipe, data, seed, a.num_steps, [probe.wrap] + ([reader.wrap] if reader else []))
    except StopSampling:
        pass
    finally:
        if reader:
            reader.remove()
    out = {"gt_video": info, "seed": seed, "warnings": warns, "steps": {},
           "probe_readout": reader_log(reader, sinfo)}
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
    if reader:
        gt_ro = reader.summary().get("gt", {})
        for o, v in gt_ro.items():
            print(f"probe on the GT path, {o}: mean predicted log speed (frames 1-20) {np.mean(v[1:]):.3f}")
    print("Look at the x0_hat videos: from mid sigma on they should show the GT motion "
          "(last domino falling). Error should fall as sigma falls.")


def stage_patch(a, job, dirs, gt_path, regions, rinfo, z, sinfo):
    import torch
    specs = preset_conditions(a, sinfo) + ([c for c in a.conditions.split(",") if c.strip()] if a.conditions else [])
    if not specs:
        raise SystemExit("no conditions: give --conditions and/or --preset")
    conds = [parse_condition(s) for s in dict.fromkeys(specs)]
    for c in conds:
        check_subspace_site(c, sinfo, a.allow_any_site)
        c["n_tokens"] = int(regions[c["region"]].sum())
    runs = [(seed, c) for seed in a.seeds for c in conds if c["source"] != f"seed{seed}"]
    n_all = len(runs)
    if a.shard:
        k, n = a.shard
        runs = runs[k::n]
        print(f"shard {k}/{n}: {len(runs)} of {n_all} runs")
    else:
        print(f"{len(runs)} runs ({len(a.seeds)} seeds x {len(conds)} conditions)")
    for seed, c in runs:
        est = len(c["layers"]) * c["n_tokens"] * HIDDEN * 2 / 1e9
        print(f"  seed {seed}: {c['spec']:34s} {c['n_tokens']:6d} tokens, {len(c['layers'])} layers, buffer {est:.2f} GB")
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
        B = basis_for(c["mode"], z)
        basis = None if B is None else torch.as_tensor(B)
        p = Patcher(torch, experts_of(pipe), c["layers"], c["steps"], flat_index(regions[c["region"]]), src,
                    passes=a.passes, basis=basis, buffer_device=buf_dev, dit2=pipe.dit2)
        reader = make_reader(a, pipe, job, z, sinfo)          # hook after the Patcher's: sees the patched stream
        p.reader = reader
        try:
            video = run_with(pipe, data, seed, a.num_steps, [p.wrap] + ([reader.wrap] if reader else []))
        finally:
            p.remove()
            if reader:
                reader.remove()
        stem = stem_for(job["gen_id"], seed, c)
        vpath = dirs["videos"] / f"{stem}.mp4"
        save_video(video, str(vpath), fps=15, quality=5)
        diff = {}
        for e in p.diff_log:
            diff.setdefault(e["step"], {})[e["layer"]] = {"rel_diff": round(e["rel_diff"], 4), "rel_change": round(e["rel_change"], 4)}
        log = {"kind": "patch", "gen_id": job["gen_id"], "stem": stem, "seed": seed, "video": str(vpath),
               "condition": {k: c[k] for k in ("spec", "source", "layers_spec", "layers", "steps_spec", "steps", "region", "mode", "n_tokens")},
               "regions": rinfo, "passes": a.passes, "num_steps": a.num_steps, "buffer_device": buf_dev or "gpu",
               "subspace": str(a.subspace) if c["mode"] != "full" else None,
               "step_info": p.counter.step_info, "src_vs_tgt": diff, "probe_readout": reader_log(reader, sinfo),
               "zero_conv_l1": zc, "gt_video": str(gt_path) if c["source"] == "gt" else None,
               "seconds": round(time.time() - t0)}
        (dirs["logs"] / f"{stem}.json").write_text(json.dumps(log, indent=1))
        print(f"[{stem}] {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- main

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=["baseline", "check-gt", "patch"])
    ap.add_argument("--gen-id", default=DEFAULT_GEN)
    ap.add_argument("--inputs-dir", type=Path, default=GF_EXP / "rerender" / "inputs_P1")
    ap.add_argument("--gt-video", type=Path, default=None,
                    help=f"default: {GT_DIR.relative_to(HERE.parents[2])}/<gen-id without __rr>.mp4")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seeds", default="5", help="e.g. 5,6,7 or 5-9")
    ap.add_argument("--conditions", default=None, help="comma list of source|layers|steps|region[|mode]")
    ap.add_argument("--preset", nargs="*", default=None, choices=["sanity", "probe"])
    ap.add_argument("--steps", default="10-20", help="patch window for --preset probe")
    ap.add_argument("--n-rand", type=int, default=2, help="random-direction controls in --preset probe")
    ap.add_argument("--control-seed", type=int, default=None, help="failing seed used as the failure->failure source")
    ap.add_argument("--subspace", type=Path, default=SUBSPACE, help="probing's speed.npz (+ speed.json next to it)")
    ap.add_argument("--allow-any-site", action="store_true", help="allow speed/rand modes away from the probe's site")
    ap.add_argument("--no-readout", action="store_true", help="do not record the probe readout")
    ap.add_argument("--check-steps", default="2,5,10,15,20,30,40")
    ap.add_argument("--frames", default="1-20", help="latent frames the regions cover (0-20)")
    ap.add_argument("--pad", type=int, default=1)
    ap.add_argument("--end-object", default=None)
    ap.add_argument("--passes", choices=["both", "cond"], default="both")
    ap.add_argument("--buffer", choices=["auto", "gpu", "cpu"], default="auto")
    ap.add_argument("--gpu-buffer-gb", type=float, default=4.0)
    ap.add_argument("--ckpt", default="checkpoints/goal_force/step-3000.safetensors", help="relative to goal-force/")
    ap.add_argument("--num-steps", type=int, default=50)
    ap.add_argument("--vram-limit", type=float, default=16.0)
    ap.add_argument("--shard", default=None,
                    help="k/n: run only every n-th run starting at k (patch stage), e.g. 0/2 and 1/2 on two GPUs")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    a.seeds = parse_range(a.seeds)
    if a.shard:
        k, n = (int(v) for v in a.shard.split("/"))
        if not 0 <= k < n:
            raise SystemExit(f"--shard {a.shard}: need 0 <= k < n")
        a.shard = (k, n)
    return a


def main():
    a = parse_args()
    jobs = {j["gen_id"]: j for j in load_jobs(a.inputs_dir)}
    if a.gen_id not in jobs:
        raise SystemExit(f"{a.gen_id} not in {a.inputs_dir}/manifest.csv")
    job = jobs[a.gen_id]
    z, sinfo = load_subspace(a.subspace)
    print(f"probe: {sinfo['key']} ({sinfo['var']}, held-out R2 {sinfo['pooled_r2']:.2f}); "
          f"speed direction U {z['U'].shape}, {len(z['random_U'])} random directions")
    gt_path = (a.gt_video or GT_DIR / f"{a.gen_id.removesuffix('__rr')}.mp4").resolve()
    a.out_dir = a.out_dir.resolve()
    dirs = {k: a.out_dir / k for k in ("videos", "logs", "cache")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    regions, rinfo = build_regions(job["boxes"], frames=parse_range(a.frames), pad=a.pad, end_object=a.end_object)
    print(f"{a.gen_id}: chain {rinfo['chain']}, end {rinfo['end']}; region tokens {rinfo['n_tokens']}")
    if a.stage != "baseline":
        print(f"GT video: {gt_path} ({'found' if gt_path.exists() else 'MISSING'})")
        if not gt_path.exists() and not a.dry_run:
            raise SystemExit(f"GT video not found: {gt_path} (see {GT_DIR}/README.md)")
    if a.stage == "baseline":
        stage_baseline(a, job, dirs, z, sinfo)
    elif a.stage == "check-gt":
        stage_check_gt(a, job, dirs, gt_path, z, sinfo)
    else:
        stage_patch(a, job, dirs, gt_path, regions, rinfo, z, sinfo)


if __name__ == "__main__":
    main()
