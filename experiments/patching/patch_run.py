"""
Pair activation patching of Goal Force, set up exactly as probing: the speed direction U
that probing found at hi.L36@s15, Goal Force's own generations (seed 5) of the 21
factual / counterfactual pairs, object-pooled first-frame boxes, the optical-flow speed
label of make_labels.py. Probing showed that U reads speed and, simulated on pooled
features, that swapping the U component between the two generations of a pair moves the
readout with the label (pair check r 0.88). This runs that swap inside the generation:

    does the patched object's speed in the VIDEO move toward the source generation's?
    (and do objects that were not patched follow?)

Stages (one model load each; --dry-run on any of them needs no GPU):
  plan     CPU. For every pair and direction (factual -> cf, cf -> factual), the shared
           participant objects (same token box in both generations) and their label
           difference d = m_src - m_tgt, m = mean log(1+speed) over latent frames 1-20,
           from probing's labels (results_rr/labels/object_frames.csv, the same seed-5
           videos). Keeps objects with |d| >= --min-diff, the --max-pairs pairs with the
           largest |d|, --max-objects objects per direction. Writes <out>/plan.csv (edit it
           freely; patch reads it).
  record   Generate every generation in plan.csv once (= probing's generation; the
           baseline for measure_patch.py) and cache, at hi.L36, steps --steps, passes
           --passes: the projection of every token on [U, random_U] and the full activation
           on the tokens of the objects it is a source for. Also the probe readout of every
           object at s15.
  patch    For each plan row and mode: target generation with the source's cached value
           written on the object's tokens (latent frames 1-20) at hi.L36, steps --steps.
             speed     only the component along U      (h + ((h_src - h) U) U^T)
             rand<i>   only the component along random_U[i]  (control)
             full      the whole token                  (upper reference)
           --self-check adds, on the first target, the source = the target itself (must
           reproduce the record-stage video). --union adds one run per direction with all
           of its plan objects patched together.

Usage (goalforce env; run from the folder that holds experiments/ and goal-force/):
    python experiments/patching/patch_run.py plan   --out-dir $OUT
    python experiments/patching/patch_run.py record --out-dir $OUT
    python experiments/patching/patch_run.py patch  --out-dir $OUT --self-check
    python experiments/patching/measure_patch.py --out-dir $OUT
Two GPUs: the same command twice with CUDA_VISIBLE_DEVICES=0 ... --shard 0/2 and
CUDA_VISIBLE_DEVICES=1 ... --shard 1/2.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROBING = HERE.parent / "probing"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROBING))
from common import GF_EXP, GOAL_FORCE, NUM_FRAMES, TOK_H, TOK_W, load_jobs  # noqa: E402
from patcher import ActivationRecorder, CachedPatcher, ProbeReader, basis_from_npz, install_wrapper, parse_range  # noqa: E402
from regions import LAT_F, flat_index, object_mask, object_slices, shared_objects, union_mask  # noqa: E402

SUBSPACE = PROBING / "results_rr" / "subspaces_speed_L36" / "speed.npz"
LABELS = PROBING / "results_rr" / "labels" / "object_frames.csv"
HIDDEN = 5120


# ---------------------------------------------------------------- helpers

def short(gen_id):
    """straight_domino_line__move__edit_012_obj03__cf__rr -> move__edit_012_obj03__cf"""
    return gen_id.split("__", 1)[1].removesuffix("__rr")


def load_subspace(path):
    z = np.load(path)
    info = json.loads(Path(path).with_suffix(".json").read_text())
    if info.get("expert") != "hi":
        raise SystemExit(f"{path}: probe from expert {info.get('expert')}; this script assumes hi")
    return z, info


def participants(job):
    sl = object_slices(job["boxes"])
    return {n: s for n, s in sl.items() if job["participant"].get(n, "bystander") != "bystander"}


def mean_log_speed(df, frames):
    d = df[df.k.isin(frames)]
    return d.assign(ls=np.log1p(d.speed)).groupby(["gen_id", "object"]).ls.mean()


def pairs_from_manifest(inputs_dir):
    man = pd.read_csv(Path(inputs_dir) / "manifest.csv")
    return [(r.pair_id, Path(r.factual_csv).stem, Path(r.counterfactual_csv).stem, r.edit_type)
            for r in man.itertuples()]


def cache_path(dirs, gen_id, seed):
    return dirs["cache"] / f"acts__{gen_id}__seed{seed}.pt"


def stem_for(row, mode, seed):
    obj = row["object"].replace("+", "-")
    src = "self" if row["source"] == row["target"] else short(row["source"])
    return f"{row['target']}__src-{src}__{obj}__{mode}__seed{seed}"


# ---------------------------------------------------------------- plan

def stage_plan(a, jobs):
    lab = pd.read_csv(a.labels)
    frames = parse_range(a.frames)
    m = mean_log_speed(lab, frames)
    have = set(m.index.get_level_values(0))
    rows = []
    for pair_id, f, cf, et in pairs_from_manifest(a.inputs_dir):
        if a.edit_types and et not in a.edit_types:
            continue
        if f not in jobs or cf not in jobs:
            continue
        if f not in have or cf not in have:
            print(f"skip {pair_id}: no labels for {f if f not in have else cf}")
            continue
        shared = [o for o in shared_objects(jobs[f]["boxes"], jobs[cf]["boxes"]) if o in participants(jobs[f])]
        for src, tgt in ((cf, f), (f, cf)):
            for o in shared:
                ms, mt = float(m.get((src, o), np.nan)), float(m.get((tgt, o), np.nan))
                rows.append({"pair_id": pair_id, "edit_type": et, "source": src, "target": tgt, "object": o,
                             "participant": jobs[tgt]["participant"].get(o), "is_trigger": o == jobs[tgt]["trigger"],
                             "m_src": round(ms, 4), "m_tgt": round(mt, 4), "d": round(ms - mt, 4)})
    allp = pd.DataFrame(rows)
    if allp.empty:
        raise SystemExit("no pairs with labels")
    allp["abs_d"] = allp.d.abs()
    allp.sort_values("abs_d", ascending=False).to_csv(a.out_dir / "plan_all.csv", index=False)
    keep = allp[allp.abs_d >= a.min_diff]
    if a.pairs:
        keep = keep[keep.pair_id.apply(lambda p: any(s in p for s in a.pairs))]
    # mirrored pairs (e.g. mass 1->4 and 4->1 on the same scene) are the same two videos: keep one
    sig = {}
    for pid, g in allp.groupby("pair_id"):
        sig[pid] = (jobs[g.target.iloc[0]]["scene_id"],
                    tuple(sorted((o, tuple(sorted((round(x.m_src, 3), round(x.m_tgt, 3)))))
                                 for o, x in g.drop_duplicates("object").set_index("object").iterrows())))
    order = keep.groupby("pair_id").abs_d.max().sort_values(ascending=False).index
    top_pairs, seen, per_scene = [], set(), {}
    for pid in order:
        scene = sig[pid][0]
        if sig[pid] in seen or per_scene.get(scene, 0) >= a.max_per_scene:
            continue
        seen.add(sig[pid])
        per_scene[scene] = per_scene.get(scene, 0) + 1
        top_pairs.append(pid)
    top_pairs = top_pairs[:a.max_pairs]
    keep = keep[keep.pair_id.isin(top_pairs)]
    keep = (keep.sort_values("abs_d", ascending=False).groupby(["pair_id", "source"]).head(a.max_objects)
            .sort_values(["pair_id", "source", "abs_d"], ascending=[True, True, False]))
    keep.drop(columns="abs_d").to_csv(a.out_dir / "plan.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"label differences (frames {frames[0]}-{frames[-1]}, shared participants, both directions): "
          f"{len(allp)} rows, {int((allp.abs_d >= a.min_diff).sum())} with |d| >= {a.min_diff} "
          f"(label SD 0.486) -> {a.out_dir / 'plan_all.csv'}")
    print(f"\nplan: {len(keep)} rows, {keep.pair_id.nunique()} pairs -> {a.out_dir / 'plan.csv'}")
    print(keep[["pair_id", "source", "target", "object", "m_src", "m_tgt", "d"]]
          .assign(pair_id=keep.pair_id.str.replace("rq2/", ""), source=keep.source.map(short),
                  target=keep.target.map(short)).to_string(index=False))


def read_plan(a):
    p = a.out_dir / "plan.csv"
    if not p.exists():
        raise SystemExit(f"{p} missing: run the plan stage first")
    return pd.read_csv(p).to_dict("records")


# ---------------------------------------------------------------- pipeline

def load_pipeline(a):
    from extract_activations import load_pipe
    os.chdir(GOAL_FORCE)
    sys.path.insert(0, str(GOAL_FORCE))
    return load_pipe(a.ckpt, a.vram_limit)


def job_data(job, cache={}):
    from extract_activations import make_dataset
    from src.goal_force.utils import safe_collate
    if job["gen_id"] not in cache:
        cache[job["gen_id"]] = safe_collate([make_dataset(job["csv"])[0]])
    return cache[job["gen_id"]]


def run_pipe(pipe, data, seed, num_steps):
    from extract_activations import NEGATIVE_PROMPT
    return pipe(prompt=data["prompt"], negative_prompt=NEGATIVE_PROMPT,
                input_image=data["video"][0].convert("RGB"), num_frames=NUM_FRAMES,
                seed=seed, tiled=True, controlnet=True, num_inference_steps=num_steps,
                control_signal_video=data["control_video"].to("cuda:0"))


def run_with(pipe, data, seed, num_steps, hooks):
    """hooks: objects with .wrap and .remove, registered in the order given."""
    undos = [install_wrapper(pipe, h.wrap) for h in hooks]
    try:
        return run_pipe(pipe, data, seed, num_steps)
    finally:
        for u in reversed(undos):
            u()
        for h in hooks:
            h.remove()


def check_site(pipe, sinfo):
    if sinfo["layer"] >= len(pipe.dit.blocks):
        raise SystemExit(f"probe layer {sinfo['layer']} >= {len(pipe.dit.blocks)} blocks")


def shard(items, a):
    if not a.shard:
        return items
    k, n = a.shard
    print(f"shard {k}/{n}: {len(items[k::n])} of {len(items)}")
    return items[k::n]


# ---------------------------------------------------------------- record

def stage_record(a, jobs, z, sinfo, dirs):
    plan = read_plan(a)
    steps, frames = parse_range(a.steps), parse_range(a.frames)
    names, B = basis_from_npz(z)
    full_objs = {}                                     # generation -> objects it is a source for
    for r in plan:
        full_objs.setdefault(r["source"], set()).update(r["object"].split("+"))
        full_objs.setdefault(r["target"], set())
    if a.self_check:
        t = plan[0]["target"]
        full_objs[t].update(plan[0]["object"].split("+"))
    gens = sorted(full_objs)
    todo = [g for g in gens if a.overwrite or not (dirs["logs"] / f"record__{g}__seed{a.seed}.json").exists()]
    todo = shard(todo, a)
    n_pass = 1 if a.passes == "cond" else 2
    for g in gens:
        sl = object_slices(jobs[g]["boxes"])
        n_full = len(flat_index(union_mask([sl[o] for o in full_objs[g]], frames))) if full_objs[g] else 0
        gb = (n_full * HIDDEN * 2 + TOK_H * TOK_W * LAT_F * len(names) * 4) * len(steps) * n_pass / 1e9
        print(f"  {g}: full cache for {sorted(full_objs[g]) or '-'} ({n_full} tokens), ~{gb:.2f} GB"
              f"{'' if g in todo else '  [done]'}")
    if a.dry_run or not todo:
        return
    import torch
    from diffsynth import save_video
    pipe, zc = load_pipeline(a)
    check_site(pipe, sinfo)
    blocks = pipe.dit.blocks
    for g in todo:
        t0 = time.time()
        job = jobs[g]
        sl = object_slices(job["boxes"])
        full_idx = flat_index(union_mask([sl[o] for o in full_objs[g]], frames)) if full_objs[g] else None
        rec = ActivationRecorder(torch, blocks, sinfo["layer"], steps, B, full_idx, a.passes, pipe.dit2)
        reader = ProbeReader(torch, blocks, sinfo["layer"], sinfo["step"], z, participants(job),
                             (LAT_F, TOK_H, TOK_W), pipe.dit2)
        video = run_with(pipe, job_data(job), a.seed, a.num_steps, [rec, reader])
        vpath = dirs["videos"] / f"{g}__seed{a.seed}__record.mp4"
        save_video(video, str(vpath), fps=15, quality=5)
        meta = {"gen_id": g, "seed": a.seed, "layer": sinfo["layer"], "steps": steps, "passes": a.passes,
                "frames": frames, "basis_names": names, "full_objects": sorted(full_objs[g])}
        cp = cache_path(dirs, g, a.seed)
        tmp = cp.with_name(f"{cp.name}.{os.getpid()}.tmp")
        torch.save(rec.cache(meta), tmp)
        os.replace(tmp, cp)
        log = {"kind": "record", **meta, "video": str(vpath), "cache": str(cp),
               "probe_readout": {"site": sinfo["key"], "pred_log_speed": reader.pred},
               "step_info": rec.counter.step_info, "zero_conv_l1": zc, "seconds": round(time.time() - t0)}
        (dirs["logs"] / f"record__{g}__seed{a.seed}.json").write_text(json.dumps(log, indent=1))
        print(f"[record {g}] {time.time() - t0:.0f}s -> {vpath.name}")


# ---------------------------------------------------------------- patch

def patch_runs(a, plan):
    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    rows = [dict(r) for r in plan]
    if a.union:
        for (pid, s, t), grp in pd.DataFrame(plan).groupby(["pair_id", "source", "target"], sort=False):
            if len(grp) > 1:
                rows.append({**grp.iloc[0].to_dict(), "object": "+".join(grp.object)})
    runs = [(r, m) for r in rows for m in modes]
    if a.self_check:
        r0 = {**plan[0], "source": plan[0]["target"]}
        runs = [(r0, "speed"), (r0, "full")] + runs
    return runs


def stage_patch(a, jobs, z, sinfo, dirs):
    plan = read_plan(a)
    steps, frames = parse_range(a.steps), parse_range(a.frames)
    names, _ = basis_from_npz(z)
    runs = patch_runs(a, plan)
    for r, m in runs:
        if m != "full" and m not in names:
            raise SystemExit(f"mode {m}: use full or one of {names}")
    todo = [(r, m) for r, m in runs
            if a.overwrite or not (dirs["logs"] / f"{stem_for(r, m, a.seed)}.json").exists()]
    print(f"{len(runs)} runs, {len(todo)} to do (plan rows x modes {a.modes}"
          f"{', + self-check' if a.self_check else ''}{', + union' if a.union else ''})")
    todo = shard(todo, a)
    for r, m in todo:
        sl = object_slices(jobs[r["target"]]["boxes"])
        n = len(flat_index(union_mask([sl[o] for o in r["object"].split("+")], frames)))
        print(f"  {stem_for(r, m, a.seed)}  ({n} tokens)")
    if a.dry_run or not todo:
        return
    missing = sorted({r["source"] for r, _ in todo if not cache_path(dirs, r["source"], a.seed).exists()})
    if missing:
        raise SystemExit(f"no record cache for {missing}: run the record stage first")
    import torch
    from diffsynth import save_video
    pipe, zc = load_pipeline(a)
    check_site(pipe, sinfo)
    blocks = pipe.dit.blocks
    caches = {}
    for r, m in todo:
        t0 = time.time()
        tgt, src = jobs[r["target"]], r["source"]
        if src not in caches:
            caches.clear()                                 # one source in memory at a time
            caches[src] = torch.load(cache_path(dirs, src, a.seed), weights_only=False)
        cache = caches[src]
        cm = cache["meta"]
        if cm["layer"] != sinfo["layer"] or not set(steps) <= set(cm["steps"]):
            raise SystemExit(f"cache of {src}: layer {cm['layer']} steps {cm['steps']} do not cover L{sinfo['layer']} {steps}")
        if a.passes == "both" and cm["passes"] != "both":
            raise SystemExit(f"cache of {src} has the cond pass only; re-record with --passes both")
        objs = r["object"].split("+")
        sl = object_slices(tgt["boxes"])
        src_sl = object_slices(jobs[src]["boxes"])
        if any(src_sl.get(o) != sl.get(o) for o in objs):
            raise SystemExit(f"{stem_for(r, m, a.seed)}: token box differs between source and target")
        idx = flat_index(union_mask([sl[o] for o in objs], frames))
        p = CachedPatcher(torch, blocks, sinfo["layer"], steps, idx, cache, m, names, a.passes, pipe.dit2)
        reader = ProbeReader(torch, blocks, sinfo["layer"], sinfo["step"], z, participants(tgt),
                             (LAT_F, TOK_H, TOK_W), pipe.dit2)
        video = run_with(pipe, job_data(tgt), a.seed, a.num_steps, [p, reader])   # reader after patcher
        stem = stem_for(r, m, a.seed)
        vpath = dirs["videos"] / f"{stem}.mp4"
        save_video(video, str(vpath), fps=15, quality=5)
        log = {"kind": "patch", "stem": stem, "pair_id": r["pair_id"], "edit_type": r["edit_type"],
               "source": src, "target": r["target"], "objects": objs, "mode": m,
               "self": src == r["target"], "seed": a.seed, "site": sinfo["key"], "layer": sinfo["layer"],
               "steps": steps, "frames": frames, "passes": a.passes, "n_tokens": int(len(idx)),
               "plan_d": r.get("d"), "video": str(vpath),
               "probe_readout": {"site": sinfo["key"], "pred_log_speed": reader.pred},
               "change_per_step": p.diff_log, "step_info": p.counter.step_info, "zero_conv_l1": zc,
               "seconds": round(time.time() - t0)}
        (dirs["logs"] / f"{stem}.json").write_text(json.dumps(log, indent=1))
        print(f"[{stem}] {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- main

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=["plan", "record", "patch"])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--inputs-dir", type=Path, default=GF_EXP / "rerender" / "inputs_P1")
    ap.add_argument("--subspace", type=Path, default=SUBSPACE, help="probing's speed.npz (+ speed.json next to it)")
    ap.add_argument("--labels", type=Path, default=LABELS, help="probing's object_frames.csv (plan stage)")
    ap.add_argument("--seed", type=int, default=5, help="5 = the seed of probing's generations")
    ap.add_argument("--steps", default="10-20", help="denoising steps patched / cached (high-noise expert)")
    ap.add_argument("--frames", default="1-20", help="latent frames of the object regions and of the label mean")
    ap.add_argument("--passes", choices=["cond", "both"], default="cond",
                    help="CFG passes recorded and patched; cond = the pass probing read (as steering)")
    # plan
    ap.add_argument("--min-diff", type=float, default=0.10, help="min |d| in log(1+speed) (label SD 0.486)")
    ap.add_argument("--max-pairs", type=int, default=4)
    ap.add_argument("--max-per-scene", type=int, default=2, help="pairs per scene")
    ap.add_argument("--max-objects", type=int, default=1, help="objects per pair and direction")
    ap.add_argument("--pairs", nargs="*", default=None, help="substrings of pair ids to keep")
    ap.add_argument("--edit-types", nargs="*", default=None, help="e.g. move delete scale")
    # patch
    ap.add_argument("--modes", default="speed,rand0,rand1,full")
    ap.add_argument("--self-check", action="store_true", help="add source = target runs (must equal the record video)")
    ap.add_argument("--union", action="store_true", help="add one run per direction with all its plan objects")
    # run
    ap.add_argument("--ckpt", default="checkpoints/goal_force/step-3000.safetensors", help="relative to goal-force/")
    ap.add_argument("--num-steps", type=int, default=50)
    ap.add_argument("--vram-limit", type=float, default=16.0)
    ap.add_argument("--shard", default=None, help="k/n: every n-th item from k (record and patch)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.shard:
        k, n = (int(v) for v in a.shard.split("/"))
        if not 0 <= k < n:
            raise SystemExit(f"--shard {a.shard}: need 0 <= k < n")
        a.shard = (k, n)
    a.out_dir = a.out_dir.resolve()
    a.inputs_dir = a.inputs_dir.resolve()
    a.labels = a.labels.resolve()
    return a


def main(argv=None):
    a = parse_args(argv)
    dirs = {k: a.out_dir / k for k in ("videos", "logs", "cache")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    jobs = {j["gen_id"]: j for j in load_jobs(a.inputs_dir)}
    for j in jobs.values():
        j["csv"] = os.path.abspath(j["csv"])
    z, sinfo = load_subspace(a.subspace)
    steps = parse_range(a.steps)
    if max(steps) > 20 or sinfo["step"] not in steps:
        print(f"WARNING: steps {a.steps}: the direction is from the high-noise expert (steps 0-20) "
              f"and the probe reads at step {sinfo['step']}")
    print(f"probe {sinfo['key']} (held-out R2 {sinfo['pooled_r2']:.2f}), steps {steps[0]}-{steps[-1]}, "
          f"passes {a.passes}, seed {a.seed}")
    if a.stage == "plan":
        stage_plan(a, jobs)
    elif a.stage == "record":
        stage_record(a, jobs, z, sinfo, dirs)
    else:
        stage_patch(a, jobs, z, sinfo, dirs)


if __name__ == "__main__":
    main()
