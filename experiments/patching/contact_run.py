"""
Contact-region patching: swap the CAUSE, leave the effect object alone.

Pair patching (patch_run.py) wrote the downstream object's own tokens (Purple) and found
that the object follows them and the scene is rewritten around it. This asks the other
question, on the same pair, site and steps:

    if the collision that should knock Purple over is written into the scene,
    and Purple's own tokens are left as they are, does Purple respond?

Region (token rectangle on the 30 x 52 grid, same place in both generations: fixed camera)
  contact   from the upstream object's box (Wood2, in the generation where the chain is
            intact) up to, not into, the downstream object's box (Purple): the upstream
            object and the gap it falls across. Patched only in the contact window,
            latent frames upstream onset .. downstream onset + 1 (from probing's labels of
            the intact generation; straight: 7-10).
  cause     the same rectangle in latent frames 1-20 (the whole upstream object and gap).
  control   a rectangle of the same size where no object is, frames 1-20: does swapping
            that many tokens disturb the downstream object by itself?
Purple's box is never in a region (checked).

Runs (whole tokens, mode full, hi.L36, steps --steps, cond pass, seed 5), both directions:
  factual -> cf   insert the collision into the broken chain: does Purple fall?
  cf -> factual   remove the collision from the intact chain: does Purple still fall?
plus --self-check: cf -> cf on the cause region (must reproduce the record video).

Stages (as patch_run.py; --dry-run needs no GPU):
  plan     print the regions and the runs, write <out>/contact_plan.json
  record   generate both generations, cache the full tokens of every region
  patch    run the patches
Then: python experiments/patching/measure_contact.py --out-dir $OUT

Usage (goalforce env, from the folder holding experiments/ and goal-force/):
    python experiments/patching/contact_run.py plan   --out-dir $OUT
    python experiments/patching/contact_run.py record --out-dir $OUT
    python experiments/patching/contact_run.py patch  --out-dir $OUT --self-check
Two GPUs: CUDA_VISIBLE_DEVICES=0 ... --shard 0/2 and CUDA_VISIBLE_DEVICES=1 ... --shard 1/2.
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "probing"))
from common import GF_EXP, load_jobs  # noqa: E402
from patcher import ActivationRecorder, CachedPatcher, ProbeReader, basis_from_npz, parse_range  # noqa: E402
from regions import LAT_F, TOK_H, TOK_W, ascii_map, contact_rect, flat_index, free_rect, object_slices, rect_mask  # noqa: E402
import patch_run as pr  # noqa: E402

FACTUAL = "straight_domino_line__factual__rr"
CF = "straight_domino_line__move__edit_012_obj03__cf__rr"


def contact_window(labels, gen, up, down):
    on = labels[labels.gen_id == gen].groupby("object").onset_k.first()
    if pd.isna(on.get(up)) or pd.isna(on.get(down)):
        raise SystemExit(f"{gen}: no onset for {up} or {down}; pass --contact-frames")
    return f"{int(on[up])}-{min(int(on[down]) + 1, LAT_F - 1)}"


def build(a, jobs):
    fj, cj = jobs[a.factual], jobs[a.cf]
    sf, sc = object_slices(fj["boxes"]), object_slices(cj["boxes"])
    for o in (a.upstream, a.downstream):
        if o not in sf:
            raise SystemExit(f"{o} not in {a.factual}")
    if sf[a.downstream] != sc.get(a.downstream):
        raise SystemExit(f"{a.downstream} sits differently in the two generations")
    rect = contact_rect(sf[a.upstream], sf[a.downstream])
    m_rect = rect_mask(rect, [1])[1]
    bad = sorted({o for g in (sf, sc) for o, s in g.items()
                  if o != a.upstream and (rect_mask(s, [1])[1] & m_rect).any()})
    if bad:
        raise SystemExit(f"contact region {rect} overlaps {bad}")
    ctrl = free_rect(rect, list(sf.values()) + list(sc.values()))
    cw = a.contact_frames or contact_window(pd.read_csv(a.labels), a.factual, a.upstream, a.downstream)
    regions = {"contact": (rect, parse_range(cw)), "cause": (rect, parse_range(a.frames)),
               "control": (ctrl, parse_range(a.frames))}
    runs = []
    for src, tgt in ((a.factual, a.cf), (a.cf, a.factual)):
        for name in ("contact", "cause", "control"):
            runs.append({"source": src, "target": tgt, "region": name})
    if a.self_check:
        runs.insert(0, {"source": a.cf, "target": a.cf, "region": "cause"})
    return regions, runs


def stem(r, regions, seed):
    rect, fr = regions[r["region"]]
    src = "self" if r["source"] == r["target"] else pr.short(r["source"])
    return f"{r['target']}__src-{src}__region-{r['region']}@{fr[0]}-{fr[-1]}__full__seed{seed}"


def region_idx(regions, name):
    rect, fr = regions[name]
    return flat_index(rect_mask(rect, fr))


def cache_file(dirs, g, seed):
    return dirs["cache"] / f"contact_acts__{g}__seed{seed}.pt"


def stage_plan(a, jobs, regions, runs):
    sl = object_slices(jobs[a.factual]["boxes"])
    show = dict(sl)
    for name in ("cause", "control"):
        show[f"[{name}]"] = regions[name][0]
    pic, legend = ascii_map(show)
    print(pic)
    for ch, n in legend.items():
        print(f"  {ch} {n}: rows {show[n][0]}-{show[n][1]}, cols {show[n][2]}-{show[n][3]}")
    for name, (rect, fr) in regions.items():
        print(f"region {name:8s} rows {rect[0]}-{rect[1]} cols {rect[2]}-{rect[3]}, latent frames "
              f"{fr[0]}-{fr[-1]}: {len(region_idx(regions, name))} tokens")
    print(f"\n{len(runs)} patch runs:")
    for r in runs:
        print("  " + stem(r, regions, a.seed))
    plan = {"factual": a.factual, "cf": a.cf, "upstream": a.upstream, "downstream": a.downstream,
            "steps": a.steps, "regions": {k: {"rect": list(v[0]), "frames": [v[1][0], v[1][-1]]}
                                          for k, v in regions.items()}, "runs": runs}
    (a.out_dir / "contact_plan.json").write_text(json.dumps(plan, indent=1))


def stage_record(a, jobs, z, sinfo, dirs, regions):
    steps = parse_range(a.steps)
    names, B = basis_from_npz(z)
    full_idx = np.unique(np.concatenate([region_idx(regions, n) for n in regions]))
    gens = [a.factual, a.cf]
    todo = pr.shard([g for g in gens if a.overwrite or not (dirs["logs"] / f"record__{g}__seed{a.seed}.json").exists()], a)
    print(f"record {gens}: {len(full_idx)} region tokens cached per step, to do {todo}")
    if a.dry_run or not todo:
        return
    import torch
    from diffsynth import save_video
    pipe, zc = pr.load_pipeline(a)
    pr.check_site(pipe, sinfo)
    for g in todo:
        t0 = time.time()
        job = jobs[g]
        rec = ActivationRecorder(torch, pipe.dit.blocks, sinfo["layer"], steps, B, full_idx, "cond", pipe.dit2)
        reader = ProbeReader(torch, pipe.dit.blocks, sinfo["layer"], sinfo["step"], z, pr.participants(job),
                             (LAT_F, TOK_H, TOK_W), pipe.dit2)
        video = pr.run_with(pipe, pr.job_data(job), a.seed, a.num_steps, [rec, reader])
        vpath = dirs["videos"] / f"{g}__seed{a.seed}__record.mp4"
        save_video(video, str(vpath), fps=15, quality=5)
        meta = {"gen_id": g, "seed": a.seed, "layer": sinfo["layer"], "steps": steps, "passes": "cond",
                "basis_names": names, "regions": {k: [list(v[0]), [v[1][0], v[1][-1]]] for k, v in regions.items()}}
        cp = cache_file(dirs, g, a.seed)
        tmp = cp.with_name(f"{cp.name}.{os.getpid()}.tmp")
        torch.save(rec.cache(meta), tmp)
        os.replace(tmp, cp)
        log = {"kind": "record", **meta, "video": str(vpath), "cache": str(cp),
               "probe_readout": {"site": sinfo["key"], "pred_log_speed": reader.pred},
               "step_info": rec.counter.step_info, "zero_conv_l1": zc, "seconds": round(time.time() - t0)}
        (dirs["logs"] / f"record__{g}__seed{a.seed}.json").write_text(json.dumps(log, indent=1))
        print(f"[record {g}] {time.time() - t0:.0f}s")


def stage_patch(a, jobs, z, sinfo, dirs, regions, runs):
    steps = parse_range(a.steps)
    names, _ = basis_from_npz(z)
    todo = [r for r in runs if a.overwrite or not (dirs["logs"] / f"{stem(r, regions, a.seed)}.json").exists()]
    print(f"{len(runs)} runs, {len(todo)} to do")
    todo = pr.shard(todo, a)
    for r in todo:
        print(f"  {stem(r, regions, a.seed)}  ({len(region_idx(regions, r['region']))} tokens)")
    if a.dry_run or not todo:
        return
    missing = sorted({r["source"] for r in todo if not cache_file(dirs, r["source"], a.seed).exists()})
    if missing:
        raise SystemExit(f"no record cache for {missing}: run the record stage first")
    import torch
    from diffsynth import save_video
    pipe, zc = pr.load_pipeline(a)
    pr.check_site(pipe, sinfo)
    caches = {}
    for r in todo:
        t0 = time.time()
        src, tgt = r["source"], jobs[r["target"]]
        if src not in caches:
            caches.clear()
            caches[src] = torch.load(cache_file(dirs, src, a.seed), weights_only=False)
        cache = caches[src]
        if not set(steps) <= set(cache["meta"]["steps"]):
            raise SystemExit(f"cache of {src} lacks steps {steps}")
        idx = region_idx(regions, r["region"])
        p = CachedPatcher(torch, pipe.dit.blocks, sinfo["layer"], steps, idx, cache, "full", names, "cond", pipe.dit2)
        reader = ProbeReader(torch, pipe.dit.blocks, sinfo["layer"], sinfo["step"], z, pr.participants(tgt),
                             (LAT_F, TOK_H, TOK_W), pipe.dit2)
        video = pr.run_with(pipe, pr.job_data(tgt), a.seed, a.num_steps, [p, reader])
        s = stem(r, regions, a.seed)
        vpath = dirs["videos"] / f"{s}.mp4"
        save_video(video, str(vpath), fps=15, quality=5)
        rect, fr = regions[r["region"]]
        log = {"kind": "patch", "stem": s, "pair_id": "contact", "edit_type": "move",
               "source": src, "target": r["target"], "objects": [], "mode": "full",
               "region": r["region"], "region_rect": list(rect), "region_frames": [fr[0], fr[-1]],
               "self": src == r["target"], "seed": a.seed, "site": sinfo["key"], "steps": steps,
               "n_tokens": int(len(idx)), "video": str(vpath),
               "probe_readout": {"site": sinfo["key"], "pred_log_speed": reader.pred},
               "change_per_step": p.diff_log, "step_info": p.counter.step_info, "zero_conv_l1": zc,
               "seconds": round(time.time() - t0)}
        (dirs["logs"] / f"{s}.json").write_text(json.dumps(log, indent=1))
        print(f"[{s}] {time.time() - t0:.0f}s")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=["plan", "record", "patch"])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--inputs-dir", type=Path, default=GF_EXP / "rerender" / "inputs_P1")
    ap.add_argument("--subspace", type=Path, default=pr.SUBSPACE)
    ap.add_argument("--labels", type=Path, default=pr.LABELS)
    ap.add_argument("--factual", default=FACTUAL)
    ap.add_argument("--cf", default=CF)
    ap.add_argument("--upstream", default="Domino_Wood2")
    ap.add_argument("--downstream", default="Domino_Purple")
    ap.add_argument("--contact-frames", default=None, help="e.g. 7-10; default from the labels' onsets")
    ap.add_argument("--frames", default="1-20", help="latent frames of the cause and control regions")
    ap.add_argument("--steps", default="10-20")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--ckpt", default="checkpoints/goal_force/step-3000.safetensors")
    ap.add_argument("--num-steps", type=int, default=50)
    ap.add_argument("--vram-limit", type=float, default=16.0)
    ap.add_argument("--shard", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.shard:
        k, n = (int(v) for v in a.shard.split("/"))
        a.shard = (k, n)
    a.out_dir, a.inputs_dir, a.labels = a.out_dir.resolve(), a.inputs_dir.resolve(), a.labels.resolve()
    return a


def main(argv=None):
    a = parse_args(argv)
    dirs = {k: a.out_dir / k for k in ("videos", "logs", "cache")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    jobs = {j["gen_id"]: j for j in load_jobs(a.inputs_dir)}
    for j in jobs.values():
        j["csv"] = os.path.abspath(j["csv"])
    regions, runs = build(a, jobs)
    if a.stage == "plan":
        stage_plan(a, jobs, regions, runs)
        return
    z, sinfo = pr.load_subspace(a.subspace)
    if a.stage == "record":
        stage_record(a, jobs, z, sinfo, dirs, regions)
    else:
        stage_patch(a, jobs, z, sinfo, dirs, regions, runs)


if __name__ == "__main__":
    main()
