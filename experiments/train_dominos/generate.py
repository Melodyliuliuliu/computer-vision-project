"""
Generate Goal Force videos (direct-force mode) for the inputs written by prepare.py,
with the same pipeline settings as probing / steering / patching
(probing/extract_activations.load_pipe and make_dataset: step-3000 checkpoint, 50 steps,
81 frames, 832x480, the same negative prompt, force normalised over 30-400).

Usage (goalforce env, run from the folder that holds experiments/ and goal-force/):
    python experiments/train_dominos/generate.py --seeds 0 --vram-limit 65
    # two GPUs:
    CUDA_VISIBLE_DEVICES=0 python experiments/train_dominos/generate.py --shard 0/2 --vram-limit 65 &
    CUDA_VISIBLE_DEVICES=1 python experiments/train_dominos/generate.py --shard 1/2 --vram-limit 65 &
Finished videos are skipped on a rerun.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "probing"))
sys.path.insert(0, str(HERE.parent / "patching"))


def parse_range(s):
    out = set()
    for part in str(s).split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part.strip():
            out.add(int(part))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=HERE / "inputs")
    ap.add_argument("--out", type=Path, default=HERE / "generated")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--only", default=None, help="comma list of input names to run")
    ap.add_argument("--shard", default=None, help="k/n: every n-th (input, seed) starting at k")
    ap.add_argument("--ckpt", default="checkpoints/goal_force/step-3000.safetensors")
    ap.add_argument("--num-steps", type=int, default=50)
    ap.add_argument("--vram-limit", type=float, default=16.0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    man = pd.read_csv(a.inputs / "manifest.csv")
    if a.only:
        man = man[man.name.isin(a.only.split(","))]
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    runs = [(r.name, os.path.abspath(a.inputs / r.csv), s) for r in man.itertuples() for s in parse_range(a.seeds)]
    if a.shard:
        k, n = (int(v) for v in a.shard.split("/"))
        runs = runs[k::n]
    todo = [(nm, c, s) for nm, c, s in runs if a.overwrite or not (a.out / f"{nm}__seed{s}.mp4").exists()]
    print(f"{len(runs)} runs, {len(todo)} to do")
    for nm, _, s in todo:
        print(f"  {nm} seed {s}")
    if a.dry_run or not todo:
        return

    from common import GOAL_FORCE
    from extract_activations import load_pipe, make_dataset
    os.chdir(GOAL_FORCE)
    sys.path.insert(0, str(GOAL_FORCE))
    from diffsynth import save_video
    from src.goal_force.utils import safe_collate
    from patch_run import run_pipe
    pipe, _ = load_pipe(a.ckpt, a.vram_limit)
    for nm, csv, seed in todo:
        t0 = time.time()
        data = safe_collate([make_dataset(csv)[0]])
        video = run_pipe(pipe, data, seed, a.num_steps)
        out = a.out / f"{nm}__seed{seed}.mp4"
        save_video(video, str(out), fps=15, quality=5)
        (a.out / f"{nm}__seed{seed}.json").write_text(json.dumps(
            {"name": nm, "seed": seed, "csv": csv, "video": str(out), "seconds": round(time.time() - t0)}))
        print(f"[{nm} seed {seed}] {time.time() - t0:.0f}s -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
