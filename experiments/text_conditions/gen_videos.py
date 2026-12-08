"""
Generate Goal Force videos (goal-force mode) for text-condition jobs: one CSV per
(scene, variant, condition), all sharing jobs/images/. Same model loading, VRAM limit,
dataset calibration and negative prompt as experiments/probing/extract_activations.py, so
a job with the default caption reproduces a plain inference run; no activations recorded.

    python experiments/text_conditions/gen_videos.py --jobs-dir experiments/text_conditions/jobs \
        --out-dir /var/tmp/$USER/goalforce/tc/videos --list pilot.txt --shard 0/1

Output: <out-dir>/<job stem>__seed<k>.mp4 (+ .json with the prompt and timing). Existing
videos are skipped, so a killed run can be restarted with the same command.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "probing"))
from extract_activations import NEGATIVE_PROMPT, load_pipe, make_dataset  # noqa: E402
from common import GOAL_FORCE, NUM_FRAMES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs-dir", type=Path, default=HERE / "jobs")
    ap.add_argument("--list", type=Path, default=None, help="file with job stems, one per line; default: all")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=11, help="A's protocol seeds: 11 23 37 51")
    ap.add_argument("--shard", default="0/1", help="i/n: take every n-th job starting at i")
    ap.add_argument("--vram-limit", type=float, default=16.0)
    ap.add_argument("--num-steps", type=int, default=50)
    ap.add_argument("--ckpt", default="checkpoints/goal_force/step-3000.safetensors")
    args = ap.parse_args()

    jobs_dir, out_dir = args.jobs_dir.resolve(), args.out_dir.resolve()
    stems = ([s.strip() for s in args.list.read_text().splitlines() if s.strip()] if args.list
             else sorted(p.stem for p in jobs_dir.glob("*.csv")))
    i, n = (int(v) for v in args.shard.split("/"))
    stems = stems[i::n]
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in stems if not (out_dir / f"{s}__seed{args.seed}.mp4").exists()]
    print(f"shard {args.shard}: {len(todo)} of {len(stems)} jobs to run", flush=True)
    if not todo:
        return

    os.chdir(GOAL_FORCE)                       # relative model paths, as in the official script
    sys.path.insert(0, str(GOAL_FORCE))
    from diffsynth import save_video
    from src.goal_force.utils import safe_collate

    pipe, zc = load_pipe(args.ckpt, args.vram_limit)
    print("zero-conv |w|_1:", zc, flush=True)
    for s in todo:
        t0 = time.time()
        data = safe_collate([make_dataset(str(jobs_dir / f"{s}.csv"))[0]])
        video = pipe(prompt=data["prompt"], negative_prompt=NEGATIVE_PROMPT,
                     input_image=data["video"][0].convert("RGB"), num_frames=NUM_FRAMES,
                     seed=args.seed, tiled=True, controlnet=True, num_inference_steps=args.num_steps,
                     control_signal_video=data["control_video"].to("cuda:0"))
        final = out_dir / f"{s}__seed{args.seed}.mp4"
        tmp = final.with_suffix(".part.mp4")
        save_video(video, str(tmp), fps=15, quality=5)
        tmp.rename(final)
        prompt = data["prompt"][0] if isinstance(data["prompt"], (list, tuple)) else data["prompt"]
        meta = {"job": s, "seed": args.seed, "prompt": prompt, "num_steps": args.num_steps,
                "seconds": round(time.time() - t0, 1), "host": os.uname().nodename}
        final.with_suffix(".json").write_text(json.dumps(meta, indent=1))
        print(f"{s}: {meta['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
