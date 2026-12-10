"""
Text-force baseline: base Wan2.2-I2V-A14B, no force ControlNet, the force described in the caption.

Goal Force is Wan2.2-I2V-A14B plus a ControlNet that reads the force as a control video.
This runs the same backbone with the ControlNet removed and the force written in the
prompt instead, on the domino scene-edit counterfactuals (delete / move / scale; mass
edits are left out because a mass change is invisible in the image and given to Goal
Force only through its control signal). Same first frames, seed, resolution, 81 frames,
50 steps and negative prompt as the Goal Force generations, so the two can be compared
pair by pair.

Captions (identical for a factual and its counterfactuals: the force is the same, only
the scene differs, so the outcome has to come from the image):
  p1force       Goal Force's P1 caption + one sentence saying which domino is pushed, in
                which direction, and that the push is light (force 30, the bottom of
                Goal Force's 30-400 range). P1 itself says "causing a chain reaction".
  neutralforce  a neutral scene sentence + the same force sentence, with no outcome words.
The force sentence never says what happens next.

Usage (goalforce env, from the folder holding experiments/ and goal-force/):
    python experiments/baseline_text_force/run_wan_text.py plan --out-dir $OUT
    CUDA_VISIBLE_DEVICES=0 python experiments/baseline_text_force/run_wan_text.py run --out-dir $OUT --shard 0/2 &
    CUDA_VISIBLE_DEVICES=1 python experiments/baseline_text_force/run_wan_text.py run --out-dir $OUT --shard 1/2 &
Options: --captions p1force,neutralforce   --seeds 5,6   --dry-run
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
from common import GF_EXP, GOAL_FORCE, load_jobs  # noqa: E402

SCENES = ["straight_domino_line", "l_turn_domino_obstacle_course"]
EDITS = {"delete", "move", "scale"}
FORCE_TEXT = {
    "straight_domino_line": "The teal domino at the far left is given a light push to the right.",
    "l_turn_domino_obstacle_course": "The red domino at the front is given a light push toward the back right.",
}
NEUTRAL = "Several dominoes stand upright on the floor."
CAPTIONS = ("p1force", "neutralforce")
NUM_FRAMES = 81


def select_jobs(inputs_dir):
    jobs = []
    for j in load_jobs(inputs_dir):
        j["scene"] = j["scene_id"].split("/")[-1]
        if j["scene"] not in SCENES:
            continue
        if j["gen_id"] == f"{j['scene']}__factual__rr" or (j["role"] == "cf" and j["edit_type"] in EDITS):
            jobs.append(j)
    return sorted(jobs, key=lambda j: (j["scene"], j["role"] != "factual", j["gen_id"]))


def caption(job, kind):
    import pandas as pd
    force = FORCE_TEXT[job["scene"]]
    if kind == "p1force":
        p1 = str(pd.read_csv(job["csv"]).iloc[0].caption).strip()
        return f"{p1} {force}"
    if kind == "neutralforce":
        return f"{NEUTRAL} {force}"
    raise ValueError(kind)


def stem(job, kind, seed):
    return f"{job['gen_id']}__wan-text-{kind}__seed{seed}"


def load_base_pipe(vram_limit):
    """Goal Force's loader (probing/extract_activations.load_pipe) without the ControlNet:
    the same Wan2.2-I2V-A14B experts, text encoder and VAE files."""
    import torch
    from src.goal_force.wan_video_new import ModelConfig, WanVideoPipeline
    hi = [f"./models/Wan-AI/Wan2.2-I2V-A14B/high_noise_model/diffusion_pytorch_model-0000{i}-of-00006.safetensors" for i in range(1, 7)]
    lo = [p.replace("high_noise_model", "low_noise_model") for p in hi]
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda:0",
        tokenizer_config=ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/*",
                                     path="./models/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl"),
        model_configs=[
            ModelConfig(model_id="Wan-AI/Wan2.2-I2V-A14B", origin_file_pattern="high_noise_model/diffusion_pytorch_model*.safetensors", offload_device="cpu", path=hi),
            ModelConfig(model_id="Wan-AI/Wan2.2-I2V-A14B", origin_file_pattern="low_noise_model/diffusion_pytorch_model*.safetensors", offload_device="cpu", path=lo),
            ModelConfig(model_id="Wan-AI/Wan2.2-I2V-A14B", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth", offload_device="cpu", path="./models/Wan-AI/Wan2.1-T2V-1.3B/models_t5_umt5-xxl-enc-bf16.pth"),
            ModelConfig(model_id="Wan-AI/Wan2.2-I2V-A14B", origin_file_pattern="Wan2.1_VAE.pth", offload_device="cpu", path="./models/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"),
        ],
        controlnet=False,
    )
    if getattr(pipe, "controlnet", None) is not None or "controlnet" in pipe.in_iteration_models:
        raise SystemExit("pipeline still has a ControlNet")
    pipe.enable_vram_management(vram_limit=vram_limit)
    return pipe


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=["plan", "run"])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--inputs-dir", type=Path, default=GF_EXP / "rerender" / "inputs_P1")
    ap.add_argument("--captions", default="p1force", help=f"comma list of {CAPTIONS}")
    ap.add_argument("--seeds", default="5")
    ap.add_argument("--num-steps", type=int, default=50)
    ap.add_argument("--vram-limit", type=float, default=16.0)
    ap.add_argument("--shard", default=None, help="k/n")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    a.captions = [c.strip() for c in a.captions.split(",") if c.strip()]
    bad = [c for c in a.captions if c not in CAPTIONS]
    if bad:
        raise SystemExit(f"unknown captions {bad}; choose from {CAPTIONS}")
    a.seeds = [int(s) for s in a.seeds.split(",")]
    a.out_dir, a.inputs_dir = a.out_dir.resolve(), a.inputs_dir.resolve()
    return a


def main(argv=None):
    a = parse_args(argv)
    (a.out_dir / "videos").mkdir(parents=True, exist_ok=True)
    (a.out_dir / "logs").mkdir(parents=True, exist_ok=True)
    jobs = select_jobs(a.inputs_dir)
    for j in jobs:
        j["csv"] = os.path.abspath(j["csv"])
    runs = [(j, c, s) for j in jobs for c in a.captions for s in a.seeds]
    if a.stage == "plan":
        print(f"{len(jobs)} generations x {len(a.captions)} captions x {len(a.seeds)} seeds = {len(runs)} runs")
        for j in jobs:
            print(f"  {j['gen_id']:62s} {j['role']:8s} {j['edit_type']}")
        for scene in SCENES:
            j = next(x for x in jobs if x["scene"] == scene)
            for c in a.captions:
                print(f"\n[{scene} / {c}]\n  {caption(j, c)}")
        (a.out_dir / "plan.json").write_text(json.dumps(
            [{"stem": stem(j, c, s), "gen_id": j["gen_id"], "caption_kind": c, "seed": s,
              "prompt": caption(j, c)} for j, c, s in runs], indent=1))
        return
    todo = [r for r in runs if a.overwrite or not (a.out_dir / "logs" / f"{stem(*r)}.json").exists()]
    if a.shard:
        k, n = (int(v) for v in a.shard.split("/"))
        todo = todo[k::n]
    print(f"{len(runs)} runs, {len(todo)} to do here")
    for r in todo:
        print("  " + stem(*r))
    if a.dry_run or not todo:
        return
    os.chdir(GOAL_FORCE)
    sys.path.insert(0, str(GOAL_FORCE))
    from diffsynth import save_video
    from extract_activations import NEGATIVE_PROMPT, make_dataset
    from src.goal_force.utils import safe_collate
    pipe = load_base_pipe(a.vram_limit)
    for j, c, s in todo:
        t0 = time.time()
        data = safe_collate([make_dataset(j["csv"])[0]])
        prompt = caption(j, c)
        video = pipe(prompt=prompt, negative_prompt=NEGATIVE_PROMPT,
                     input_image=data["video"][0].convert("RGB"), num_frames=NUM_FRAMES,
                     seed=s, tiled=True, controlnet=False, num_inference_steps=a.num_steps,
                     # encoded by the pipeline's control-video unit, read by nothing (no ControlNet)
                     control_signal_video=data["control_video"].to("cuda:0"))
        st = stem(j, c, s)
        vpath = a.out_dir / "videos" / f"{st}.mp4"
        save_video(video, str(vpath), fps=15, quality=5)
        log = {"stem": st, "gen_id": j["gen_id"], "scene_id": j["scene"], "role": j["role"],
               "edit_type": j["edit_type"], "model": "Wan2.2-I2V-A14B (no ControlNet)",
               "caption_kind": c, "prompt": prompt, "negative_prompt": NEGATIVE_PROMPT, "seed": s,
               "num_steps": a.num_steps, "num_frames": NUM_FRAMES, "video": str(vpath),
               "seconds": round(time.time() - t0)}
        (a.out_dir / "logs" / f"{st}.json").write_text(json.dumps(log, indent=1))
        print(f"[{st}] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
