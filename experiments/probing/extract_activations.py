"""
Run Goal Force on the CausalCascade inputs and record pooled DiT activations for probing.

goal-force/ is not modified. The pipeline is loaded exactly as in
goal-force/scripts/inference/inference_goal_force.py, with the same sampler settings,
negative prompt and seed, so the saved video matches a plain inference run. PyTorch hooks
record the residual stream while it denoises.

Where activations are read (site naming)
  hi.L{n} / lo.L{n}   residual stream ENTERING DiT block n of the high-noise (dit) or
                      low-noise (dit2) expert, i.e. a forward PRE-hook on dit.blocks[n].
                      This is after the ControlNet residual of block n-1 has been added,
                      so it is the state that block n actually reads. L40 = input of the
                      output head (after the last block).
                      hi.L0 / lo.L0 = patchified [noisy latent ; image-condition latent]:
                      the INPUT-ONLY baseline (no transformer computation yet).
  hi.ctrl / lo.ctrl   ControlNet patch embedding of the force/mass control-signal video:
                      a second input-only baseline (what the force prompt looks like
                      before any processing).
  Only the conditional (positive-prompt) pass of classifier-free guidance is recorded.

Pooling (done inside the hook; full token maps are ~170 MB per site per step)
  obj    (n_obj, F, D)   mean over the tokens inside each object's first-frame box
                         (object_boxes.json, y from the top), for every latent frame
  grid   (F, 6, 13, D)   5x4-token average pooling of the 30x52 token grid
  global (F, D)          mean over all tokens of each latent frame
  F = 21 latent frames: latent frame 0 = pixel frame 0, latent frame k = pixel frames 4k-3..4k.

Usage (from anywhere; needs the goalforce conda env and the weights under goal-force/models
and goal-force/checkpoints, see README):
    python experiments/probing/extract_activations.py --out-dir /var/tmp/$USER/goalforce/acts \
        --video-dir /var/tmp/$USER/goalforce/videos [--only straight_domino_line__factual]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import GF_EXP, GOAL_FORCE, HEIGHT, NUM_FRAMES, TOK_H, TOK_W, WIDTH, box_to_tokens, load_jobs  # noqa: E402

NEGATIVE_PROMPT = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
                   "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
                   "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")
CONTROLNET_NUM_LAYERS = 10
DEFAULT_LAYERS = "0,4,8,10,12,16,20,24,28,32,36,40"
# With 50 steps and sigma_shift 5, steps 0-20 use the high-noise expert (+ trained ControlNet)
# and steps 21-49 the low-noise expert. The extractor logs the real split.
DEFAULT_STEPS = "0,2,5,10,15,20,25,35,49"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-dir", type=Path, default=GF_EXP / "inputs")
    ap.add_argument("--only", nargs="*", default=None, help="gen_ids (CSV stems) to run")
    ap.add_argument("--out-dir", type=Path, required=True, help="where <gen_id>.pt activations go")
    ap.add_argument("--video-dir", type=Path, required=True)
    ap.add_argument("--ckpt", default="checkpoints/goal_force/step-3000.safetensors",
                    help="relative to goal-force/")
    ap.add_argument("--seed", type=int, default=5, help="5 = run_inference.sh default")
    ap.add_argument("--num-steps", type=int, default=50)
    ap.add_argument("--layers", default=DEFAULT_LAYERS)
    ap.add_argument("--steps", default=DEFAULT_STEPS)
    ap.add_argument("--grid", default="6x13", help="pooled grid (rows x cols) or 'none'")
    ap.add_argument("--vram-limit", type=float, default=16.0,
                    help="GB of weights kept on the GPU (rest streamed from CPU); 32 GB cards OOM at the default")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


class Recorder:
    """Holds hook state. The pipeline calls model_fn twice per step (cond, then uncond);
    we count calls per timestep and only record the first one."""

    def __init__(self, layers, steps, grid, boxes):
        import torch
        self.torch = torch
        self.layers, self.steps, self.grid = layers, set(steps), grid
        self.boxes = boxes                          # list of (name, (r0, r1, c0, c1))
        self.reset()

    def reset(self):
        self.step, self.call, self.last_t = -1, 0, None
        self.feats, self.step_info = {}, {}

    # wrap pipe.model_fn to know the step index and cond/uncond
    def wrap_model_fn(self, fn):
        def wrapped(*a, **kw):
            t = float(kw["timestep"].flatten()[0])
            if t != self.last_t:
                self.step, self.call, self.last_t = self.step + 1, 0, t
                expert = "lo" if kw["dit"] is getattr(self, "dit2", None) else "hi"
                self.step_info[self.step] = {"timestep": t, "expert": expert}
            else:
                self.call += 1
            return fn(*a, **kw)
        wrapped.__wrapped__ = fn
        return wrapped

    @property
    def active(self):
        return self.call == 0 and self.step in self.steps

    def pool(self, x):
        """x (1, N, D) -> dict of pooled fp16 CPU tensors."""
        torch = self.torch
        x = x[0].float()
        N, D = x.shape
        assert N % (TOK_H * TOK_W) == 0, f"unexpected token count {N}"
        F = N // (TOK_H * TOK_W)
        x = x.view(F, TOK_H, TOK_W, D)
        out = {"global": x.mean((1, 2))}
        if self.boxes:
            out["obj"] = torch.stack([x[:, r0:r1, c0:c1].mean((1, 2)) for _, (r0, r1, c0, c1) in self.boxes])
        if self.grid:
            gh, gw = self.grid
            out["grid"] = x.view(F, gh, TOK_H // gh, gw, TOK_W // gw, D).mean((2, 4))
        return {k: v.half().cpu() for k, v in out.items()}

    def hook(self, name):
        def fn(module, args, *rest):
            if self.active:
                x = rest[0] if rest else args[0]      # forward hook: output; pre-hook: input
                self.feats[f"{name}@s{self.step}"] = self.pool(x)
        return fn


def register(pipe, rec):
    hs = []
    for tag, dit, cn in (("hi", pipe.dit, getattr(pipe, "controlnet", None)),
                         ("lo", pipe.dit2, getattr(pipe, "controlnet2", None))):
        if dit is None:
            continue
        nb = len(dit.blocks)
        for L in rec.layers:
            if L < nb:
                hs.append(dit.blocks[L].register_forward_pre_hook(rec.hook(f"{tag}.L{L}")))
            elif L == nb:
                hs.append(dit.head.register_forward_pre_hook(rec.hook(f"{tag}.L{L}")))
        if cn is not None:
            hs.append(cn.controlnet_patch_embedding.register_forward_hook(rec.hook(f"{tag}.ctrl")))
    rec.dit2 = pipe.dit2
    pipe.model_fn = rec.wrap_model_fn(pipe.model_fn)
    return hs


def load_pipe(ckpt, vram_limit):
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
        controlnet=True, controlnet_num_layers=CONTROLNET_NUM_LAYERS,
    )
    pipe.load_controlnet_weights(pipe.controlnet, ckpt, torch_dtype=torch.bfloat16)
    # The official script loads weights into `controlnet` only; `controlnet2` (low-noise
    # expert) keeps its zero-initialised zero-convs, so it adds nothing. Log it.
    zc = {tag: float(sum(p.abs().sum() for p in getattr(pipe, tag).controlnet_zero_convs_after.parameters()))
          for tag in ("controlnet", "controlnet2") if getattr(pipe, tag, None) is not None}
    pipe.enable_vram_management(vram_limit=vram_limit)
    return pipe, zc


def make_dataset(csv):
    from src.goal_force.unified_dataset import ControlSignalDataset_Balls
    ds = ControlSignalDataset_Balls(base_path=os.path.dirname(csv), metadata_path=csv,
                                    is_validation_dataset=True, num_frames=NUM_FRAMES,
                                    height=HEIGHT, width=WIDTH)
    ds.min_mass, ds.max_mass, ds.min_force, ds.max_force = 1.0, 4.0, 30.0, 400.0
    ds.min_indirect_force, ds.max_indirect_force = ds.min_force, ds.max_force
    return ds


def main():
    args = parse_args()
    layers = [int(v) for v in args.layers.split(",")]
    steps = [int(v) for v in args.steps.split(",")]
    grid = None if args.grid == "none" else tuple(int(v) for v in args.grid.split("x"))
    jobs = load_jobs(args.inputs_dir)
    if args.only:
        jobs = [j for j in jobs if j["gen_id"] in set(args.only)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.video_dir.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if args.overwrite or not (args.out_dir / f"{j['gen_id']}.pt").exists()]
    print(f"{len(todo)} of {len(jobs)} generations to run")
    if not todo:
        return

    os.chdir(GOAL_FORCE)                       # relative model paths, as in the official script
    sys.path.insert(0, str(GOAL_FORCE))
    import torch
    from diffsynth import save_video
    from src.goal_force.utils import safe_collate

    pipe, zero_conv_l1 = load_pipe(args.ckpt, args.vram_limit)
    print("zero-conv |w|_1:", zero_conv_l1)

    for j in todo:
        t0 = time.time()
        objs = [(n, box_to_tokens(b)) for n, b in j["boxes"].items()]
        objs = [(n, s) for n, s in objs if s is not None]
        rec = Recorder(layers, steps, grid, objs)
        handles = register(pipe, rec)
        ds = make_dataset(j["csv"])
        data = safe_collate([ds[0]])
        video = pipe(prompt=data["prompt"], negative_prompt=NEGATIVE_PROMPT,
                     input_image=data["video"][0].convert("RGB"), num_frames=NUM_FRAMES,
                     seed=args.seed, tiled=True, controlnet=True,
                     num_inference_steps=args.num_steps,
                     control_signal_video=data["control_video"].to("cuda:0"))
        for h in handles:
            h.remove()
        pipe.model_fn = pipe.model_fn.__wrapped__       # undo the per-job wrapper
        vpath = args.video_dir / f"{j['gen_id']}__seed{args.seed}.mp4"
        save_video(video, str(vpath), fps=15, quality=5)
        meta = {k: j[k] for k in ("gen_id", "scene_id", "role", "pairs", "edit_type", "cond", "participant")}
        meta.update(seed=args.seed, num_steps=args.num_steps, layers=layers, steps=steps, grid=grid,
                    objects=[n for n, _ in objs], token_boxes={n: s for n, s in objs},
                    step_info=rec.step_info, zero_conv_l1=zero_conv_l1, video=str(vpath),
                    site_convention="pre-hook on dit.blocks[L] (post-ControlNet of L-1); L=len(blocks) -> head input")
        tmp = args.out_dir / f".{j['gen_id']}.pt.partial"           # atomic: resume skips only complete files
        torch.save({"meta": meta, "feats": rec.feats}, tmp)
        os.replace(tmp, args.out_dir / f"{j['gen_id']}.pt")
        print(f"[{j['gen_id']}] {len(rec.feats)} site-steps, {time.time() - t0:.0f}s, "
              f"experts: {sorted({v['expert'] for v in rec.step_info.values()})}")
        json.dump(meta, open(args.out_dir / f"{j['gen_id']}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
