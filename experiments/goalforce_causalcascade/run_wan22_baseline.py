"""
Wan2.2-I2V-A14B baseline through Goal Force's OWN inference code, with the ControlNet
weights not loaded. Goal Force's script notes that zero-initialized zero-convs make the
ControlNet output exactly zero, which is plain Wan2.2. Everything else (sampler, 50
steps, cfg 5, shift 5, DiT switch at 0.875, 832x480, 81 frames, prompt, negative
prompt, seed) is identical to the Goal Force runs, so the ONLY difference is the
force control.

Run from the goal-force/ directory (goal-force/ itself is not modified):
    python ../experiments/goalforce_causalcascade/run_wan22_baseline.py \
        --seed 5 --example_paths ../experiments/goalforce_causalcascade/inputs/straight_domino_line__factual.csv

Outputs: goal-force/checkpoints/wan22_baseline/step-0-videos/step-0_<name>__...mp4
(the "-with-prompt" overlay still draws the CSV's arrow, but no force was applied).

    --inspect   load the real Goal Force checkpoint, print the zero-conv weight
                magnitudes of controlnet and controlnet2, and exit (no generation).
"""
import argparse, os, sys

GF_ROOT = os.getcwd()
if not os.path.isdir(os.path.join(GF_ROOT, "src", "goal_force")):
    sys.exit("Run this from the goal-force/ directory.")
sys.path.insert(0, GF_ROOT)
sys.path.insert(0, os.path.join(GF_ROOT, "scripts", "inference"))

import scripts.inference.inference_goal_force as gf  # noqa: E402


def zero_conv_absmax(cn):
    return max(float(p.detach().abs().max()) for p in cn.controlnet_zero_convs_after.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--device_id", type=int, default=0)
    ap.add_argument("--world_size", type=int, default=1)
    ap.add_argument("--example_paths", nargs="+", default=[])
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--gf_ckpt", default="checkpoints/goal_force/step-3000.safetensors")
    a = ap.parse_args()

    orig_load = gf.WanVideoPipeline.load_controlnet_weights
    orig_vram = gf.WanVideoPipeline.enable_vram_management

    if a.inspect:
        def report(pipe, *args, **kw):
            print(f"[inspect] controlnet  zero-conv |w|max = {zero_conv_absmax(pipe.controlnet):.6f}")
            print(f"[inspect] controlnet2 zero-conv |w|max = {zero_conv_absmax(pipe.controlnet2):.6f}")
            sys.exit(0)
        gf.WanVideoPipeline.enable_vram_management = report
        ns = argparse.Namespace(device_id=a.device_id, world_size=1, seed=0,
                                control_signal_type="goal_force", model_ckpt_path=a.gf_ckpt,
                                example_paths=["unused.csv"])
        gf.main(ns)
        return

    if not a.example_paths:
        sys.exit("--example_paths is required")

    def skip_weights(self, module, path, torch_dtype):
        print("[baseline] NOT loading ControlNet weights -> zero ControlNet output = plain Wan2.2")

    def vram_with_check(pipe, *args, **kw):
        m1, m2 = zero_conv_absmax(pipe.controlnet), zero_conv_absmax(pipe.controlnet2)
        print(f"[baseline] zero-conv |w|max: controlnet={m1:.6f} controlnet2={m2:.6f}")
        assert m1 == 0.0 and m2 == 0.0, "ControlNet is not zero; baseline would not be plain Wan2.2"
        return orig_vram(pipe, *args, **kw)

    gf.WanVideoPipeline.load_controlnet_weights = skip_weights
    gf.WanVideoPipeline.enable_vram_management = vram_with_check
    ns = argparse.Namespace(device_id=a.device_id, world_size=a.world_size, seed=a.seed,
                            control_signal_type="goal_force",
                            model_ckpt_path="checkpoints/wan22_baseline/step-0.safetensors",
                            example_paths=a.example_paths)
    gf.main(ns)


if __name__ == "__main__":
    main()
