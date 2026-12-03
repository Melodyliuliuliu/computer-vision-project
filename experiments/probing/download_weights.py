"""
Download only the weight files that Goal Force inference loads (~133 GB) into ROOT and
symlink goal-force/models and goal-force/checkpoints to it.

    python experiments/probing/download_weights.py --root /var/tmp/$USER/goalforce
"""
import argparse
import os
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

GOAL_FORCE = Path(__file__).resolve().parents[2] / "goal-force"

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
args = ap.parse_args()
models = args.root / "models"
ckpts = args.root / "checkpoints"

# Goal Force ControlNet checkpoint
hf_hub_download("brown-palm/goal-force", "step-3000.safetensors", local_dir=ckpts / "goal_force")
# Wan2.2 I2V A14B experts (high + low noise)
snapshot_download("Wan-AI/Wan2.2-I2V-A14B", local_dir=models / "Wan-AI" / "Wan2.2-I2V-A14B",
                  allow_patterns=["high_noise_model/*", "low_noise_model/*", "configuration.json"],
                  max_workers=8)
# T5 encoder, tokenizer and VAE from Wan2.1-T2V-1.3B (the paths the inference script uses)
snapshot_download("Wan-AI/Wan2.1-T2V-1.3B", local_dir=models / "Wan-AI" / "Wan2.1-T2V-1.3B",
                  allow_patterns=["google/*", "models_t5_umt5-xxl-enc-bf16.pth", "Wan2.1_VAE.pth"],
                  max_workers=8)

for name, target in (("models", models), ("checkpoints", ckpts)):
    link = GOAL_FORCE / name
    if link.is_symlink() or not link.exists():
        if link.is_symlink():
            link.unlink()
        os.symlink(target, link)
        print(f"{link} -> {target}")
    else:
        print(f"{link} exists and is not a symlink; leaving it alone")
