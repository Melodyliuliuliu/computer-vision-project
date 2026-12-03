"""Shared helpers: the list of generations (one per input CSV) built from A's manifest."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GF_EXP = REPO / "experiments" / "goalforce_causalcascade"
GOAL_FORCE = REPO / "goal-force"

# Goal Force video / latent geometry (81 frames, 832x480, VAE 4x temporal / 8x spatial,
# DiT patch (1, 2, 2)). The extractor re-derives the token grid at run time and asserts.
NUM_FRAMES, WIDTH, HEIGHT = 81, 832, 480
LAT_F, TOK_H, TOK_W = 21, 30, 52


def latent_frame_windows(num_frames=NUM_FRAMES):
    """Pixel frames covered by each latent frame (Wan VAE: frame 0 alone, then groups of 4)."""
    wins = [[0]]
    for k in range(1, (num_frames - 1) // 4 + 1):
        wins.append(list(range(4 * k - 3, 4 * k + 1)))
    return wins


def load_jobs(inputs_dir: Path = GF_EXP / "inputs"):
    """One job per unique generation CSV, with scene, role, pairs, boxes, conditioning."""
    man = pd.read_csv(inputs_dir / "manifest.csv")
    boxes = json.loads((GF_EXP / "inputs" / "object_boxes.json").read_text())
    jobs = {}
    for _, m in man.iterrows():
        for role, csv in (("factual", m.factual_csv), ("cf", m.counterfactual_csv)):
            gid = Path(csv).stem
            j = jobs.setdefault(gid, {
                "gen_id": gid, "csv": str(inputs_dir / csv), "scene_id": m.scene_id,
                "role": role, "pairs": [], "edit_type": m.edit_type if role == "cf" else "none",
            })
            j["pairs"].append(m.pair_id)
            if role == "cf":
                j["boxes"] = boxes["pairs"][m.pair_id]
            else:
                j["boxes"] = boxes["scenes"][m.scene_id]["factual"]
            j["participant"] = boxes["scenes"][m.scene_id]["participant"]
            j["trigger"] = m.trigger            # object that receives the direct force
    for j in jobs.values():
        row = pd.read_csv(j["csv"]).iloc[0]
        j["cond"] = {
            "force_angle": float(row.projectile_force_angle),
            "force_magnitude": float(row.projectile_force_magnitude),
            "force_x": float(row.projectile_coordx) / WIDTH,
            "force_y_top": 1.0 - float(row.projectile_coordy) / HEIGHT,   # CSV y is from the bottom
            "projectile_mass": float(row.projectile_mass),
            "target_mass": float(row.target_mass),
        }
    return list(jobs.values())


def box_to_tokens(box, h=TOK_H, w=TOK_W):
    """Normalised (x0, x1, y0, y1), y from the top (as in object_boxes.json / object_timing.py)
    -> token-grid slice (r0, r1, c0, c1). Always at least one token."""
    x0, x1, y0, y1 = [float(v) for v in box]
    c0, c1 = int(np.floor(np.clip(x0, 0, 1) * w)), int(np.ceil(np.clip(x1, 0, 1) * w))
    r0, r1 = int(np.floor(np.clip(y0, 0, 1) * h)), int(np.ceil(np.clip(y1, 0, 1) * h))
    if c1 <= c0 or r1 <= r0:
        return None
    return r0, r1, c0, c1


def gen_video_path(gen_dir: Path, gen_id: str):
    """Videos written by extract_activations.py are named <gen_id>__seed<k>.mp4; B's runs
    use the inference script's long names, which start with step-3000_<gen_id>__."""
    gen_dir = Path(gen_dir)
    hits = sorted(gen_dir.glob(f"{gen_id}__seed*.mp4"))
    if not hits:
        hits = [p for p in sorted(gen_dir.glob(f"step-*_{gen_id}__*.mp4"))
                if not p.stem.endswith(("-with-prompt", "-control-signal"))]
    return hits[0] if hits else None
