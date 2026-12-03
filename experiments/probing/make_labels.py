"""
Probe targets from the GENERATED videos (what the model itself produced), aligned to the
21 latent frames of the activations.

Per object (box = first-frame box from object_boxes.json, y from top) and latent frame k:
  motion_frac   fraction of the box changed vs frame 0 (same definition as A's
                object_timing.py: grayscale |diff| > 0.08 after removing the global median)
  moved         motion_frac >= 0.10 (has the object been displaced by frame k)
  vx, vy        mean Farneback optical flow inside the box over the frames of latent frame k
                (pixels per output frame at 832x480; vy positive = downward)
  speed         |(vx, vy)|
  dir_cos/sin   unit direction of (vx, -vy) (image y flipped so 90 deg = up); only
                meaningful where speed > SPEED_MIN (`dir_valid`)
Per object (whole video):
  will_move     the object moves at some point in the video (a "will it be hit" / collision
                outcome). Probing it from early latent frames or noisy steps asks whether
                the future outcome is already represented.
  onset_k       first latent frame with moved = 1 (NaN if never)
  contact_k     1 on the latent frame where a NON-trigger object starts moving (collision
                onset), else 0
Per grid cell (6 x 13 cells, matching the pooled activation grid) and latent frame:
  vx, vy, speed of the mean flow in the cell.

Usage:
    python experiments/probing/make_labels.py --video-dir /var/tmp/$USER/goalforce/videos \
        --out-dir /var/tmp/$USER/goalforce/labels
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import GF_EXP, gen_video_path, latent_frame_windows, load_jobs  # noqa: E402

W, H = 416, 240            # analysis resolution (as object_timing.py)
DIFF_THR, MOVE_THR = 0.08, 0.10
SPEED_MIN = 0.5            # px/frame at 832x480 below which direction is undefined
GRID = (6, 13)


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames in {path}")
    return np.stack(frames)


def flow_seq(gray):
    """Farneback flow between consecutive frames; flow[t] = motion from t-1 to t (flow[0] = 0).
    Returned in 832x480 pixel units."""
    fl = [np.zeros((H, W, 2), np.float32)]
    for a, b in zip(gray[:-1], gray[1:]):
        fl.append(cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0))
    return np.stack(fl) * (832 / W)


def box_px(box):
    x0, x1, y0, y1 = box
    X0, X1 = max(0, int(x0 * W)), min(W, int(np.ceil(x1 * W)))
    Y0, Y1 = max(0, int(y0 * H)), min(H, int(np.ceil(y1 * H)))
    return (X0, X1, Y0, Y1) if X1 > X0 and Y1 > Y0 else None


def labels_for(job, video):
    gray = read_video(video)
    g = gray.astype(np.float32) / 255.0
    d = np.abs(g - g[0])
    changed = np.clip(d - np.median(d, axis=(1, 2), keepdims=True), 0, None) > DIFF_THR
    flow = flow_seq(gray)
    wins = latent_frame_windows(len(gray))
    trigger = job["trigger"]

    rows = []
    for obj, box in job["boxes"].items():
        b = box_px(box)
        if b is None:
            continue
        X0, X1, Y0, Y1 = b
        mf = changed[:, Y0:Y1, X0:X1].mean((1, 2))
        fv = flow[:, Y0:Y1, X0:X1].mean((1, 2))                     # (T, 2)
        per_k = []
        for k, w in enumerate(wins):
            vx, vy = fv[w].mean(0)
            per_k.append({"k": k, "motion_frac": float(mf[w].max()), "vx": float(vx), "vy": float(vy)})
        moved = np.array([p["motion_frac"] >= MOVE_THR for p in per_k])
        onset = int(np.argmax(moved)) if moved.any() else -1
        for p in per_k:
            sp = float(np.hypot(p["vx"], p["vy"]))
            ang = np.arctan2(-p["vy"], p["vx"])
            rows.append({
                "gen_id": job["gen_id"], "scene_id": job["scene_id"], "role": job["role"],
                "edit_type": job["edit_type"], "object": obj,
                "participant": job["participant"].get(obj, "bystander"),
                "is_trigger": obj == trigger, **p,
                "box_cx": (box[0] + box[1]) / 2, "box_cy": (box[2] + box[3]) / 2,
                "box_w": box[1] - box[0], "box_h": box[3] - box[2],
                "dist_force": float(np.hypot((box[0] + box[1]) / 2 - job["cond"]["force_x"],
                                             (box[2] + box[3]) / 2 - job["cond"]["force_y_top"])), "moved": int(moved[p["k"]]), "speed": sp,
                "dir_cos": float(np.cos(ang)), "dir_sin": float(np.sin(ang)),
                "dir_valid": int(sp > SPEED_MIN), "will_move": int(moved.any()),
                "onset_k": onset if onset >= 0 else np.nan,
                "contact_k": int(onset == p["k"] and obj != trigger and onset > 0),
            })
    gh, gw = GRID
    cell = np.zeros((len(wins), gh, gw, 2), np.float32)
    for k, w in enumerate(wins):
        m = flow[w].mean(0)                                          # (H, W, 2)
        ys = np.linspace(0, H, gh + 1).astype(int)
        xs = np.linspace(0, W, gw + 1).astype(int)
        for r in range(gh):
            for c in range(gw):
                cell[k, r, c] = m[ys[r]:ys[r + 1], xs[c]:xs[c + 1]].reshape(-1, 2).mean(0)
    return rows, cell, len(gray)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--inputs-dir", type=Path, default=GF_EXP / "inputs")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows, grids, missing = [], {}, []
    for j in load_jobs(args.inputs_dir):
        v = gen_video_path(args.video_dir, j["gen_id"])
        if v is None:
            missing.append(j["gen_id"])
            continue
        r, cell, n = labels_for(j, v)
        if n != 81:
            print(f"warning: {v.name} has {n} frames (expected 81)")
        rows += r
        grids[j["gen_id"]] = cell
        print(f"{j['gen_id']}: {len(r)} object-frame rows")
    pd.DataFrame(rows).to_csv(args.out_dir / "object_frames.csv", index=False)
    np.savez_compressed(args.out_dir / "grid_flow.npz", **grids)
    (args.out_dir / "missing.json").write_text(json.dumps(missing, indent=1))
    print(f"done; {len(missing)} generations without a video")


if __name__ == "__main__":
    main()
