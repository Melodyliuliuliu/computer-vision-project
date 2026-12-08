"""
Build Goal Force inputs from Goal Force's own domino TRAINING data (dominos_3k), to test
whether the model propagates a chain to its end on scenes it was trained on.

Goal Force's training set (huggingface: brown-palm/goal-force-training-datasets) has
3000 Blender domino videos (105 frames, 24 fps, 832x480) with a CSV row each: the push
(projectile_*: force angle / magnitude / pixel position on one domino), the goal force
(target_*: on a downstream domino, same angle and magnitude) and the pixel position of
every domino (domino_0..9, unused slots -1). y coordinates are measured from the bottom
of the image (Goal Force's convention, see unified_dataset.py).

For each selected row this writes
  images/<name>.png     frame 0 of the training video (the conditioning image)
  <name>.csv            a one-row Goal Force CSV in DIRECT-FORCE mode: the training
                        push (angle, magnitude, position), goal force off (-1), masses
                        -1, the training caption
  manifest.csv          per row: source video, domino positions, pushed domino, travel
                        direction, the dominoes that fall in the training video
                        (pushed one to the end of the line in the travel direction)
  debug/<name>.png      frame 0 with each domino's measurement window and the push
Rows are drawn stratified by chain length n_fall = number of dominoes that fall
(pushed one included), --per-length rows for each length in --lengths.

Usage (AutoDL, after downloading the data, see README.md):
    python experiments/train_dominos/prepare.py --csv datasets/train/dominos_3k.csv \
        --videos datasets/train/dominos_3k --lengths 4-10 --per-length 2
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
W, H = 832, 480


def parse_range(s):
    out = set()
    for part in str(s).split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part.strip():
            out.add(int(part))
    return sorted(out)


def chain_info(r):
    """Dominoes in order, pushed index, target index, travel direction, falling indices."""
    pts = [(float(r[f"domino_{i}_coordx"]), float(r[f"domino_{i}_coordy"])) for i in range(10)
           if r[f"domino_{i}_coordx"] != -1]
    near = lambda x, y: int(np.argmin([abs(px - x) + abs(py - y) for px, py in pts]))  # noqa: E731
    p, t = near(r.projectile_coordx, r.projectile_coordy), near(r.target_coordx, r.target_coordy)
    d = 1 if t > p else -1
    falling = list(range(p, len(pts))) if d > 0 else list(range(p, -1, -1))
    return pts, p, t, d, falling


def windows(pts, half_w=0.4, half_h=1.2):
    """Pixel window (x0, x1, y0, y1; y from the top) around each domino centre, sized by
    the median spacing of the line (domino sizes are not in the CSV)."""
    xy = np.array([(x, H - y) for x, y in pts])
    sp = float(np.median(np.linalg.norm(np.diff(xy, axis=0), axis=1))) if len(xy) > 1 else 40.0
    out = []
    for x, y in xy:
        out.append((int(max(0, x - half_w * sp)), int(min(W, x + half_w * sp)),
                    int(max(0, y - half_h * sp)), int(min(H, y + half_h * sp))))
    return out, sp


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv", type=Path, required=True, help="dominos_3k.csv")
    ap.add_argument("--videos", type=Path, required=True, help="folder with the dominos_3k mp4 files")
    ap.add_argument("--out", type=Path, default=HERE / "inputs")
    ap.add_argument("--lengths", default="4-10", help="chain lengths (falling dominoes, pushed one included)")
    ap.add_argument("--per-length", type=int, default=2)
    ap.add_argument("--select-seed", type=int, default=0)
    ap.add_argument("--half-w", type=float, default=0.4, help="window half-width, in domino spacings")
    ap.add_argument("--half-h", type=float, default=1.2, help="window half-height, in domino spacings")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    info = [chain_info(r) for _, r in df.iterrows()]
    df["n_fall"] = [len(f) for *_, f in info]
    print("chain lengths in the training data (falling dominoes, pushed one included):")
    print(df.n_fall.value_counts().sort_index().to_dict())

    rng = np.random.default_rng(a.select_seed)
    picked = []
    for L in parse_range(a.lengths):
        idx = df.index[df.n_fall == L].tolist()
        if not idx:
            print(f"  no rows with n_fall = {L}")
            continue
        idx = [i for i in idx if (a.videos / df.video[i]).exists()] or idx
        picked += list(rng.choice(idx, size=min(a.per_length, len(idx)), replace=False))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "images").mkdir(exist_ok=True)
    (a.out / "debug").mkdir(exist_ok=True)

    rows, missing = [], []
    for k, i in enumerate(picked):
        r = df.loc[i]
        pts, p, t, d, falling = info[i]
        name = f"td_{k:03d}_n{len(falling)}"
        src = a.videos / r.video
        if not src.exists():
            missing.append(str(src))
            continue
        cap = cv2.VideoCapture(str(src))
        ok, f0 = cap.read()
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if not ok:
            missing.append(str(src))
            continue
        if f0.shape[:2] != (H, W):
            f0 = cv2.resize(f0, (W, H), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(a.out / "images" / f"{name}.png"), f0)
        pd.DataFrame([{
            "image": f"{name}.png",
            "projectile_force_angle": r.projectile_force_angle, "projectile_force_magnitude": r.projectile_force_magnitude,
            "projectile_coordx": int(r.projectile_coordx), "projectile_coordy": int(r.projectile_coordy), "projectile_mass": -1,
            "target_indirect_force_angle": -1.0, "target_indirect_force_magnitude": -1.0,
            "target_coordx": 0, "target_coordy": 0, "target_mass": -1,
            "width": W, "height": H, "caption": r.caption}]).to_csv(a.out / f"{name}.csv", index=False)
        win, sp = windows(pts, a.half_w, a.half_h)
        dbg = f0.copy()
        for j, (x0, x1, y0, y1) in enumerate(win):
            col = (0, 200, 0) if j in falling else (160, 160, 160)
            cv2.rectangle(dbg, (x0, y0), (x1, y1), col, 1)
            cv2.putText(dbg, str(j), (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
        px, py = int(r.projectile_coordx), H - int(r.projectile_coordy)
        ang = np.radians(r.projectile_force_angle)
        cv2.arrowedLine(dbg, (px, py), (int(px + 60 * np.cos(ang)), int(py - 60 * np.sin(ang))), (0, 0, 255), 2)
        cv2.imwrite(str(a.out / "debug" / f"{name}.png"), dbg)
        rows.append({"name": name, "csv": f"{name}.csv", "source_video": str(src), "source_row": int(i),
                     "n_dominoes": len(pts), "pushed": p, "target": t, "direction": d,
                     "falling": json.dumps(falling), "n_fall": len(falling),
                     "coords_xy_from_bottom": json.dumps([[round(x), round(y)] for x, y in pts]),
                     "windows_xyxy_from_top": json.dumps(win), "spacing_px": round(sp, 1),
                     "force": round(float(r.projectile_force_magnitude), 1),
                     "angle": round(float(r.projectile_force_angle), 1), "gt_frames": n_frames})
    pd.DataFrame(rows).to_csv(a.out / "manifest.csv", index=False)
    print(f"wrote {len(rows)} inputs to {a.out}")
    if missing:
        print(f"{len(missing)} source videos not found, e.g. {missing[0]}")
    print(f"check the measurement windows in {a.out / 'debug'} before generating")


if __name__ == "__main__":
    main()
