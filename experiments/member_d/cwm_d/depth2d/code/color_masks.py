"""Colour segmentation of A (teal) and B (purple) in depth2d frames, for reading Goal Force videos (no masks there).

The room has no teal or purple surfaces (HSV check on the renders: 5 of 3.1 M background pixels fall in either hue
band with saturation > 0.25; none with the thresholds below, away from the objects' 2 px edge band), so A and B
can be found in every generated frame by hue alone. Validated here against
the rendered visible masks (IoU per layout).

  .venv/bin/python -I depth2d/code/color_masks.py --renders depth2d/results/1203/renders      # validation table
  from color_masks import ab_masks                                                            # in the GF readout
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np

A_HUE, B_HUE = (70.0, 200.0), (270.0, 360.0)         # degrees
A_MIN_SAT, B_MIN_SAT, MIN_VAL = 0.08, 0.12, 0.12   # the lit side of A is a pale teal (saturation 0.1-0.2)


def ab_masks(rgb):
    """rgb: HxWx3 uint8 -> (A mask, B mask), bool."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
    h, s, v = hsv[..., 0] * 360 / 256, hsv[..., 1] / 255, hsv[..., 2] / 255
    a = (s >= A_MIN_SAT) & (v >= MIN_VAL) & (h >= A_HUE[0]) & (h <= A_HUE[1])
    b = (s >= B_MIN_SAT) & (v >= MIN_VAL) & (h >= B_HUE[0]) & (h <= B_HUE[1])
    k = np.ones((3, 3), np.uint8)                         # remove isolated pixels
    a = cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)
    b = cv2.morphologyEx(b.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)
    return a, b


def iou(x, y):
    u = (x | y).sum()
    return float((x & y).sum() / u) if u else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    for p in sorted((a.renders / "meta").glob("*.json")):
        lid = p.stem
        rgb = cv2.cvtColor(cv2.imread(str(a.renders / "rgb" / f"{lid}.png")), cv2.COLOR_BGR2RGB)
        m = np.load(a.renders / "masks" / f"{lid}.npz")
        ca, cb = ab_masks(rgb)
        rows.append(dict(id=lid, iou_A=iou(ca, m["A_visible"]), iou_B=iou(cb, m["B_visible"]),
                         B_px=int(m["B_visible"].sum()), B_color_px=int(cb.sum())))
    ia, ib = np.array([r["iou_A"] for r in rows]), np.array([r["iou_B"] for r in rows])
    worst = sorted(rows, key=lambda r: min(r["iou_A"], r["iou_B"]))[:5]
    txt = (f"# Colour segmentation vs rendered visible masks ({len(rows)} layouts)\n\n"
           f"- A (teal) IoU: min {ia.min():.3f}, median {np.median(ia):.3f}\n"
           f"- B (purple) IoU: min {ib.min():.3f}, median {np.median(ib):.3f}\n"
           f"- Thresholds: A hue {A_HUE}°, saturation ≥ {A_MIN_SAT}; B hue {B_HUE}°, saturation ≥ {B_MIN_SAT}; value ≥ {MIN_VAL}; 3×3 opening.\n"
           f"- Worst 5: " + "; ".join(f"{r['id']} (A {r['iou_A']:.3f}, B {r['iou_B']:.3f})" for r in worst) + "\n")
    (a.renders / "COLOR_MASKS.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
