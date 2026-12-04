"""
Keyframe comparison figure: CausalCascade reference (top row) vs a generated video
(bottom row), at the same frame indices. Frame k of a Goal Force output corresponds to
frame k of the 24 fps reference (Goal Force is trained on consecutive 24 fps frames;
the 15 fps in the saved mp4 is playback speed only).

Usage:
    python make_compare_figure.py --gt <reference.mp4> --gen <generated.mp4> \
        --out figures/P1/fact.jpg --title "straight_domino_line | factual | P1"
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

FRAMES = [0, 10, 20, 30, 40, 50, 60, 70, 80]
CELL_W = 284


def read(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    if not out:
        raise RuntimeError(f"no frames in {path}")
    return out


def row(frames, label):
    cells = []
    for k in FRAMES:
        f = frames[min(k, len(frames) - 1)]
        f = cv2.resize(f, (CELL_W, int(CELL_W * 480 / 832)), interpolation=cv2.INTER_AREA)
        cv2.putText(f, f"t={k}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 3)
        cv2.putText(f, f"t={k}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 200), 1)
        cells.append(cv2.copyMakeBorder(f, 0, 0, 0, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    strip = np.hstack(cells)
    lab = np.full((strip.shape[0], 110, 3), 255, np.uint8)
    for i, line in enumerate(label.split("\n")):
        cv2.putText(lab, line, (6, 70 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    return np.hstack([lab, strip])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--gen", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    body = np.vstack([row(read(a.gt), "GT\n(sim)"),
                      np.full((4, 1, 3), 255, np.uint8).repeat(110 + len(FRAMES) * (CELL_W + 3), 1),
                      row(read(a.gen), "Goal\nForce")])
    head = np.full((34, body.shape[1], 3), 255, np.uint8)
    cv2.putText(head, a.title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), np.vstack([head, body]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
