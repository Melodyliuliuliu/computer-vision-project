"""
CPU test of prepare.py + measure.py on synthetic domino videos (no model, no download).

Writes a small CSV in the dominos_3k format (straight lines of 5-8 dominoes, push on
an inner domino, chain running to the end of the line), draws "training" videos (the
chain falls to the end, 105 frames) and "generated" videos (81 frames) that either reach
the end or stop after 3 dominoes, with the last fallen domino resting on the next one
and that one leaning 15 degrees but standing. Checks that measure.py recovers the GT
chain length and the generated chain length exactly.

Run:  python experiments/train_dominos/selftest.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
W, H = 832, 480
COLS = [(40, 60, 220), (40, 170, 230), (60, 200, 60), (200, 160, 40), (200, 60, 160),
        (60, 60, 200), (120, 200, 200), (200, 200, 60), (90, 40, 140), (30, 140, 90)]


def rows():
    out = []
    specs = [(5, 1, 1), (6, 2, 1), (7, 1, -1), (8, 2, 1)]       # (n dominoes, pushed index, direction)
    for k, (n, p, d) in enumerate(specs):
        x0, sp, y = 200, 52, 230
        xs = [x0 + i * sp for i in range(n)]
        pushed = p if d > 0 else n - 1 - p
        target = n - 1 if d > 0 else 0
        r = {"video": f"synthetic_{k}.mp4", "caption": "A domino collides with another domino, causing a chain reaction.",
             "frame": 105, "fps": 24.0, "seconds": 4.375, "width": W, "height": H,
             "projectile_force_angle": 0.0 if d > 0 else 180.0, "projectile_force_magnitude": 120.0,
             "projectile_coordx": xs[pushed], "projectile_coordy": y, "projectile_mass": -1,
             "target_indirect_force_angle": 0.0 if d > 0 else 180.0, "target_indirect_force_magnitude": 120.0,
             "target_coordx": xs[target], "target_coordy": y, "target_mass": -1}
        for i in range(10):
            r[f"domino_{i}_coordx"] = xs[i] if i < n else -1
            r[f"domino_{i}_coordy"] = y if i < n else -1
            r[f"domino_{i}_mass"] = -1
        out.append(r)
    return pd.DataFrame(out)


def draw(r, path, T, fps, stop=None):
    """Dominoes pivot on their bottom corner in the travel direction; `stop`: number of
    dominoes (from the pushed one) that fall; the next one leans 15 degrees."""
    n = sum(1 for i in range(10) if r[f"domino_{i}_coordx"] != -1)
    xs = [r[f"domino_{i}_coordx"] for i in range(n)]
    y = H - r["domino_0_coordy"]
    d = 1 if r["target_coordx"] > r["projectile_coordx"] else -1
    p = xs.index(r["projectile_coordx"])
    order = {j: (j - p) * d for j in range(n) if (j - p) * d >= 0}
    w, h = 14, 90
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for t in range(T):
        img = np.full((H, W, 3), (95, 100, 105), np.uint8)
        for j in sorted(range(n), key=lambda j: -order.get(j, -1)):     # downstream first, upstream on top
            o = order.get(j)
            lim = 0 if o is None else 80
            if stop is not None and o is not None:
                lim = 80 if o < stop - 1 else (40 if o == stop - 1 else (15 if o == stop else 0))
            ang = 0 if o is None or t < 3 + 6 * o else min(lim, 9 * (t - 3 - 6 * o))
            a = np.radians(ang)
            px, py = xs[j] + d * w / 2, y + h / 2
            pts = [(px + dx * np.cos(a) - dy * np.sin(a) * d, py + dx * np.sin(a) * d + dy * np.cos(a))
                   for dx, dy in ((-d * w, 0), (0, 0), (0, -h), (-d * w, -h))]
            cv2.fillPoly(img, [np.int32(pts)], COLS[j])
        vw.write(img)
    vw.release()


def main():
    tmp = Path(tempfile.mkdtemp())
    (tmp / "videos").mkdir()
    df = rows()
    df.to_csv(tmp / "dominos.csv", index=False)
    for _, r in df.iterrows():
        draw(r, tmp / "videos" / r.video, 105, 24)
    subprocess.run([sys.executable, str(HERE / "prepare.py"), "--csv", str(tmp / "dominos.csv"), "--videos",
                    str(tmp / "videos"), "--out", str(tmp / "inputs"), "--lengths", "2-10", "--per-length", "1",
                    "--half-w", "0.35", "--half-h", "1.0"], check=True, capture_output=True)
    man = pd.read_csv(tmp / "inputs" / "manifest.csv")
    (tmp / "gen").mkdir()
    expect = {}
    for k, m in enumerate(man.itertuples()):
        r = df.iloc[m.source_row]
        stop = None if k % 2 == 0 else 3
        draw(r, tmp / "gen" / f"{m.name}__seed0.mp4", 81, 15, stop=stop)
        expect[m.name] = (m.n_fall, m.n_fall if stop is None else 3)
    out = subprocess.run([sys.executable, str(HERE / "measure.py"), "--inputs", str(tmp / "inputs"), "--gen", str(tmp / "gen")],
                         capture_output=True, text=True)
    print(out.stdout[-1500:], out.stderr[-1500:])
    s = pd.read_csv(tmp / "gen" / "chain_summary.csv")
    ok = True
    for r in s.itertuples():
        n_fall, gen_exp = expect[r.name]
        good = r.gt_chain == n_fall and r.gen_chain == gen_exp
        ok &= good
        print(f"[{'ok' if good else 'FAIL'}] {r.name}: gt_chain {r.gt_chain} (expect {n_fall}), "
              f"gen_chain {r.gen_chain} (expect {gen_exp})")
    print("ALL OK" if ok else "SOME CHECKS FAILED", "|", tmp)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
