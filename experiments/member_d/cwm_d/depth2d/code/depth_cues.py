"""How much monocular depth information each depth2d frame carries about B relative to A.

The main single-frame cue in this room is height in the image of the ground contact (farther = higher, floor seen
from 3.7 m at a 7.9 deg pitch), plus relative size. Measured on the amodal render masks:
  dbase  = A's bottom row - B's bottom row (px, 832x480; > 0: B stands farther back)
  B height (px) and B height relative to the same B type in S0 at the same A position.

Usage (from cwm_d):
  .venv/bin/python -I depth2d/code/depth_cues.py --renders depth2d/results/1203/renders
"""
import argparse, json
from pathlib import Path

import numpy as np

CELLS = ["S0", "B15", "B40", "F15", "F25", "T0", "O40", "CH", "FAR"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders", type=Path, required=True)
    a = ap.parse_args()
    rows = {}
    for p in sorted((a.renders / "meta").glob("*.json")):
        m = json.loads(p.read_text())
        l = m["layout"]
        mk = np.load(a.renders / "masks" / f"{m['id']}.npz")
        ya, yb = np.nonzero(mk["A_amodal"])[0], np.nonzero(mk["B_amodal"])[0]
        rows[(l["cell"], l["B"], l["a_x"])] = dict(dbase=int(ya.max() - yb.max()), b_h=int(yb.max() - yb.min() + 1))
    L = ["| 条件 | B | B 着地点比 A 高多少 px（832 尺度；A 在 x = −3、−1、+1 m） | 224 尺度（CWM 补丁 = 8 px） | B 高度相对 S0 |",
         "|---|---|---|---|---|"]
    for c in CELLS:
        for b in ("domino", "vase"):
            xs = sorted(x for (cc, bb, x) in rows if cc == c and bb == b)
            d = [rows[(c, b, x)]["dbase"] for x in xs]
            rel = [rows[(c, b, x)]["b_h"] / rows[("S0", b, x)]["b_h"] for x in xs]
            L.append(f"| {c} | {b} | {', '.join(str(v) for v in d)} | {min(d) * 224 / 480:.0f} 到 {max(d) * 224 / 480:.0f} | "
                     f"{min(rel):.2f} 到 {max(rel):.2f} |")
    txt = ("# 单帧里的深度线索（渲染掩码实测）\n\n"
           "这个房间里最主要的单目深度线索是物体着地点在画面上的高度（相机高 3.7 m、俯视 7.9°，越远越靠上），其次是大小。"
           "正值表示 B 的着地点比 A 高（更远）。\n\n" + "\n".join(L) + "\n")
    (a.renders / "DEPTH_CUES.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
