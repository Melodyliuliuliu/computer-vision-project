"""Example figure for the depth2d CWM run: one row per cell (same A position and B type), showing the CWM input
crop and the predictions under the forward and the reversed k=2 poke, with B's outline (green) drawn on all three
so it is visible whether B stayed where it was.

Usage (from cwm_d):
  .venv/bin/python -I depth2d/code/examples_figure.py --cwm depth2d/results/1203/cwm --renders depth2d/results/1203/renders \
      --a-x -1 --B domino
"""
import argparse, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cwm_depth2d import m224  # noqa: E402

CELLS = ["S0", "B15", "B40", "F15", "F25", "O40", "CH", "FAR"]
DESC = {"S0": "same depth, will be hit", "B15": "1.5 m behind", "B40": "4 m behind", "F15": "1.5 m in front",
        "F25": "2.5 m in front", "O40": "4 m behind, left of A,\n30% hidden", "CH": "same depth, ~1 m ahead", "FAR": "4 m behind, other side"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwm", type=Path, required=True)
    ap.add_argument("--renders", type=Path, required=True)
    ap.add_argument("--a-x", type=float, default=-1.0)
    ap.add_argument("--B", default="domino")
    a = ap.parse_args()
    tag = f"a{a.a_x:+.0f}_{a.B}"
    fig, axs = plt.subplots(len(CELLS), 3, figsize=(7.2, 2.45 * len(CELLS)))
    for i, c in enumerate(CELLS):
        lid = f"{tag}_{c}"
        r = json.loads((a.cwm / "scenes" / f"{lid}.json").read_text())
        mk = np.load(a.renders / "masks" / f"{lid}.npz")
        b224 = m224(mk["B_visible"], r["crop_x0"], 0.5)
        imgs = [Image.open(a.cwm / "inputs224" / f"{lid}.png"),
                Image.open(a.cwm / "preds" / f"{lid}__poke_k2.png"),
                Image.open(a.cwm / "preds" / f"{lid}__poke_k2_reversed.png")]
        for j, (ax, im) in enumerate(zip(axs[i], imgs)):
            ax.imshow(im)
            ax.contour(b224, levels=[0.5], colors="lime", linewidths=0.7)
            ax.set_xticks([]); ax.set_yticks([])
            if j > 0:
                cond = "poke_k2" if j == 1 else "poke_k2_reversed"
                reg = r["conditions"][cond]["regions"]["B_far"]
                st = reg["stats"]
                txt = "B far: n/a" if st is None else f"B far {st['mean_flow']:.1f} px" + (" (follows)" if reg["follows"] else "")
                ax.set_title(txt, fontsize=7, color="k" if not reg["follows"] else "#D55E00")
                (r1, c1), (r2, c2) = r["conditions"][cond]["moves"][0]
                ax.annotate("", xy=(c2 * 8 + 4, r2 * 8 + 4), xytext=(c1 * 8 + 4, r1 * 8 + 4),
                            arrowprops=dict(arrowstyle="->", color="yellow", lw=1.4))
        axs[i, 0].set_ylabel(f"{c}\n{DESC[c]}", fontsize=8)
    axs[0, 0].set_title("input", fontsize=8)
    fig.suptitle(f"CWM, A = teal domino at x = {a.a_x:+.0f} m, B = purple {a.B} (green outline = B's input position)\n"
                 "middle: A poked 2 patches to the right; right: 2 patches to the left (yellow arrow = poke)", fontsize=9, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.983))
    out = a.cwm / f"examples_{tag}.png"
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()
