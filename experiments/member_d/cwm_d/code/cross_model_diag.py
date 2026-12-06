"""Diagnostic panel for one generation: CWM input / predictions and the shared pixel-change map.

Row 1: input224 and the CWM prediction for each condition, with object boxes.
Row 2: the "changed" map used by cross_model.py (|pred - input| minus its median, > DIFF_THR).

Usage (from cwm_d):
  .venv/bin/python -I code/cross_model_diag.py l_turn_domino_obstacle_course__factual \
      --out results/1203/cross_model/diag
"""
import argparse, json, os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

DIFF_THR = 0.08
CONDS = ["anchors_only", "background_k2", "poke_k2", "poke_k2_reversed"]


def gray(path):
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.float64)
    return np.rint(0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]) / 255.0


def changed_map(g0, g1):
    d = np.abs(g1 - g0)
    return np.clip(d - np.median(d), 0, None) > DIFF_THR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gen")
    ap.add_argument("--all35", default="results/1203/all35")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(f"{a.all35}/scenes/{a.gen}.json"))
    inp = f"{a.all35}/inputs224/{a.gen}.png"
    g0 = gray(inp)
    fig, ax = plt.subplots(2, 1 + len(CONDS), figsize=(3.2 * (1 + len(CONDS)), 6.6))
    imgs = [("input", inp)] + [(c, f"{a.all35}/preds/{a.gen}__{c}.png") for c in CONDS]
    for j, (name, p) in enumerate(imgs):
        ax[0, j].imshow(Image.open(p).convert("RGB"))
        ax[0, j].set_title(name, fontsize=9)
        if j == 0:
            ax[1, j].imshow(g0, cmap="gray", vmin=0, vmax=1)
            ax[1, j].set_title("input (gray)", fontsize=9)
        else:
            ch = changed_map(g0, gray(p))
            ax[1, j].imshow(ch, cmap="gray", vmin=0, vmax=1)
            ax[1, j].set_title(f"changed px: {ch.mean():.3f}", fontsize=9)
            for (src, dst) in meta["conditions"][name]["moves"]:
                if src == dst:
                    continue
                for (r, c), col in ((src, "cyan"), (dst, "magenta")):
                    ax[1, j].add_patch(mpatches.Rectangle((c * 8, r * 8), 8, 8, fill=False, ec=col, lw=1))
        for i in range(2):
            for o in meta["objects"]:
                x0, y0, x1, y1 = o["box224"]
                ax[i, j].add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                                      ec="yellow" if o["participant"] != "starter" else "red", lw=0.6))
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
    fig.suptitle(f"{a.gen}  (red box = trigger; row 2 cyan/magenta = prompted src/dst patch)", fontsize=10)
    fig.tight_layout()
    out = f"{a.out}/{a.gen}.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
