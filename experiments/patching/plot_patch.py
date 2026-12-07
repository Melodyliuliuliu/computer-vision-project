"""
Figures from patch_summary.csv (measure_patch.py). Each figure is drawn only if the
summary has the runs for it; values are means over seeds, error bars SD over seeds.

  step_sweep.png    R vs step window: gt|all|W|upstream (upstream forced to GT) and
                    gt|head|W|all (the whole prediction from GT, upper bound)
  layer_step.png    heat map of R for gt|<single layer>|<window>|upstream
  regions_*.png     R per region (and the failure->failure control) at each layer/window
                    that has more than one region
--metric picks the column (default R_speed); validity and specificity columns work too,
e.g. --metric O_e or --metric prec.

Usage:
    python experiments/patching/plot_patch.py --out-dir /root/autodl-tmp/patch [--metric R_pix]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def win_key(w):
    return int(str(w).split("-")[0].split(",")[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--metric", default="R_speed",
                    choices=["R_speed", "R_tilt", "R_pix", "R_COA", "COA", "O_e", "IoU_eff", "prec", "IoU_pres", "valid"])
    a = ap.parse_args()
    df = pd.read_csv(a.out_dir / "patch_summary.csv")
    m = a.metric
    if m not in df:
        raise SystemExit(f"{m} missing: measure_patch.py needs the baseline runs and the GT video")
    fig_dir = a.out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    gt = df[df.source == "gt"]

    # 1. step sweep
    ss = gt[((gt.layers == "all") & (gt.region == "upstream")) | ((gt.layers == "head") & (gt.region == "all"))]
    ss = ss[ss.steps != "0-49"]
    if ss.steps.nunique() > 1:
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        for (lay, reg), sub in ss.groupby(["layers", "region"]):
            g = sub.groupby("steps")[m].agg(["mean", "std"]).reset_index()
            g = g.sort_values("steps", key=lambda s: s.map(win_key))
            label = "upstream forced to GT (all blocks)" if reg == "upstream" else "whole prediction from GT"
            ax.errorbar(range(len(g)), g["mean"], yerr=g["std"].fillna(0), marker="o", capsize=3, label=label)
            ax.set_xticks(range(len(g)), g.steps)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.axhline(1, color="0.6", lw=0.8, ls="--")
        ax.set_xlabel("patched denoising steps")
        ax.set_ylabel(f"{m} (0 = baseline, 1 = GT)" if m.startswith("R_") else m)
        ax.set_title("When is the last domino's fate decided?")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "step_sweep.png", dpi=150)
        print("wrote", fig_dir / "step_sweep.png")

    # 2. layer x window
    single = gt[(gt.region == "upstream") & gt.layers.astype(str).str.fullmatch(r"\d+")]
    if single.layers.nunique() > 1:
        piv = single.pivot_table(index="layers", columns="steps", values=m, aggfunc="mean")
        piv.index = piv.index.astype(int)
        piv = piv.sort_index()
        piv = piv[sorted(piv.columns, key=win_key)]
        fig, ax = plt.subplots(figsize=(1.2 + 0.9 * piv.shape[1], 1.0 + 0.32 * piv.shape[0]))
        lim = max(1.0, float(np.nanmax(np.abs(piv.values))))
        im = ax.imshow(piv.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(piv.shape[1]), piv.columns)
        ax.set_yticks(range(piv.shape[0]), piv.index)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
        ax.set_xlabel("patched denoising steps")
        ax.set_ylabel("block (pre-hook)")
        ax.set_title(f"upstream patched from GT, one block: {m}")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(fig_dir / "layer_step.png", dpi=150)
        print("wrote", fig_dir / "layer_step.png")

    # 3. regions (incl. failure -> failure) at each (layers, steps) with several regions
    order = ["upstream", "end", "background", "shuffled", "all"]
    sites = df.groupby(["layers", "steps"]).filter(lambda s: s.region.nunique() > 2)
    for (lay, st), sub in sites.groupby(["layers", "steps"]):
        sub = sub.assign(cond=np.where(sub.source == "gt", "gt:" + sub.region, sub.source + ":" + sub.region))
        g = sub.groupby("cond")[m].agg(["mean", "std"])
        keys = [f"gt:{r}" for r in order if f"gt:{r}" in g.index] + [k for k in g.index if not k.startswith("gt:")]
        g = g.loc[keys]
        fig, ax = plt.subplots(figsize=(1.5 + 0.8 * len(g), 3.4))
        ax.bar(range(len(g)), g["mean"], yerr=g["std"].fillna(0), capsize=3,
               color=["#4c72b0" if k.startswith("gt:") else "#999999" for k in g.index])
        ax.set_xticks(range(len(g)), g.index, rotation=30, ha="right")
        ax.axhline(0, color="0.6", lw=0.8)
        ax.axhline(1, color="0.6", lw=0.8, ls="--")
        ax.set_ylabel(m)
        ax.set_title(f"layers {lay}, steps {st}")
        fig.tight_layout()
        name = f"regions_L{str(lay).replace(',', '_')}_s{st}.png"
        fig.savefig(fig_dir / name, dpi=150)
        print("wrote", fig_dir / name)


if __name__ == "__main__":
    main()
