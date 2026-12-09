"""
Figures from patch_summary.csv (measure_patch.py).

  pair_patch_transfer.png  transfer to the patched object by mode (speed = probe's U,
                           rand = random directions, full = whole token): video (filled)
                           and probe readout (hatched), mean +- SD over runs, one dot per run.
                           Dashed lines: 0 = target, 1 = source.
  pair_patch_probe_vs_video.png  per run, T_probe (x) against T_video (y), colour = mode.
                           On the diagonal: representation and motion move together;
                           along the x axis: readout moved, motion did not.

Usage:  python experiments/patching/plot_patch.py --out-dir $OUT
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ORDER = ["speed", "rand", "full"]
COLOR = {"speed": "#dd8452", "rand": "#9a9a9a", "full": "#4c72b0"}


def group(m):
    return "rand" if str(m).startswith("rand") else str(m)


def plot(runs, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    r = runs[~runs["self"].astype(bool)].copy()
    r["group"] = r["mode"].map(group)
    groups = [g for g in ORDER if g in set(r.group)] + sorted(set(r.group) - set(ORDER))
    out = []

    fig, ax = plt.subplots(figsize=(1.9 * len(groups) + 1.5, 3.6))
    x = np.arange(len(groups))
    for i, (col, hatch, lab) in enumerate((("T_video", None, "video"), ("T_probe", "//", "probe readout"))):
        mu = [r[r.group == g][col].mean() for g in groups]
        sd = [r[r.group == g][col].std() for g in groups]
        xs = x + (i - 0.5) * 0.36
        ax.bar(xs, mu, 0.34, yerr=np.nan_to_num(sd), capsize=3, color=[COLOR.get(g, "#55a868") for g in groups],
               alpha=0.9 if hatch is None else 0.45, hatch=hatch, edgecolor="black", linewidth=0.6, label=lab)
        for xi, g in zip(xs, groups):
            v = r[r.group == g][col].dropna()
            ax.scatter(np.full(len(v), xi) + np.linspace(-0.08, 0.08, len(v)), v, s=9, color="black", zorder=3)
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(1, color="black", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("transfer (0 = target, 1 = source)")
    ax.set_title("pair patching at hi.L36, steps 10-20: patched object")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    p = fig_dir / "pair_patch_transfer.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    out.append(p)

    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    for g in groups:
        s = r[r.group == g]
        ax.scatter(s.T_probe, s.T_video, s=28, color=COLOR.get(g, "#55a868"), label=g, edgecolor="black", linewidth=0.4)
    lim = [min(-0.2, np.nanmin(r[["T_probe", "T_video"]].values) - 0.1),
           max(1.2, np.nanmax(r[["T_probe", "T_video"]].values) + 0.1)]
    ax.plot(lim, lim, color="black", lw=0.7, ls=":")
    ax.axhline(0, color="black", lw=0.5)
    ax.axvline(0, color="black", lw=0.5)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("T_probe (readout at hi.L36@s15)")
    ax.set_ylabel("T_video (optical-flow speed)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    p = fig_dir / "pair_patch_probe_vs_video.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    runs = pd.read_csv(a.out_dir / "patch_summary.csv")
    for p in plot(runs, a.out_dir / "figures"):
        print("wrote", p)


if __name__ == "__main__":
    main()
