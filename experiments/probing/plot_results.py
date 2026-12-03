"""
Per-variable figures from sweep.csv:
  <var>_heatmap.png  probe score (within-scene metric averaged over the 4 held-out scenes),
                     layer (rows) x denoising step (columns); column labels
                     give the expert (hi = high-noise + ControlNet, lo = low-noise)
  <var>_margin_heatmap.png  same, minus the input-only L0 score at that step (per-scene means)
  <var>_layers.png   score vs layer, one line per step, with the input-only baselines
                     (L0 = noisy latent + image condition, ctrl = control-signal embedding),
                     the geometry-only baseline and the shuffled-label control

    python experiments/probing/plot_results.py --results experiments/probing/results
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PRIMARY = {"reg": "r2", "clf": "auc", "dir": "cos_sim"}
CHANCE = {"r2": 0.0, "auc": 0.5, "cos_sim": 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    args = ap.parse_args()
    sw = pd.read_csv(args.results / "sweep.csv")
    bp = args.results / "baseline_meta.csv"
    base = pd.read_csv(bp) if bp.exists() else pd.DataFrame()
    out = args.results / "figures"
    out.mkdir(exist_ok=True)
    for var, d in sw.groupby("var"):
        m = PRIMARY[d.task.iloc[0]]
        layers = d[d.site != "ctrl"]
        steps = sorted(layers.step.unique())
        lay = sorted(layers.layer.unique())
        expert = layers.groupby("step").expert.first()
        H = layers.pivot_table(index="layer", columns="step", values="score")
        H = H.reindex(index=lay, columns=steps)
        fig, ax = plt.subplots(figsize=(1.0 + 0.7 * len(steps), 0.9 + 0.4 * len(lay)))
        lo, hi = CHANCE[m], max(CHANCE[m] + 1e-3, np.nanmax(H.values))
        im = ax.imshow(H.values, aspect="auto", cmap="viridis", vmin=lo, vmax=hi, origin="lower")
        for (i, j), v in np.ndenumerate(H.values):
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="w" if v < (lo + hi) / 2 else "k")
        ax.set_xticks(range(len(steps)), [f"{s}\n{expert[s]}" for s in steps], fontsize=7)
        ax.set_yticks(range(len(lay)), [f"L{l}" + (" (input)" if l == 0 else "") for l in lay], fontsize=7)
        ax.set_xlabel("denoising step (0 = noisiest) / expert")
        ax.set_ylabel("DiT block (residual stream entering it)")
        ax.set_title(f"{var}: {m}, mean over held-out scenes")
        fig.colorbar(im, ax=ax, fraction=0.04)
        fig.tight_layout()
        fig.savefig(out / f"{var}_heatmap.png", dpi=130)
        plt.close(fig)

        if "margin_over_L0" in layers and layers.margin_over_L0.notna().any():
            M = layers[layers.site != "L0"].pivot_table(index="layer", columns="step", values="margin_over_L0")
            M = M.reindex(index=[l for l in lay if l != 0], columns=steps)
            v = max(1e-3, np.nanmax(np.abs(M.values)))
            fig, ax = plt.subplots(figsize=(1.0 + 0.7 * len(steps), 0.9 + 0.4 * len(M)))
            im = ax.imshow(M.values, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v, origin="lower")
            for (i, j), x in np.ndenumerate(M.values):
                if np.isfinite(x):
                    ax.text(j, i, f"{x:+.2f}", ha="center", va="center", fontsize=7)
            ax.set_xticks(range(len(steps)), [f"{s}\n{expert[s]}" for s in steps], fontsize=7)
            ax.set_yticks(range(len(M)), [f"L{l}" for l in M.index], fontsize=7)
            ax.set_xlabel("denoising step (0 = noisiest) / expert")
            ax.set_ylabel("DiT block")
            ax.set_title(f"{var}: margin over input-only L0 (mean per-scene {m})")
            fig.colorbar(im, ax=ax, fraction=0.04)
            fig.tight_layout()
            fig.savefig(out / f"{var}_margin_heatmap.png", dpi=130)
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4))
        cmap = plt.get_cmap("plasma")
        for i, s in enumerate(steps):
            ds = layers[layers.step == s].sort_values("layer")
            ax.plot(ds.layer, ds["score"], "-o", ms=3, color=cmap(i / max(1, len(steps) - 1)),
                    label=f"step {s} ({expert[s]})")
        ctrl = d[d.site == "ctrl"]
        if not ctrl.empty:
            ax.axhline(ctrl["score"].max(), color="tab:green", ls="--", lw=1, label="ctrl embedding (best step)")
        sh = layers["shuffled_fold_mean"] if "shuffled_fold_mean" in layers else layers["shuffled_" + m]
        if sh.notna().any():
            ax.axhline(sh.max(), color="gray", ls=":", lw=1, label="shuffled labels (max over sites)")
        if not base.empty and (base["var"] == var).any():
            bcol = "fold_mean" if "fold_mean" in base else m
            ax.axhline(base.loc[base["var"] == var, bcol].iloc[0], color="k", ls="-.", lw=1,
                       label="geometry only")
        ax.axhline(CHANCE[m], color="k", lw=0.5)
        ax.set_xlabel("DiT block (L0 = input-only)")
        ax.set_ylabel(f"{m} (mean over held-out scenes)")
        ax.set_title(var)
        ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig.savefig(out / f"{var}_layers.png", dpi=130)
        plt.close(fig)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
