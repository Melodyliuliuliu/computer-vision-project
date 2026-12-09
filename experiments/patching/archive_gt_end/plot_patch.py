"""
Figures from patch_summary.csv (measure_patch.py) for the probe-linked patching.
Values are means over seeds; error bars SD over seeds (when there is more than one).

  probe_patch_<metric>.png  one panel per patch site (layers / steps): bars for region
                            (upstream, end) x mode (full = whole token, speed = only the
                            probe's speed direction, rand = random directions, averaged),
                            plus the failure -> failure control if run
  probe_vs_video.png        change of the end domino vs its baseline, per run: probe
                            readout at hi.L36@s15 (x) against the video (y); colour = mode,
                            marker = region. Points up and to the right: the representation
                            and the generated motion change together; points along the x axis:
                            the representation changes but the video does not.

Usage:
    python experiments/patching/plot_patch.py --out-dir $OUT [--metric R_speed]
--metric: any column of patch_summary.csv, e.g. R_speed, R_tilt, R_pix, R_probe, O_e, prec, valid.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MODE_COLOR = {"full": "#4c72b0", "speed": "#dd8452", "rand": "#999999", "control": "#55a868"}
REGION_MARKER = {"upstream": "o", "end": "s", "all": "^"}


def mode_group(row):
    if row["source"].startswith("seed"):
        return "control"
    return "rand" if str(row["mode"]).startswith("rand") else row["mode"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--metric", default="R_speed")
    a = ap.parse_args()
    df = pd.read_csv(a.out_dir / "patch_summary.csv")
    if "mode" not in df:
        df["mode"] = "full"
    m = a.metric
    if m not in df:
        raise SystemExit(f"{m} not in patch_summary.csv (columns: {', '.join(df.columns)})")
    fig_dir = a.out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    df = df[df.source != "self"].copy()
    df["group"] = df.apply(mode_group, axis=1)

    # 1. region x mode per site
    sites = df[df.region.isin(["upstream", "end"])].groupby(["layers", "steps"])
    sites = [(k, s) for k, s in sites if s.group.nunique() > 1]
    if sites:
        fig, axes = plt.subplots(1, len(sites), figsize=(5.2 * len(sites), 3.8), squeeze=False)
        order = ["full", "speed", "rand", "control"]
        for ax, ((lay, st), sub) in zip(axes[0], sites):
            regions = [r for r in ("upstream", "end") if r in set(sub.region)]
            groups = [g for g in order if g in set(sub.group)]
            w = 0.8 / len(groups)
            for j, g in enumerate(groups):
                for i, r in enumerate(regions):
                    v = sub[(sub.region == r) & (sub.group == g)][m].dropna()
                    if not len(v):
                        continue
                    sd = v.std() if len(v) > 1 else 0.0
                    ax.bar(i + (j - (len(groups) - 1) / 2) * w, v.mean(), w, yerr=sd, capsize=3,
                           color=MODE_COLOR[g], label=g if i == 0 or g == "control" else None)
            ax.set_xticks(range(len(regions)), regions)
            if m.startswith("R_"):
                ax.axhline(0, color="0.6", lw=0.8)
                ax.axhline(1, color="0.6", lw=0.8, ls="--")
                ax.set_ylabel(f"{m} (0 = baseline, 1 = GT)")
            else:
                ax.set_ylabel(m)
            ax.set_title(f"patched at L{lay}, steps {st}")
            h, l = ax.get_legend_handles_labels()
            ax.legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), frameon=False, fontsize=8)
        fig.suptitle("GT activations into the failing generation: whole token vs speed direction", fontsize=10)
        fig.tight_layout()
        out = fig_dir / f"probe_patch_{m}.png"
        fig.savefig(out, dpi=150)
        print("wrote", out)

    # 2. probe vs video
    if {"d_probe_end", "d_video_end_box"} <= set(df.columns):
        sub = df.dropna(subset=["d_probe_end", "d_video_end_box"])
        if len(sub):
            fig, ax = plt.subplots(figsize=(5.2, 4.4))
            for (g, r), s in sub.groupby(["group", "region"]):
                ax.scatter(s.d_probe_end, s.d_video_end_box, c=MODE_COLOR.get(g, "k"),
                           marker=REGION_MARKER.get(r, "o"), s=40, alpha=0.85, label=f"{g}, {r}")
            ax.axhline(0, color="0.7", lw=0.8)
            ax.axvline(0, color="0.7", lw=0.8)
            ax.set_xlabel("probe: change of end domino's predicted log speed")
            ax.set_ylabel("video: change of end domino's log speed (box)")
            ax.set_title("representation (hi.L36@s15) vs generated motion", fontsize=10)
            ax.legend(frameon=False, fontsize=7)
            fig.tight_layout()
            out = fig_dir / "probe_vs_video.png"
            fig.savefig(out, dpi=150)
            print("wrote", out)


if __name__ == "__main__":
    main()
