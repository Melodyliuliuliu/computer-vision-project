"""
Figures for contact-region patching (after measure_contact.py).

  contact_purple.png    Purple, per run: video transfer (T_video) and probe-readout transfer
                        around its onset (T_probe_win); 0 = target's, 1 = source's
  contact_readout.png   Purple's probe readout (predicted log(1+speed)) per latent frame, one
                        panel per target generation: both records and the runs patched into it
  contact_objects.png   T_video of every chain object x run (heatmap)

Usage:
    python experiments/patching/plot_contact.py --out-dir $OUT
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DOWN = "Domino_Purple"
CHAIN = ["Domino_Wood1", "Domino_Wood2", "Domino_Purple", "Domino_Purple.001"]
REGIONS = ["contact", "cause", "control"]
DIRS = ["factual -> cf", "cf -> factual"]
DIR_TXT = {"factual -> cf": "insert collision\n(factual → cf)", "cf -> factual": "remove collision\n(cf → factual)"}
C_VIDEO, C_PROBE = "#2a6fb0", "#e08a2c"


def run_label(r):
    return f"{r.region}\n{r.region_frames}"


def fig_purple(df, path):
    d = df[(df.object == DOWN) & (df.direction != "self")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, dr in zip(axes, DIRS):
        x = d[d.direction == dr].set_index("region").reindex(REGIONS).dropna(how="all")
        pos = np.arange(len(x))
        ax.bar(pos - 0.18, x.T_video, 0.36, color=C_VIDEO, label="video (T_video)")
        ax.bar(pos + 0.18, x.T_probe_win, 0.36, color=C_PROBE, label="probe readout, latent 8-11 (T_probe_win)")
        for p, (_, r) in zip(pos, x.iterrows()):
            on = "never" if pd.isna(r.onset_patched) else f"k={int(r.onset_patched)}"
            ax.text(p - 0.18, max(r.T_video, 0) + 0.03, f"onset\n{on}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(pos, [f"{g}\n{x.loc[g, 'region_frames']}" for g in x.index])
        ax.axhline(0, color="k", lw=0.8)
        ax.axhline(1, color="gray", lw=0.8, ls="--")
        ax.set_title(DIR_TXT[dr], fontsize=10)
    axes[0].set_ylabel("transfer toward the source\n(0 = target, 1 = source)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, frameon=False)
    for ax in axes:
        ax.set_ylim(min(-0.1, ax.get_ylim()[0]), max(1.25, ax.get_ylim()[1]))
    fig.suptitle("Purple's tokens are never patched: does it follow the swapped cause?", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_readout(logs, path):
    rec = {lg["gen_id"]: lg for lg in logs if lg.get("kind") == "record"}
    patches = [lg for lg in logs if lg.get("kind") == "patch" and not lg.get("self")]
    targets = [g for g in rec if any(p["target"] == g for p in patches)]
    if not targets:
        return
    fig, axes = plt.subplots(1, len(targets), figsize=(5.2 * len(targets), 3.8), sharey=True, squeeze=False)
    styles = {"contact": "-", "cause": "--", "control": ":"}
    for ax, tgt in zip(axes[0], sorted(targets, key=lambda g: "__factual__" in g)):
        for g, lg in rec.items():
            v = lg["probe_readout"]["pred_log_speed"].get(DOWN)
            if v is None:
                continue
            role = "factual" if "__factual__" in g else "cf"
            ax.plot(range(len(v)), v, color="k" if g == tgt else "0.6", lw=2.2,
                    label=f"record {role}" + (" (target)" if g == tgt else " (source)"))
        for lg in patches:
            if lg["target"] != tgt:
                continue
            v = lg["probe_readout"]["pred_log_speed"].get(DOWN)
            if v is None:
                continue
            a, b = lg["region_frames"]
            ax.plot(range(len(v)), v, ls=styles.get(lg["region"], "-"), lw=1.6,
                    label=f"patched: {lg['region']} @{a}-{b}")
        ax.axvspan(7, 10, color="#f2d7b6", alpha=0.5, lw=0)
        ax.set_xlabel("latent frame")
        ax.set_xticks(range(0, 21, 2))
        role = "cf (collision inserted)" if "__factual__" not in tgt else "factual (collision removed)"
        ax.set_title(f"target: {role}", fontsize=10)
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel("Purple: probe readout\npredicted log(1+speed), hi.L36@s15")
    fig.suptitle("Purple's internal speed readout (shaded: contact window, latent 7-10)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_objects(df, path):
    d = df[(df.direction != "self") & df.object.isin(CHAIN)].copy()
    d["run"] = d.direction.str.replace(" -> ", "→") + "\n" + d.region + " " + d.region_frames
    order = [r for dr in DIRS for g in REGIONS for r in d[(d.direction == dr) & (d.region == g)].run.unique()]
    m = d.pivot_table(index="object", columns="run", values="T_video").reindex(index=CHAIN, columns=order)
    fig, ax = plt.subplots(figsize=(1.3 * len(order) + 2, 3.2))
    im = ax.imshow(np.clip(m.values.astype(float), -0.5, 1.5), cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            ax.text(j, i, "" if pd.isna(v) else f"{v:.2f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(order)), order, fontsize=7)
    ax.set_yticks(range(len(CHAIN)), [c.replace("Domino_", "") for c in CHAIN])
    fig.colorbar(im, ax=ax, label="T_video")
    ax.set_title("T_video per object (box flow: check the strips before reading unpatched objects)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    df = pd.read_csv(a.out_dir / "contact_objects.csv")
    logs = [json.loads(p.read_text()) for p in sorted((a.out_dir / "logs").glob("*.json"))]
    fdir = a.out_dir / "figures"
    fdir.mkdir(exist_ok=True)
    fig_purple(df, fdir / "contact_purple.png")
    fig_readout(logs, fdir / "contact_readout.png")
    fig_objects(df, fdir / "contact_objects.png")
    p = df[(df.object == DOWN) & (df.direction != "self")]
    print(p[["direction", "region", "region_frames", "T_video", "onset_T", "onset_S", "onset_patched",
             "T_probe", "T_probe_win"]].round(3).to_string(index=False))
    print(f"\nfigures in {fdir}")


if __name__ == "__main__":
    main()
