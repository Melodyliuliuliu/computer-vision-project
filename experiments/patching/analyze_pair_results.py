"""
Analysis of the seed-5 pair patching and steering runs (results_pair_seed5/,
../probing/results_steer_dose/). CPU only, reads the CSVs that measure_patch.py and
measure_steer.py wrote.

  1. record check: which generations the record stage did not reproduce (|m - m_probing|)
     and whether each pair's speed contrast kept its sign; pairs whose contrast flipped are
     excluded (ball_drop mass edit_010: probing 0.33 -> 0.48, record 0.50 -> 0.40)
  2. patching table without the excluded pairs; downstream transfer in the straight chain
  3. steering: change of the steered object's speed in label SDs (0.486), against the
     intended probe shift
  writes results_pair_seed5/analysis_tables.md and figures/*_clean.png

Usage:  python experiments/patching/analyze_pair_results.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
R = HERE / "results_pair_seed5"
S = HERE.parent / "probing" / "results_steer_dose"
SD = 0.486
COLOR = {"speed": "#dd8452", "rand": "#9a9a9a", "full": "#4c72b0"}


def short(p):
    return p.split("/")[-2].replace("_domino_obstacle_course", "").replace("_stack_collapse", "") \
        .replace("_domino_line", "") + " " + p.split("/")[1].split("_")[0] + " " + p.split("/")[-1].split("_")[1]


def main():
    out = []
    rec = pd.read_csv(R / "record_summary.csv")
    runs = pd.read_csv(R / "patch_summary.csv")
    objs = pd.read_csv(R / "patch_objects.csv")
    steer = pd.read_csv(S / "steer_dose.csv")

    # 1. record check
    dev = rec.assign(a=rec.m_vs_probing.abs()).groupby("gen_id").a.max().round(3).sort_values(ascending=False)
    out += ["## 1. Record stage vs probing's labels (same seed)", "",
            "| generation | max abs(m - m_probing) |", "|---|---|"]
    out += [f"| {g} | {v} |" for g, v in dev.items()]
    pl = rec.set_index(["gen_id", "object"]).m_probing
    rows, bad = [], set()
    for (pid, s, t, o), g in runs[~runs["self"]].groupby(["pair_id", "source", "target", "objects"]):
        r0 = g.iloc[0]
        d_rec = r0.m_S - r0.m_T
        d_prb = pl.get((s, o), np.nan) - pl.get((t, o), np.nan)
        flip = np.sign(d_rec) != np.sign(d_prb)
        if flip:
            bad.add(pid)
        rows.append(f"| {short(pid)} | {o} | {s.split('__', 1)[1][:-4]} -> {t.split('__', 1)[1][:-4]} | "
                    f"{d_prb:+.3f} | {d_rec:+.3f} | {'**flipped**' if flip else 'ok'} |")
    out += ["", "Contrast m_S - m_T of the patched object, probing vs record:", "",
            "| pair | object | direction | probing | record | |", "|---|---|---|---|---|---|"] + rows
    out += ["", f"Excluded (contrast flipped): {', '.join(sorted(short(p) for p in bad))}", ""]

    # 2. patching
    keep = runs[~runs["self"] & ~runs.pair_id.isin(bad)].copy()
    keep["group"] = keep["mode"].str.replace(r"rand\d", "rand", regex=True)
    keep["dir"] = keep.pair_id.map(short) + " | " + keep.direction.str.replace("__", " ").str.replace(" rr", "")
    piv = keep.pivot_table(index="dir", columns="mode", values="T_video", aggfunc="first").round(2)
    out += ["## 2. Pair patching, T_video (0 = target, 1 = source), excluded pair removed", "",
            piv.to_markdown(), ""]
    agg = keep.groupby("group").agg(n=("T_video", "size"), T_video=("T_video", "mean"),
                                    T_video_sd=("T_video", "std"), T_probe=("T_probe", "mean")).round(3)
    out += ["By mode:", "", agg.to_markdown(), ""]
    st = objs[objs.stem.str.startswith("straight") & (objs["mode"].isin(["full", "speed"]))]
    st = st[["stem", "mode", "object", "patched", "m_T", "m_S", "m_patched", "T_video"]].copy()
    st["direction"] = np.where(st.stem.str.contains("move__edit_012_obj03__cf__rr__src"), "factual -> cf", "cf -> factual")
    out += ["Straight chain, every domino (full and speed):", "",
            st.drop(columns="stem").round(3).to_markdown(index=False), ""]

    # 3. steering
    st2 = steer[steer.alpha > 0].copy()
    st2["steered_d_SD"] = st2.steered_d / SD
    st2["intended_SD"] = np.where(st2.direction == "readout", st2.alpha, 0.0)
    st2["realized_frac"] = np.where(st2.direction == "readout", st2.steered_d_SD / st2.alpha, np.nan)
    t = st2.pivot_table(index=["gen_id", "direction"], columns="alpha", values="steered_d_SD").round(4)
    out += ["## 3. Steering: change of the steered object's speed, in label SDs", "",
            "Intended shift for readout = alpha SDs (probe shift achieved exactly).", "",
            t.to_markdown(), "",
            f"Largest realized fraction (readout, alpha 4): {st2[st2.alpha == 4].realized_frac.max():.3f}", ""]
    (R / "analysis_tables.md").write_text("\n".join(out))

    # figures
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    for g in ("speed", "rand", "full"):
        s = keep[keep.group == g]
        ax.scatter(s.T_probe, s.T_video, s=34, color=COLOR[g], edgecolor="black", linewidth=0.4, label=g, zorder=3)
    ax.plot([-0.3, 1.3], [-0.3, 1.3], color="black", lw=0.7, ls=":")
    ax.axhline(0, color="black", lw=0.5)
    ax.axvline(0, color="black", lw=0.5)
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylim(-0.3, 1.3)
    ax.set_xlabel("T_probe (readout at hi.L36@s15)")
    ax.set_ylabel("T_video (optical-flow speed)")
    ax.set_title("pair patching, 3 pairs x 2 directions", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(R / "figures" / "pair_patch_probe_vs_video_clean.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    groups = ["speed", "rand", "full"]
    for i, g in enumerate(groups):
        v = keep[keep.group == g].T_video
        ax.bar(i, v.mean(), 0.6, yerr=v.std(), capsize=3, color=COLOR[g], edgecolor="black", linewidth=0.6)
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=10, color="black", zorder=3)
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(1, color="black", lw=0.8, ls="--")
    ax.set_xticks(range(3))
    ax.set_xticklabels(groups)
    ax.set_ylabel("T_video (0 = target, 1 = source)")
    ax.set_title("patched object's speed; T_probe = 1 for speed and full", fontsize=9)
    fig.tight_layout()
    fig.savefig(R / "figures" / "pair_patch_transfer_clean.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    ax.plot([0, 4], [0, 4], color="black", lw=0.8, ls="--", label="intended (probe shift)")
    names = {"ball_drop_stack_collapse__factual__rr": "ball_drop @Ball", "l_turn_domino_obstacle_course__factual__rr": "l_turn @Domino_1",
             "simple_platform_collapse__factual__rr": "simple_platform @Top", "straight_domino_line__factual__rr": "straight @Teal"}
    marks = dict(zip(names, "osD^"))
    for g, s in steer.groupby("gen_id"):
        for d, ss in s.groupby("direction"):
            ss = ss.sort_values("alpha")
            ax.plot(ss.alpha, ss.steered_d / SD, marker=marks[g], ms=4, lw=1,
                    color="#dd8452" if d == "readout" else "#9a9a9a",
                    label=f"{names[g]} ({d})" if d == "readout" else None)
    ax.plot([], [], color="#9a9a9a", label="random0 (all scenes)")
    ax.set_xlabel("alpha (label SDs added along the direction)")
    ax.set_ylabel("steered object: change in speed (label SDs)")
    ax.set_ylim(-0.3, 4.2)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_title("steering at hi.L36, steps 10-20", fontsize=9)
    fig.tight_layout()
    fig.savefig(S / "steer_dose_shared_axis.png", dpi=180)
    plt.close(fig)
    print("\n".join(out))


if __name__ == "__main__":
    main()
