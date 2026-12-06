"""Figure for conclusion 3 (D_CONCLUSIONS §4): how precisely must a push be aimed in A's scenes?

Descriptive; every number comes from results/1204/action_precision/precision_rows.csv (code/action_precision.py:
straight-line disc model, margin 0, 0.05 deg sweep; success = the candidate touches the red ball first and the red ball
leaves within T of the goal).
  (a) per family, the widest contiguous successful interval at T = 30 deg: the original ball in the factual scene
      against the alternate ball in the blocked scene (the only legal answer there);
  (b) blocked alternates: in how many of the 13 families does at least one of N equally spaced directions succeed?

Usage (from force-physics-research):
  python -I vlm_qa/code/fig_precision.py
"""
import argparse, csv, statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ORIG, ALT = "#6B6B6B", "#D55E00"      # neutral grey for the reference, Okabe-Ito vermillion for the blocked alternate
NS = (8, 16, 32, 72, 360)
TS = ((20, "#B0B0B0", 1.2), (30, "#3A3A3A", 2.0), (45, "#7A7A7A", 1.2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, default=Path("vlm_qa/results/1204/action_precision/precision_rows.csv"))
    ap.add_argument("--out", type=Path, default=Path("vlm_qa/results/1205/precision_windows.png"))
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.rows)))
    get = {(r["base_id"], r["variant"], r["candidate"]): r for r in rows}
    bases = sorted({r["base_id"] for r in rows})
    assert len(bases) == 13
    orig = {b: float(get[(b, "factual", "primary")]["largest_interval_T30"]) for b in bases}
    alt = {b: float(get[(b, "blocked", "alternate")]["largest_interval_T30"]) for b in bases}
    assert all(get[(b, "blocked", "alternate")]["legal"] == "True" for b in bases)
    order = sorted(bases, key=lambda b: orig[b])

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 3.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
    for y, b in enumerate(order):
        ax.plot([alt[b], orig[b]], [y, y], color="0.8", lw=1.2, zorder=1)
        ax.plot(orig[b], y, "o", ms=6.5, color=ORIG, mec="white", mew=1.0, zorder=3)
        ax.plot(alt[b], y, "D", ms=6, color=ALT, mec="white", mew=1.0, zorder=3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([b.replace("scene_", "") for b in order], fontsize=8)
    ax.set_ylabel("scene family", fontsize=9)
    ax.set_xlabel("widest successful aiming interval at T = 30° (degrees)", fontsize=9)
    ax.set_xlim(0, 19.5)
    ax.plot([], [], "o", ms=6.5, color=ORIG, label=f"original, factual (median {statistics.median(orig.values()):.1f}°)")
    ax.plot([], [], "D", ms=6, color=ALT, label=f"alternate, blocked (median {statistics.median(alt.values()):.1f}°)")
    ax.legend(loc="center right", bbox_to_anchor=(1.02, 0.30), fontsize=7.5, frameon=False)
    ratio = statistics.median(alt[b] / orig[b] for b in bases)
    narrower = sum(alt[b] < orig[b] for b in bases)
    ax.set_title(f"(a) The only legal push is narrower in {narrower}/13 families\n(median ratio {ratio:.2f})", fontsize=9, loc="left")

    for T, col, lw in TS:
        k = [sum(int(get[(b, "blocked", "alternate")][f"compass{n}_T{T}"]) > 0 for b in bases) for n in NS]
        bx.plot(NS, k, "-o", color=col, lw=lw, ms=4 if T != 30 else 5, zorder=3 if T == 30 else 2)
        x, y, ha = {20: (80, k[3] - 1.0, "left"), 30: (60, k[3], "right"), 45: (60, k[3], "right")}[T]
        bx.text(x, y, f"T = {T}°", va="center", ha=ha, fontsize=8, color=col)
    bx.set_xscale("log")
    bx.set_xticks(NS)
    bx.set_xticklabels([str(n) for n in NS], fontsize=8)
    bx.minorticks_off()
    bx.set_xlim(6.5, 700)
    bx.set_ylim(-0.6, 13.8)
    bx.set_yticks([0, 4, 8, 13])
    bx.set_xlabel("number of equally spaced push directions", fontsize=9)
    bx.set_ylabel("families with ≥ 1 successful direction\n(blocked alternate, of 13)", fontsize=9)
    bx.annotate("8 compass directions:\n0/13 at every T", xy=(8, 0), xytext=(9.5, 8.6), fontsize=7.5, color="0.25",
                arrowprops=dict(arrowstyle="-", color="0.5", lw=0.8))
    bx.set_title("(b) Coarse direction outputs cannot succeed", fontsize=9, loc="left")
    for a in (ax, bx):
        a.grid(axis="x" if a is ax else "y", color="0.92", lw=0.6)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(labelsize=8)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"wrote {args.out}; median original {statistics.median(orig.values()):.2f}, median blocked alternate "
          f"{statistics.median(alt.values()):.2f}, median ratio {ratio:.2f}, narrower {narrower}/13")
    for T, _, _ in TS:
        print(f"T{T}: " + ", ".join(f"{n} dirs {sum(int(get[(b, 'blocked', 'alternate')][f'compass{n}_T{T}']) > 0 for b in bases)}/13" for n in NS))


if __name__ == "__main__":
    main()
