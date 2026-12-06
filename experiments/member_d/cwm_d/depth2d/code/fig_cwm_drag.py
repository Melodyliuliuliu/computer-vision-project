"""Paper version of the depth2d round-2 figure (conclusion 1): CWM drags image-adjacent objects regardless of depth.

Descriptive redraw of results/1203/r2/cwm/r2_rows.json (written by analyze_r2.py; no new model run).
  (a) drag coupling (B's far-region displacement / A's) under the reversed k2 poke, for the five depths of B, with the
      contours about 4 px apart and about 55 px apart. Physically every value is 0 (A moves away from B).
      Values above 1.5 are B smeared into a ghost (optical flow overestimates); they are drawn as triangles at the top.
      Counts under each group = layouts where B "follows" by the pre-registered flow rule.
  (b) B 1.5 m behind A: share of layouts where B follows, against the measured contour distance (95% Wilson intervals).

Usage (from force-physics-research):
  python -I cwm_d/depth2d/code/fig_cwm_drag.py
"""
import argparse, json, math, statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

DEPTHS = [("d0", "same\ndepth"), ("B15", "1.5 m\nbehind"), ("B40", "4 m\nbehind"), ("F15", "1.5 m\nin front"), ("F25", "2.5 m\nin front")]
NEAR, FAR_ = "#0072B2", "#767676"      # Okabe-Ito blue for ~4 px; grey (4.5:1 on white) for ~55 px
SHAPE = {"domino": "o", "vase": "s"}
CAP = 1.5
COUNT_Y = -0.32
SWEEP = ("B15_3", "B15_9", "B15_17", "B15_34", "B15_55")


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def follows(R):
    return sum(bool(r["poke_k2_reversed"]["B_follows"]) for r in R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, default=Path("cwm_d/depth2d/results/1203/r2/cwm/r2_rows.json"))
    ap.add_argument("--out", type=Path, default=Path("cwm_d/depth2d/results/1205/fig_cwm_drag.png"))
    args = ap.parse_args()
    rows = json.load(open(args.rows))
    get = lambda cell: [r for r in rows if r["cell"] == cell]  # noqa: E731

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 4.1), gridspec_kw=dict(width_ratios=[1.7, 1]))
    # (a) coupling per layout, five depths x two contour distances
    for i, (d, lab) in enumerate(DEPTHS):
        for suffix, col, dx in (("_3", NEAR, -0.17), ("_55", FAR_, 0.17)):
            R = get(d + suffix)
            vals = [r["poke_k2_reversed"]["coupling"] for r in R if r["poke_k2_reversed"]["coupling"] is not None]
            for j, r in enumerate(R):
                c = r["poke_k2_reversed"]["coupling"]
                if c is None:
                    continue
                x = i + dx + (j % 6 - 2.5) * 0.025
                if c > CAP:
                    ax.plot(x, CAP + 0.08, "^", ms=5, color=col, mec="white", mew=0.6, zorder=3, clip_on=False)
                else:
                    ax.plot(x, c, SHAPE[r["B"]], ms=4.5, color=col, mec="white", mew=0.6, zorder=3)
            if vals:
                ax.hlines(statistics.median(vals), i + dx - 0.13, i + dx + 0.13, color="0.1", lw=1.4, zorder=4)
            ax.text(i + dx, COUNT_Y, f"{follows(R)}/{len(R)}", ha="center", va="center", fontsize=7.5, color=col)
    ax.axhline(0, color="0.35", lw=0.9, ls="--", zorder=1)
    ax.set_xticks(range(len(DEPTHS)))
    ax.set_xticklabels([lab for _, lab in DEPTHS], fontsize=8)
    ax.set_xlim(-0.5, len(DEPTHS) - 0.5)
    ax.set_ylim(-0.45, CAP + 0.2)
    ax.set_yticks([COUNT_Y, 0, 0.5, 1.0, 1.5])
    ax.set_yticklabels(["B follows", "0", "0.5", "1", "> 1.5"])
    ax.set_ylabel("drag coupling\n(B displacement / A displacement)", fontsize=9)
    ax.set_title("(a) A pushed away from B: an adjacent B follows at every depth", fontsize=9, loc="left")

    # (b) B 1.5 m behind: share of layouts where B follows, by contour distance
    xs, ks, ns = [], [], []
    for cell in SWEEP:
        R = get(cell)
        xs.append(statistics.median(r["contour_mask"] for r in R))
        ks.append(follows(R))
        ns.append(len(R))
    ps = [k / n for k, n in zip(ks, ns)]
    ci = [wilson(k, n) for k, n in zip(ks, ns)]
    bx.errorbar(xs, ps, yerr=[[max(0.0, p - lo) for p, (lo, _) in zip(ps, ci)], [max(0.0, hi - p) for p, (_, hi) in zip(ps, ci)]],
                fmt="o-", color="0.2", ms=5, lw=1.2, elinewidth=0.9, capsize=2.5, mec="white", mew=0.6, zorder=3)
    for x, (_, hi), k, n in zip(xs, ci, ks, ns):
        bx.text(x, hi + 0.035, f"{k}/{n}", ha="center", va="bottom", fontsize=7.5, color="0.2")
    bx.axhline(0, color="0.35", lw=0.9, ls="--", zorder=1)
    bx.set_xlim(0, 62)
    bx.set_ylim(-0.05, 1.18)
    bx.set_yticks([0, 0.5, 1.0])
    bx.set_yticklabels(["0", "0.5", "1"])
    bx.set_ylabel("share of layouts where B follows", fontsize=9)
    bx.set_xlabel("contour distance A–B (px, 832-px frame)", fontsize=9)
    bx.set_title("(b) B 1.5 m behind A, by contour distance", fontsize=9, loc="left")

    for a in (ax, bx):
        a.grid(axis="y", color="0.92", lw=0.6)
        a.set_axisbelow(True)
        a.tick_params(labelsize=8)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    # the "B follows" row is a label, not a value: no tick mark, no grid line, softer ink
    ax.yaxis.get_major_ticks()[0].tick1line.set_visible(False)
    ax.get_ygridlines()[0].set_visible(False)
    ax.get_yticklabels()[0].set_color("0.3")

    handles = [Line2D([], [], marker="o", ls="", color=NEAR, ms=5, label="contours ≈ 4 px apart"),
               Line2D([], [], marker="o", ls="", color="0.3", ms=4.5, label="domino B"),
               Line2D([], [], marker="o", ls="", color=FAR_, ms=5, label="contours ≈ 55 px apart"),
               Line2D([], [], marker="s", ls="", color="0.3", ms=4.5, label="vase B"),
               Line2D([], [], color="0.35", lw=0.9, ls="--", label="physics: B stays still"),
               Line2D([], [], marker="^", ls="", color="0.3", ms=5, label="B smeared into a ghost (coupling > 1.5)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7.5, frameon=False, handletextpad=0.4,
               columnspacing=1.6, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print("wrote", args.out)
    for d, _ in DEPTHS:
        for suffix in ("_3", "_55"):
            R = get(d + suffix)
            v = [r["poke_k2_reversed"]["coupling"] for r in R if r["poke_k2_reversed"]["coupling"] is not None]
            print(f"{d + suffix:7s} follows {follows(R)}/{len(R)}  median coupling {statistics.median(v):.2f}"
                  if v else f"{d + suffix} no values")
    print("sweep (B15):", ", ".join(f"{x:.0f} px {k}/{n}" for x, k, n in zip(xs, ks, ns)))


if __name__ == "__main__":
    main()
