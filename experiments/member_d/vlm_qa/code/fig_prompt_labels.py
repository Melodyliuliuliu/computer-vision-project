"""Figure: how the wording of the detection prompt changes the 4B's labels and the push success, on the 13 blocked
families (DESIGN §13, §14, §15). Descriptive summary of the pre-registered metrics written by `detect_vocab.py analyze`
(§13's and §14's outputs are re-scored there under the same rules).

Rows: five prompts. Panels (small multiples, one measure each, so no colour carries identity):
  1. the obstacle is not called red / cyan / orange (r15 audit);
  2. all three balls are called by the task's exact colour words (r15 audit);
  3. the push succeeds when only the exact words map labels to balls (r15, scan planner, T = 30 deg);
  4. the push succeeds with the §14 synonym table (r14, same planner).
The ceiling of panels 3-4 (the same planner on the true positions) is 13/13.

Usage (from force-physics-research):
  python -I vlm_qa/code/fig_prompt_labels.py
"""
import argparse, csv, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_angle import wilson  # noqa: E402

LABEL, EXEC = "#0072B2", "#D55E00"   # Okabe-Ito blue / vermillion, as in fig_choice_vs_exec.py (execution = vermillion)
PROMPTS = [("s13", "Lists the objects (§13)"),
           ("o3", "Red, cyan, orange; other colours allowed (§15 o3)"),
           ("o4", "Red, cyan, orange, gray; others allowed (§15 o4)"),
           ("c4", "Only red, cyan, orange, gray (§15 c4)"),
           ("s14", "No objects, no colour words (§14)")]
PANELS = [("Obstacle not called\nred / cyan / orange", "audit", "r15", "obstacle_labelled", LABEL, "o"),
          ("All 3 balls called by\nthe task's colour words", "audit", "r15", "balls_labelled", LABEL, "o"),
          ("Push succeeds:\nexact colour words only", "rows", "r15", "success_T30", EXEC, "D"),
          ("Push succeeds: with\nthe §14 synonym table", "rows", "r14", "success_T30", EXEC, "D")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("vlm_qa/results/1205/detect_vocab"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    audit = [r for r in csv.DictReader(open(args.dir / "detect_vocab_audit.csv")) if r["variant"] == "blocked"]
    rows = [r for r in csv.DictReader(open(args.dir / "detect_vocab_rows.csv")) if r["variant"] == "blocked" and r["planner"] == "scan"]
    fig, axes = plt.subplots(1, len(PANELS), figsize=(11.2, 2.9), sharey=True)
    ys = list(range(len(PROMPTS)))[::-1]
    table = {}
    for ax, (title, kind, rule, key, col, mk) in zip(axes, PANELS):
        data = audit if kind == "audit" else rows
        for y, (src, _) in zip(ys, PROMPTS):
            X = [r for r in data if r["source"] == src and r["rule"] == rule]
            k, n = sum(r[key] == "True" for r in X), len(X)
            assert n == 13, (src, rule, key, n)
            lo, hi = wilson(k, n)
            ax.hlines(y, lo, hi, color=col, lw=1.6, alpha=0.9)
            ax.plot(k / n, y, mk, ms=7, color=col, mec="white", mew=1.2, zorder=3)
            ax.text(min(hi, 1.0) + 0.05, y, f"{k}/{n}", va="center", ha="left", fontsize=8, color="0.25")
            table[(title.replace("\n", " "), src)] = f"{k}/{n}"
        ax.set_title(title, fontsize=9)
        ax.set_xlim(-0.04, 1.36)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["0", "50%", "100%"], fontsize=8)
        ax.grid(axis="x", color="0.9", lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([p[1] for p in PROMPTS], fontsize=9)
    fig.supxlabel("share of the 13 blocked scene families (95% Wilson interval)", fontsize=9)
    fig.tight_layout()
    out = args.out or args.dir / "prompt_labels.png"
    fig.savefig(out, dpi=150)
    for (t, s), v in table.items():
        print(f"{t:55s} {s:4s} {v}")
    print("wrote", out)


if __name__ == "__main__":
    main()
