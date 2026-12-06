"""Figure: the four detection prompts run on both Qwen3.5-4B and Qwen3.5-0.8B (DESIGN §16), 13 blocked families.
Same panels as fig_prompt_labels.py; in every row the 4B is the filled marker (upper) and the 0.8B the hollow marker
(lower), so model identity is carried by fill and position, not by colour. Every number comes from
`detect_xmodel.py analyze` (pre-registered metrics).

Usage (from force-physics-research):
  python -I vlm_qa/code/fig_prompt_labels_xmodel.py
"""
import argparse, csv, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_angle import wilson  # noqa: E402
from fig_prompt_labels import EXEC, LABEL, PANELS  # noqa: E402

PROMPTS = [("s13", "Lists the objects (§13)"),
           ("o3", "Red, cyan, orange; other colours allowed (§15 o3)"),
           ("c4", "Only red, cyan, orange, gray (§15 c4)"),
           ("s14", "No objects, no colour words (§14)")]
MODELS = [("4b", "Qwen3.5-4B", 0.15, True), ("0.8b", "Qwen3.5-0.8B", -0.15, False)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("vlm_qa/results/1205/detect_xmodel"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    audit = [r for r in csv.DictReader(open(args.dir / "detect_xmodel_audit.csv")) if r["variant"] == "blocked"]
    rows = [r for r in csv.DictReader(open(args.dir / "detect_xmodel_rows.csv")) if r["variant"] == "blocked" and r["planner"] == "scan"]
    fig, axes = plt.subplots(1, len(PANELS), figsize=(11.2, 3.4), sharey=True)
    ys = list(range(len(PROMPTS)))[::-1]
    for ax, (title, kind, rule, key, col, mk) in zip(axes, PANELS):
        data = audit if kind == "audit" else rows
        for y, (src, _) in zip(ys, PROMPTS):
            for model, _, dy, filled in MODELS:
                X = [r for r in data if r["model"] == model and r["source"] == src and r["rule"] == rule]
                k, n = sum(r[key] == "True" for r in X), len(X)
                assert n == 13, (model, src, rule, key, n)
                lo, hi = wilson(k, n)
                ax.hlines(y + dy, lo, hi, color=col, lw=1.4, alpha=0.9)
                ax.plot(k / n, y + dy, mk, ms=6.5, mfc=col if filled else "white", mec=col if not filled else "white",
                        mew=1.4 if not filled else 1.0, color=col, zorder=3)
                ax.text(min(hi, 1.0) + 0.05, y + dy, f"{k}/{n}", va="center", ha="left", fontsize=7.5, color="0.25")
        ax.set_title(title, fontsize=9)
        ax.set_xlim(-0.04, 1.36)
        ax.set_ylim(-0.5, len(PROMPTS) - 0.5)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["0", "50%", "100%"], fontsize=8)
        ax.grid(axis="x", color="0.9", lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([p[1] for p in PROMPTS], fontsize=9)
    for model, name, _, filled in MODELS:
        axes[0].plot([], [], "o", ms=6.5, mfc="0.35" if filled else "white", mec="0.35", mew=1.4, label=f"{name} ({'filled, upper' if filled else 'hollow, lower'})")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.6, 1.0))
    fig.supxlabel("share of the 13 blocked scene families (95% Wilson interval)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = args.out or args.dir / "prompt_labels_xmodel.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
