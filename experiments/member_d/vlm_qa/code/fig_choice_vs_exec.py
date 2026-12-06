"""Figure: Qwen3.5-4B on the 13 blocked families, "picks the unblocked ball" vs "the push succeeds" for every planner
setting run in this study (§2.3 / §11 / §12 / §13 / §14, and §15 c4 with --vocab-rows). Descriptive summary; every number
comes from files written by the pre-registered analyses (and the §13 oracle ceiling, which uses no model output). The
hollow diamonds are the same boxes with oracle identities: post hoc for §13 (detect_posthoc.py), pre-registered for §14
(detect_neutral.py) and §15 (detect_vocab.py).

Success = the chosen ball, pushed straight at the planned angle (straight-line disc model, margin 0), touches the red
ball first and the red ball leaves within 30 deg of the goal (the §12 / §13 definition). 8-way answers are pushed at
their compass angle (right = 0, up-right = 45, ...).

Usage (from force-physics-research):
  python -I vlm_qa/code/fig_choice_vs_exec.py --out vlm_qa/results/1204/blocked_choice_vs_exec.png
  (with §15: add --vocab-rows .../detect_vocab_rows.csv --vocab-audit .../detect_vocab_audit.csv)
"""
import argparse, csv, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_angle import wilson  # noqa: E402
from detect_plan import load_scene, oracle_rows  # noqa: E402
from make_fp_handoff import COMPASS, ang_diff, straight_push  # noqa: E402

CHOICE, EXEC = "#0072B2", "#D55E00"   # Okabe-Ito blue / vermillion, the first two of analyze_vlm.MODEL_COLORS


def exec_ok(orc, goal, role, ang):
    if role not in ("primary", "alternate") or ang is None:
        return False
    fc, td = straight_push(orc["objects"], orc["obstacles"], role, ang)
    return fc == "target" and td is not None and ang_diff(td, goal) <= 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-package", type=Path, default=Path("A_scene_handoff_named"))
    ap.add_argument("--items", type=Path, default=Path("vlm_qa/items"))
    ap.add_argument("--summary", type=Path, default=Path("vlm_qa/handoff_1204_fp/vlm_actions_summary.csv"))
    ap.add_argument("--angle-rows", type=Path, default=Path("vlm_qa/results/1204/angle/angle_rows.csv"))
    ap.add_argument("--detect-rows", type=Path, default=Path("vlm_qa/results/1204/detect/detect_rows.csv"))
    ap.add_argument("--posthoc-rows", type=Path, default=Path("vlm_qa/results/1204/detect/posthoc_detect_rows.csv"),
                    help="post-hoc §13 diagnostic (same boxes, oracle identities); drawn as a hollow marker, labelled post hoc")
    ap.add_argument("--neutral-rows", type=Path, default=Path("vlm_qa/results/1205/detect_neutral/detect_neutral_rows.csv"),
                    help="DESIGN §14 (neutral detection prompt); the row is added when the file exists")
    ap.add_argument("--neutral-audit", type=Path, default=Path("vlm_qa/results/1205/detect_neutral/detect_neutral_audit.csv"),
                    help="DESIGN §14 label audit; its oracle-identity bound (pre-registered) is the hollow marker of the §14 row")
    ap.add_argument("--vocab-rows", type=Path, default=None,
                    help="DESIGN §15 rows (detect_vocab_rows.csv); adds the c4 row (closed colour vocabulary, exact words). "
                         "Off by default so that the §14 command reproduces the 7-row figure")
    ap.add_argument("--vocab-audit", type=Path, default=None, help="DESIGN §15 audit; its c4 oracle-identity bound is the hollow marker")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    man = {(v["base_id"], v["variant"]): v for v in json.loads((args.a_package / "data/manifest_blender.json").read_text())["variants"]}
    detect_items = [json.loads(l) for l in open(args.items / "detect_items.jsonl")]
    blocked = [it for it in detect_items if it["variant"] == "blocked"]

    rows = []   # (label, n_choice, n_exec, n, ceiling_exec or None)
    summ = {r["base_id"]: r for r in csv.DictReader(open(args.summary)) if r["variant"] == "blocked"}
    for label, role_key, dir_key in (("No thinking, 8 directions (§2.3)", "nothink_greedy_role", "nothink_greedy_direction"),
                                     ("Thinking, 8 directions (§11)", "chosen_role", "direction_word")):
        ch = ex = 0
        for it in blocked:
            r = summ[it["base_id"]]
            orc, goal = load_scene(args.a_package, man, it)
            role, d = r[role_key], r[dir_key]
            ch += role == "alternate"
            ex += exec_ok(orc, goal, role, COMPASS.index(d) * 45.0 if d in COMPASS else None)
        rows.append((label, ch, ex, len(blocked), None))
    ang = [r for r in csv.DictReader(open(args.angle_rows)) if r["variant"] == "blocked"]
    for label, run in (("No thinking, numeric angle (§12 control)", "direct"), ("Thinking, numeric angle (§12)", "thinking")):
        R = [r for r in ang if r["run"] == run]
        rows.append((label, sum(r["chosen_role"] == "alternate" for r in R), sum(r["success_T30"] == "True" for r in R), len(R), None))
    orows = oracle_rows(args.a_package, man, blocked)
    det = [r for r in csv.DictReader(open(args.detect_rows)) if r["variant"] == "blocked" and r["frame"] == "k"]
    L13C, L13, L14 = ("4B detects (prompt lists objects); code aims at the centre (§13)",
                      "4B detects (prompt lists objects); code plans (§13)", "4B detects (neutral prompt); code maps its colour words, plans (§14)")
    for label, planner in ((L13C, "centre"), (L13, "scan")):
        R = [r for r in det if r["planner"] == planner]
        ceil = sum(r["success_T30"] for r in orows if r["planner"] == planner)
        rows.append((label, sum(r["role"] == "alternate" for r in R), sum(r["success_T30"] == "True" for r in R), len(R), ceil))
    scan_ceil = sum(r["success_T30"] for r in orows if r["planner"] == "scan")
    if args.neutral_rows.exists():
        R = [r for r in csv.DictReader(open(args.neutral_rows)) if r["source"] == "s14" and r["rule"] == "r14"
             and r["planner"] == "scan" and r["variant"] == "blocked"]
        rows.append((L14, sum(r["role"] == "alternate" for r in R), sum(r["success_T30"] == "True" for r in R), len(R), scan_ceil))
    L15 = "4B detects (prompt names the colours); code plans, no word map (§15)"
    if args.vocab_rows is not None:
        R = [r for r in csv.DictReader(open(args.vocab_rows)) if r["source"] == "c4" and r["rule"] == "r15"
             and r["planner"] == "scan" and r["variant"] == "blocked"]
        rows.append((L15, sum(r["role"] == "alternate" for r in R), sum(r["success_T30"] == "True" for r in R), len(R), scan_ceil))

    hollow = {}   # label -> successes of the same boxes with oracle identities
    if args.vocab_rows is not None and args.vocab_audit is not None:
        P = [r for r in csv.DictReader(open(args.vocab_audit)) if r["source"] == "c4" and r["rule"] == "r15" and r["variant"] == "blocked"]
        hollow[L15] = sum(r["oracle_id_success_T30"] == "True" for r in P)
    if args.posthoc_rows.exists():
        P = [r for r in csv.DictReader(open(args.posthoc_rows)) if r["variant"] == "blocked"]
        hollow[L13] = sum(r["oracle_id_success_T30"] == "True" for r in P)
    if args.neutral_rows.exists() and args.neutral_audit.exists():
        P = [r for r in csv.DictReader(open(args.neutral_audit)) if r["source"] == "s14" and r["variant"] == "blocked"]
        hollow[L14] = sum(r["oracle_id_success_T30"] == "True" for r in P)
    fig, ax = plt.subplots(figsize=(8.6 if len(rows) <= 7 else 9.4, 0.62 * len(rows) + 0.9))   # 7 rows: the §14 figure as drawn
    ys = list(range(len(rows)))[::-1]
    for y, (label, ch, ex, n, ceil) in zip(ys, rows):
        for k, col, dy, mk in ((ch, CHOICE, 0.13, "o"), (ex, EXEC, -0.13, "D")):
            lo, hi = wilson(k, n)
            ax.hlines(y + dy, lo, hi, color=col, lw=1.6, alpha=0.9)
            ax.plot(k / n, y + dy, mk, ms=7, color=col, mec="white", mew=1.2, zorder=3)
            tx = min(hi, 1.0) + 0.015
            if mk == "D" and ceil is not None and abs(ceil / n - tx) < 0.04:
                tx = ceil / n + 0.03                     # keep the count clear of the ceiling tick
            ax.text(tx, y + dy, f"{k}/{n}", va="center", ha="left", fontsize=8, color="0.25")
        if ceil is not None:
            ax.plot(ceil / n, y - 0.13, "|", ms=13, mew=2, color="0.35", zorder=2)
        if label in hollow and hollow[label] != ex:     # equal to the result: nothing to add (said in the caption)
            hv = hollow[label]
            ax.plot(hv / n, y - 0.13, "D", ms=7, mfc="white", mec=EXEC, mew=1.6, zorder=3)
            ax.text(hv / n + 0.02, y - 0.13, f"{hv}/{n}", ha="left", va="center", fontsize=8, color="0.25")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.axhline(ys[3] - 0.5, color="0.75", lw=0.8)
    ax.text(1.17, (ys[0] + ys[3]) / 2, "4B plans\nin language", ha="center", va="center", fontsize=8, color="0.35")
    ax.text(1.17, (ys[4] + ys[-1]) / 2, "4B perceives,\ncode plans", ha="center", va="center", fontsize=8, color="0.35")
    ax.set_xlim(-0.02, 1.24)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("share of the 13 blocked scene families (95% Wilson interval)", fontsize=9)
    ax.grid(axis="x", color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.plot([], [], "o", color=CHOICE, ms=7, label="picks the unblocked ball")
    ax.plot([], [], "D", color=EXEC, ms=7, label="push succeeds (red ball hit first, leaves within 30° of the goal)")
    ax.plot([], [], "|", ms=10, mew=2, color="0.35", label="push success with the true positions (same code)")
    if any(hollow[lb] != ex for lb, _, ex, _, _ in rows if lb in hollow):
        ax.plot([], [], "D", ms=7, mfc="white", mec=EXEC, mew=1.6, label="the 4B's own boxes with correct identities (upper bound)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=1, fontsize=8, frameon=False)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    for r in rows:
        print(r)
    print("correct-identity bounds:", hollow)


if __name__ == "__main__":
    main()
