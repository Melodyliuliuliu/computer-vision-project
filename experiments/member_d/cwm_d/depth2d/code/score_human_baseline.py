"""Score the depth2d human baseline (DESIGN §7 / §8; written 2026-12-05, before any answer exists).

Pre-registered (DESIGN §7): raters look at each first frame and answer "when A is pushed, will B be hit?". In a cell
where pooled human accuracy is < 90%, the single frame does not carry enough depth information, and that cell cannot be
used to call a model's answer wrong. DESIGN §8 lists "human accuracy >= 90%" among the validity conditions of H2D.
The kit's question 1 ("at the moment A starts moving, will B be hit by A?") is that question, so it is the primary
score here. Questions 2 (hit eventually) and 3 (B in front / behind / same depth) are reported as secondary.

Input: the kit (human_baseline/: images/, answer_sheet_template.csv, KEY_do_not_show_raters.csv) and one filled
answer sheet per rater (copies of the template; the `rater` column can hold any id). Answers are normalised
(yes / y or the Chinese words for yes ; no / n or the Chinese words for no ; front / behind / back / same or their Chinese equivalents); anything else is
invalid and counts as wrong (reported).

Usage (from force-physics-research):
  python -I cwm_d/depth2d/code/score_human_baseline.py --answers path/to/rater1.csv path/to/rater2.csv path/to/rater3.csv
Writes RESULTS_HUMAN.md and human_rows.csv into --out (default cwm_d/depth2d/results/<today MMDD>/human_baseline/).
"""
import argparse, collections, csv, datetime, math
from pathlib import Path

KIT = Path("cwm_d/depth2d/results/1203/human_baseline")
YES = {"yes", "y", "\u662f", "\u4f1a", "1", "true"}
NO = {"no", "n", "\u5426", "\u4e0d\u4f1a", "0", "false"}
DEPTH = {"front": "front", "\u524d": "front", "\u524d\u9762": "front", "behind": "behind", "back": "behind", "\u540e": "behind", "\u540e\u9762": "behind",
         "same": "same", "\u5dee\u4e0d\u591a": "same", "\u4e00\u6837": "same", "\u5dee\u4e0d\u591a\u8fdc": "same"}
CELLS = ("S0", "T0", "CH", "B15", "B40", "F15", "F25", "O40", "FAR")
Q = (("hit_now", "B_hit_now (yes/no)", "B hit at the moment of the push"), ("hit_eventually", "B_hit_eventually (yes/no)", "B touched after A falls"),
     ("depth", "B_in_front_of_A_or_behind (front/behind/same)", "B in front of A, behind it, or about as far"))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def norm(q, s):
    s = (s or "").strip().lower()
    if q == "depth":
        return DEPTH.get(s)
    return True if s in YES else False if s in NO else None


def fleiss_kappa(table):
    """table: list of per-item category counts (same number of raters per item)."""
    n = sum(table[0].values())
    N = len(table)
    if N == 0 or n < 2:
        return float("nan")
    cats = {c for t in table for c in t}
    p = {c: sum(t.get(c, 0) for t in table) / (N * n) for c in cats}
    P = [(sum(v * v for v in t.values()) - n) / (n * (n - 1)) for t in table]
    Pbar, Pe = sum(P) / N, sum(v * v for v in p.values())
    return float("nan") if Pe == 1 else (Pbar - Pe) / (1 - Pe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", type=Path, default=KIT)
    ap.add_argument("--answers", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path(f"cwm_d/depth2d/results/{datetime.date.today():%m%d}/human_baseline"))
    args = ap.parse_args()
    key = {r["code"]: r for r in csv.DictReader(open(args.kit / "KEY_do_not_show_raters.csv"))}
    truth = {c: dict(hit_now=r["truth_hit_now"] == "True", hit_eventually=r["truth_hit_eventually"] == "True",
                     depth=r["truth_depth"]) for c, r in key.items()}
    rows, problems = [], []
    for i, path in enumerate(args.answers):
        sheet = list(csv.DictReader(open(path, encoding="utf-8-sig")))
        rater = next((r["rater"].strip() for r in sheet if (r.get("rater") or "").strip()), f"rater{i + 1}")
        seen = {r["code"].strip() for r in sheet}
        if seen != set(key):
            problems.append(f"{path.name} ({rater}): item numbers incomplete or extra, missing {sorted(set(key) - seen)}, extra {sorted(seen - set(key))}")
        for r in sheet:
            c = r["code"].strip()
            if c not in key:
                continue
            ans = {q: norm(q, r.get(col)) for q, col, _ in Q}
            conf = (r.get("confidence (1-3)") or "").strip()
            rows.append(dict(rater=rater, code=c, cell=key[c]["cell"], B=key[c]["B"], **{f"ans_{q}": ans[q] for q, _, _ in Q},
                             **{f"ok_{q}": ans[q] is not None and ans[q] == truth[c][q] for q, _, _ in Q},
                             **{f"invalid_{q}": ans[q] is None for q, _, _ in Q}, confidence=conf))
    raters = sorted({r["rater"] for r in rows})
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "human_rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    L = ["# depth2d human baseline: scoring results", "",
         f"Generated by `cwm_d/depth2d/code/score_human_baseline.py` (criteria fixed in DESIGN §7 and §8; the scoring script was written on 2026-12-05, before any answer sheet). "
         f"Raters: {len(raters)} ({', '.join(raters)}); answer rows: {len(rows)}.", ""]
    if problems:
        L += ["**Problems with the answer sheets**:", ""] + [f"- {p}" for p in problems] + [""]
    inv = {q: sum(r[f"invalid_{q}"] for r in rows) for q, _, _ in Q}
    L += [f"Unrecognised answers (counted as wrong): " + ", ".join(f"{lab} {inv[q]}" for q, _, lab in Q) + ".", "",
          "## 1. Pre-registered criterion: human accuracy per condition (question 1: will B be hit at the moment of the push?)", "",
          "| Condition | Correct | Accuracy (95% Wilson) | ≥ 90%? | Question 2 correct | Question 3 (front/behind) correct |", "|---|---|---|---|---|---|"]
    usable = {}
    for cell in CELLS:
        X = [r for r in rows if r["cell"] == cell]
        if not X:
            continue
        k, n = sum(r["ok_hit_now"] for r in X), len(X)
        lo, hi = wilson(k, n)
        usable[cell] = k / n >= 0.9
        L.append(f"| {cell} | {k}/{n} | {k / n:.0%} ({lo:.0%}–{hi:.0%}) | {'yes' if usable[cell] else '**no**'} | "
                 f"{sum(r['ok_hit_eventually'] for r in X)}/{n} | {sum(r['ok_depth'] for r in X)}/{n} |")
    bad = [c for c, u in usable.items() if not u]
    L += ["", "**Verdict**: " + ("Human accuracy is ≥ 90% in every condition, so the human-baseline validity condition is met. Conclusion 1 can drop \"provisional\" "
                              "(the other validity issue, the 1/54 false positive on the background control, is still reported as is)." if not bad else
                              f"Human accuracy is < 90% for {', '.join(bad)}: as pre-registered, these conditions cannot be used to judge whether the model is right, "
                              "and conclusion 1 must be restated without them."), "",
          "## 2. Per rater", "", "| Rater | Question 1 | Question 2 | Question 3 | Mean confidence (1–3) |", "|---|---|---|---|---|"]
    for rt in raters:
        X = [r for r in rows if r["rater"] == rt]
        confs = [int(r["confidence"]) for r in X if r["confidence"] in ("1", "2", "3")]
        L.append(f"| {rt} | " + " | ".join(f"{sum(r[f'ok_{q}'] for r in X)}/{len(X)}" for q, _, _ in Q)
                 + (f" | {sum(confs) / len(confs):.2f} |" if confs else " | — |"))
    if len(raters) >= 2:
        L += ["", "## 3. Inter-rater agreement (Fleiss' kappa, descriptive)", ""]
        for q, _, lab in Q:
            table = []
            for c in sorted(key):
                X = [r for r in rows if r["code"] == c]
                if len(X) == len(raters):
                    table.append(collections.Counter(str(r[f"ans_{q}"]) for r in X))
            L.append(f"- {lab}: κ = {fleiss_kappa(table):.2f} ({len(table)} images)")
    (args.out / "RESULTS_HUMAN.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
