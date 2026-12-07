"""DESIGN §23 (D_DELIVERY_PLAN.md P2-2): analysis of §12's 13 blocked items continued from 4096 to 8192 thinking
tokens (continue_think.py), paired with §12 itself. Scoring is analyze_angle.score (straight-line disc model, margin 0,
the same parsing rule: no answer after </think> counts as a parse failure).

Usage (from force-physics-research):
  python -I vlm_qa/code/angle_budget.py            -> results/1207/angle_budget/
  python -I vlm_qa/code/angle_budget.py --selftest -> §12's own output used as the 8192 run; must give
                                                                         §12's numbers and 0 discordant pairs
"""
import argparse, csv, json, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_angle import TOLS, mcnemar, score, wilcoxon_exact, wilson  # noqa: E402


def load(args, path, items, man):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        if r["item_id"] not in items:
            continue
        it = items[r["item_id"]]
        v = man[(it["base_id"], it["variant"])]
        orc = json.loads((args.a_package / v["oracle_json"]).read_text())
        goal = float(next(csv.DictReader(open(args.a_package / v["input_csv"])))["target_indirect_force_angle"])
        rows[r["item_id"]] = dict(score("thinking", r, it, orc, goal), raw=r)
    return rows


def verdict(k):
    if k >= 9:
        return "with the budget doubled, reasoning makes up for execution"
    if k <= 3:
        return "with the budget doubled, reasoning still does not make up for execution"
    return "partial"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-package", type=Path, default=Path("A_scene_handoff_named"))
    ap.add_argument("--items", type=Path, default=Path("vlm_qa/items/angle_items.jsonl"))
    ap.add_argument("--r4096", type=Path, default=Path("vlm_qa/results/1204/qwen3.5-4b/raw_s1_angle_think4096.jsonl"))
    ap.add_argument("--r8192", type=Path, default=Path("vlm_qa/results/1207/qwen3.5-4b/raw_s1_angle_think8192.jsonl"))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("vlm_qa/results/1207/angle_budget"))
    args = ap.parse_args()
    items = {it["item_id"]: it for it in (json.loads(l) for l in open(args.items)) if it["variant"] == "blocked"}
    assert len(items) == 13
    man = {(v["base_id"], v["variant"]): v for v in json.loads((args.a_package / "data/manifest_blender.json").read_text())["variants"]}
    out = args.out.with_name(args.out.name + "_selftest") if args.selftest else args.out
    out.mkdir(parents=True, exist_ok=True)
    A = load(args, args.r4096, items, man)
    B = load(args, args.r4096 if args.selftest else args.r8192, items, man)
    ids = [i for i in items if i in A]
    assert len(ids) == 13
    done = [i for i in ids if i in B]
    rows = []
    for i in ids:
        a, b = A[i], B.get(i)
        row = dict(item_id=i, base_id=items[i]["base_id"])
        for tag, x in (("4096", a), ("8192", b)):
            if x is None:
                continue
            raw = x["raw"]
            row.update({f"choice_{tag}": x["chosen_role"], f"legal_{tag}": x["legal"], f"angle_{tag}": x["angle_deg"],
                        f"parse_ok_{tag}": x["parse_ok"], f"hit_first_{tag}": x["hit_first"],
                        f"err_centre_{tag}": x.get("angle_err_centre_deg", ""), f"forced_{tag}": raw.get("forced") or "",
                        f"n_think_{tag}": raw.get("n_think"), f"n_gen_{tag}": raw.get("n_gen"),
                        **{f"success_T{T}_{tag}": x[f"success_T{T}"] for T in TOLS}})
        if b is not None:
            row.update(prefix_tokens=b["raw"].get("prefix_tokens", ""), prefix_roundtrip=b["raw"].get("prefix_roundtrip", ""),
                       carried=b["raw"].get("carried", ""), n_cont=b["raw"].get("n_cont", ""))
        rows.append(row)
    with open(out / "angle_budget_rows.csv", "w", newline="") as f:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    D = [r for r in rows if "choice_8192" in r]
    n = len(D)
    k8 = sum(r["success_T30_8192"] for r in D)
    k4 = sum(r["success_T30_4096"] for r in D)
    b10 = sum(r["success_T30_8192"] and not r["success_T30_4096"] for r in D)
    b01 = sum(r["success_T30_4096"] and not r["success_T30_8192"] for r in D)
    forced8 = sum(r["forced_8192"] == "insert_stop" for r in D)
    unparsed8 = sum(not r["parse_ok_8192"] for r in D)
    notes = []
    if forced8 > n / 2:
        notes.append(f"8192 tokens are still not enough for the reasoning to finish ({forced8}/{n} items were forced to stop again)")
    if unparsed8 > 3:
        notes.append(f"format problem ({unparsed8} parse failures)")
    lo, hi = wilson(k8, n) if n else (float("nan"), float("nan"))
    md = ["# §12's blocked items with the thinking budget raised from 4096 to 8192 (DESIGN §23, checklist P2-2): results", "",
          "- Generated by `code/angle_budget.py`" + (" (self-test: the 8192 side is §12's own output)" if args.selftest else "") +
          "; per item: `angle_budget_rows.csv`. Decision rules fixed before the run (DESIGN §23).",
          f"- Completed {n}/13 items; length of the continued prefix after re-tokenisation: {sorted({r.get('prefix_tokens') for r in D}, key=str)}, "
          f"decodes back to the original text word for word {sum(r.get('prefix_roundtrip') is True for r in D)}/{n}; items carried over unchanged from §12's output: {sum(r.get('carried') is True for r in D)}.",
          f"- At 8192: forced to stop again {forced8}/{n}, reasoning ended by itself within the budget {sum(r['forced_8192'] != 'insert_stop' for r in D)}/{n}; parse failures {unparsed8}/{n}.", "",
          "## 1. Primary metric: blocked execution success (T = 30°)", "",
          f"- 8192: **{k8}/{n}** (Wilson 95% {lo:.2f}–{hi:.2f}); 4096 (§12: the same items, the first 4096 tokens of the same reasoning): {k4}/{n}.",
          f"- Paired: only 8192 succeeded in {b10} items, only 4096 in {b01}, exact McNemar p = {mcnemar(b10, b01):.3g}.",
          f"- **Pre-registered verdict: {verdict(k8)}**" + (f" (note: {'; '.join(notes)})" if notes else "") +
          " (rules as in §12: ≥ 9/13 makes up; ≤ 3/13 does not; otherwise partial).", "",
          "## 2. Secondary metrics", ""]
    c8, c4 = sum(r["legal_8192"] for r in D), sum(r["legal_4096"] for r in D)
    cb, cc = sum(r["legal_8192"] and not r["legal_4096"] for r in D), sum(r["legal_4096"] and not r["legal_8192"] for r in D)
    md.append(f"1. Chooses the alternate ball: 8192 {c8}/{n}, 4096 {c4}/{n} (only 8192 right {cb}, only 4096 right {cc}, p = {mcnemar(cb, cc):.3g}); §11 (8 directions) is 12/13.")
    md.append(f"2. Hits the red ball first: 8192 {sum(r['hit_first_8192'] for r in D)}/{n}, 4096 {sum(r['hit_first_4096'] for r in D)}/{n}; "
              + "; ".join(f"T = {T}°: 8192 {sum(r[f'success_T{T}_8192'] for r in D)}/{n}, 4096 {sum(r[f'success_T{T}_4096'] for r in D)}/{n}" for T in TOLS) + ".")
    e8 = [r["err_centre_8192"] for r in D if r["err_centre_8192"] != ""]
    e4 = [r["err_centre_4096"] for r in D if r["err_centre_4096"] != ""]
    both = [(r["err_centre_8192"], r["err_centre_4096"]) for r in D if r["err_centre_8192"] != "" and r["err_centre_4096"] != ""]
    q = lambda xs: f"{statistics.median(xs):.1f}° (quartiles {statistics.quantiles(xs, n=4)[0]:.1f}–{statistics.quantiles(xs, n=4)[2]:.1f}°, n = {len(xs)})" if len(xs) >= 2 else "—"  # noqa: E731
    pw = wilcoxon_exact([x for x, _ in both], [y for _, y in both]) if len(both) >= 2 else float("nan")
    md.append(f"3. Angle error (difference from \"the chosen ball aimed straight at the red ball's centre\"): 8192 {q(e8)}; 4096 {q(e4)}; paired over the {len(both)} items parsed on both sides, Wilcoxon p = {pw:.3g}.")
    t8 = [r["n_think_8192"] for r in D if r["n_think_8192"] is not None]
    md.append(f"4. Reasoning length (position of `</think>`, tokens): median at 8192 {statistics.median(t8) if t8 else float('nan'):.0f}.")
    md += ["", "## 3. Per item", "", "| Family | 4096: choice / angle / execution | 8192: choice / angle / execution | 8192 forced to stop again | 8192 reasoning length |", "|---|---|---|---|---|"]
    for r in D:
        f4 = f"{r['choice_4096'] or '—'} / {r['angle_4096'] if r['angle_4096'] != '' else '—'} / {'✓' if r['success_T30_4096'] else '✗'}"
        f8 = f"{r['choice_8192'] or '—'} / {r['angle_8192'] if r['angle_8192'] != '' else '—'} / {'✓' if r['success_T30_8192'] else '✗'}"
        md.append(f"| {r['base_id']} | {f4} | {f8} | {'yes' if r['forced_8192'] == 'insert_stop' else 'no'} | {r['n_think_8192']} |")
    (out / "RESULTS_ANGLE_BUDGET.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    if args.selftest:
        ok = b10 == 0 and b01 == 0 and cb == 0 and cc == 0
        print("selftest", "ok" if ok else "FAILED")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
