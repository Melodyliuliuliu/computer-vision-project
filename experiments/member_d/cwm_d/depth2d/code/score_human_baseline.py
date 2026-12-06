"""Score the depth2d human baseline (DESIGN §7 / §8; written 2026-12-05, before any answer exists).

Pre-registered (DESIGN §7): raters look at each first frame and answer "when A is pushed, will B be hit?". In a cell
where pooled human accuracy is < 90%, the single frame does not carry enough depth information, and that cell cannot be
used to call a model's answer wrong. DESIGN §8 lists "human accuracy >= 90%" among the validity conditions of H2D.
The kit's question 1 ("at the moment A starts moving, will B be hit by A?") is that question, so it is the primary
score here. Questions 2 (hit eventually) and 3 (B in front / behind / same depth) are reported as secondary.

Input: the kit (human_baseline/: images/, answer_sheet_template.csv, KEY_do_not_show_raters.csv) and one filled
answer sheet per rater (copies of the template; the `rater` column can hold any id). Answers are normalised
(yes / y / 是 / 会 ; no / n / 否 / 不会 ; front / 前 ; behind / back / 后 ; same / 差不多 / 一样); anything else is
invalid and counts as wrong (reported).

Usage (from force-physics-research):
  python -I cwm_d/depth2d/code/score_human_baseline.py --answers path/to/rater1.csv path/to/rater2.csv path/to/rater3.csv
Writes RESULTS_HUMAN.md and human_rows.csv into --out (default cwm_d/depth2d/results/<today MMDD>/human_baseline/).
"""
import argparse, collections, csv, datetime, math
from pathlib import Path

KIT = Path("cwm_d/depth2d/results/1203/human_baseline")
YES = {"yes", "y", "是", "会", "1", "true"}
NO = {"no", "n", "否", "不会", "0", "false"}
DEPTH = {"front": "front", "前": "front", "前面": "front", "behind": "behind", "back": "behind", "后": "behind", "后面": "behind",
         "same": "same", "差不多": "same", "一样": "same", "差不多远": "same"}
CELLS = ("S0", "T0", "CH", "B15", "B40", "F15", "F25", "O40", "FAR")
Q = (("hit_now", "B_hit_now (yes/no)", "推的一瞬间 B 被撞到"), ("hit_eventually", "B_hit_eventually (yes/no)", "A 倒下后 B 被碰到"),
     ("depth", "B_in_front_of_A_or_behind (front/behind/same)", "B 在 A 前、后或差不多远"))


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
            problems.append(f"{path.name}（{rater}）：题号不全或有多余，缺 {sorted(set(key) - seen)}，多 {sorted(seen - set(key))}")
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

    L = ["# depth2d 人工基线：评分结果", "",
         f"由 `cwm_d/depth2d/code/score_human_baseline.py` 生成（判据写定于 DESIGN §7、§8；评分脚本写于 2026-12-05，早于任何答卷）。"
         f"评分者 {len(raters)} 人：{', '.join(raters)}；答卷 {len(rows)} 条。", ""]
    if problems:
        L += ["**答卷问题**：", ""] + [f"- {p}" for p in problems] + [""]
    inv = {q: sum(r[f"invalid_{q}"] for r in rows) for q, _, _ in Q}
    L += [f"无法识别的回答（算错）：" + "，".join(f"{lab} {inv[q]}" for q, _, lab in Q) + "。", "",
          "## 1. 预注册判据：每个条件的人工正确率（问题 1：推的一瞬间 B 会被撞到吗）", "",
          "| 条件 | 正确 | 正确率（95% Wilson） | ≥ 90%？ | 问题 2 正确 | 问题 3（前后）正确 |", "|---|---|---|---|---|---|"]
    usable = {}
    for cell in CELLS:
        X = [r for r in rows if r["cell"] == cell]
        if not X:
            continue
        k, n = sum(r["ok_hit_now"] for r in X), len(X)
        lo, hi = wilson(k, n)
        usable[cell] = k / n >= 0.9
        L.append(f"| {cell} | {k}/{n} | {k / n:.0%}（{lo:.0%}–{hi:.0%}） | {'是' if usable[cell] else '**否**'} | "
                 f"{sum(r['ok_hit_eventually'] for r in X)}/{n} | {sum(r['ok_depth'] for r in X)}/{n} |")
    bad = [c for c, u in usable.items() if not u]
    L += ["", "**判定**：" + ("所有条件的人工正确率都 ≥ 90%，人工基线这一有效性条件满足。结论一可以去掉\"暂定\""
                              "（另一项有效性问题，即背景对照的 1/54 误报，仍照原样报告）。" if not bad else
                              f"{'、'.join(bad)} 的人工正确率 < 90%：按预注册，这些条件不能用来判定模型对错，"
                              "结论一要去掉这些条件后重述。"), "",
          "## 2. 每位评分者", "", "| 评分者 | 问题 1 | 问题 2 | 问题 3 | 平均把握（1–3） |", "|---|---|---|---|---|"]
    for rt in raters:
        X = [r for r in rows if r["rater"] == rt]
        confs = [int(r["confidence"]) for r in X if r["confidence"] in ("1", "2", "3")]
        L.append(f"| {rt} | " + " | ".join(f"{sum(r[f'ok_{q}'] for r in X)}/{len(X)}" for q, _, _ in Q)
                 + (f" | {sum(confs) / len(confs):.2f} |" if confs else " | — |"))
    if len(raters) >= 2:
        L += ["", "## 3. 评分者一致性（Fleiss' kappa，描述性）", ""]
        for q, _, lab in Q:
            table = []
            for c in sorted(key):
                X = [r for r in rows if r["code"] == c]
                if len(X) == len(raters):
                    table.append(collections.Counter(str(r[f"ans_{q}"]) for r in X))
            L.append(f"- {lab}：κ = {fleiss_kappa(table):.2f}（{len(table)} 张图）")
    (args.out / "RESULTS_HUMAN.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
