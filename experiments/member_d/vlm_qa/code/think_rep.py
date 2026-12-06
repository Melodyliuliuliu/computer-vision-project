"""DESIGN §18 (delivery checklist P1-1): replicate §11 with another sampling seed. Pre-registered analysis, written
before the run.

The new seed is scored exactly as analyze_vlm.think_section scores §11: the first JSON after </think>; an answer with
no </think> or no parse counts as wrong. Then the §18 verdict (same thresholds as §11, applied to the new seed) and
the pre-registered secondary metrics:
  1. both seeds pooled (Wilson 95%), blocked and irrelevant, and the pooled specificity;
  2. per-family agreement between the seeds; blocked families that pick the alternate under both seeds;
  3. seed against seed (blocked, paired by family, exact McNemar);
  4. new seed against no-thinking greedy (same items; blocked object-legal and action-legal, exact McNemar);
  5. direction and action legality (45 degrees), descriptive;
  6. forcing, natural reasoning length, time per item;
  7. strict keyword count (block / obstruct / in the way) in the reasoning.

Usage (from force-physics-research):
  python -I vlm_qa/code/think_rep.py
  python -I vlm_qa/code/think_rep.py --selftest
    (feeds §11's own outputs in as the "new seed"; must give §11's numbers and full agreement; writes to /tmp)
"""
import argparse, csv, statistics, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_vlm import OBSTRUCT, VSHORT, jl, mcnemar, s1_act, think_part, wilson  # noqa: E402

V2 = ("blocked", "irrelevant_blocker")


def score(s1_items, raw):
    """(base_id, variant) -> I-act scoring of one thinking run, plus run facts. Same rule as think_section."""
    byid = {it["item_id"]: it for it in s1_items}
    raw = [dict(r) for r in raw]
    for r in raw:
        if "</think>" not in r.get("text", ""):
            r["parsed"] = None
    facts = {(byid[r["item_id"]]["base_id"], byid[r["item_id"]]["variant"]): r for r in raw}
    out = {}
    for a in s1_act(s1_items, raw):
        r = facts[(a["base_id"], a["variant"])]
        out[(a["base_id"], a["variant"])] = dict(a, item_id=r["item_id"], seed=r.get("seed"), forced=r.get("forced"),
                                                 n_think=r.get("n_think"), sec=r.get("sec"),
                                                 obstruct=bool(OBSTRUCT.search(think_part(r.get("text", "")))))
    return out


def verdict(kb, nb, ki, ni):
    pb, pi = kb / nb, ki / ni
    if pb >= 11 / 13 and pb - pi >= 0.3:
        return "复现"
    if pb <= 7 / 13:
        return "没有复现"
    return "部分复现"


def pct(k, n):
    p, lo, hi = wilson(k, n)
    return f"{k}/{n}（{100 * p:.0f}%，{100 * lo:.0f}–{100 * hi:.0f}%）"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, default=Path("vlm_qa/items"))
    ap.add_argument("--raw11", type=Path, default=Path("vlm_qa/results/1204/qwen3.5-4b/raw_s1_think4096.jsonl"))
    ap.add_argument("--raw18", type=Path, default=Path("vlm_qa/results/1205/qwen3.5-4b/raw_s1_think4096_s2.jsonl"))
    ap.add_argument("--raw0", type=Path, default=Path("vlm_qa/results/1204/qwen3.5-4b/raw_s1.jsonl"),
                    help="no-thinking greedy run (I-act items inside)")
    ap.add_argument("--out", type=Path, default=Path("vlm_qa/results/1205/think_rep"))
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        args.raw18, args.out = args.raw11, Path("/tmp/think_rep_selftest")
    s1_items = jl(args.items / "s1_items.jsonl") + jl(args.items / "vp_items.jsonl")
    think_ids = {r["item_id"] for r in jl(args.items / "think_items.jsonl")}
    A = score(s1_items, jl(args.raw11))
    Bn = score(s1_items, jl(args.raw18))
    G = {(a["base_id"], a["variant"]): a for a in s1_act(s1_items, jl(args.raw0)) if a["variant"] in V2}
    assert {a["item_id"] for a in A.values()} == think_ids, "§11 file does not match think_items.jsonl"
    # complete pairs only (DESIGN §18: a family counts when both its blocked and irrelevant items are done)
    fams = sorted({b for b, v in Bn if (b, "blocked") in Bn and (b, "irrelevant_blocker") in Bn})
    done = len(Bn)
    alt = lambda R, f, v: R[(f, v)]["role"] == "alternate"  # noqa: E731
    kA = {v: sum(alt(A, f, v) for f in fams) for v in V2}
    kB = {v: sum(alt(Bn, f, v) for f in fams) for v in V2}
    n = len(fams)
    L = ["# DESIGN §18 结果：§11 换一个随机种子（交付清单 P1-1）", "",
         f"由 `vlm_qa/code/think_rep.py` 生成；预注册见 `vlm_qa/DESIGN.md` §18。§11 的输出：`{args.raw11}`；新种子的输出：`{args.raw18}`。", ""]
    if args.selftest:
        L += ["**自检模式**：新种子一栏用的是 §11 自己的输出，应与 §11 完全相同。", ""]
    if n < 13:
        L += [f"**不完整**：新种子有 {done}/26 题，完整的族 {n}/13。以下只按完整的族计算，§11 也只取同样这些族。", ""]
    L += ["## 1. 主判据", "",
          "| 运行 | 种子 | blocked 选替代 | irrelevant 选替代 | 特异性 | blocked 动作合法（≤ 45°） | 被强制收尾 | 解析失败 | 平均每题（分钟） |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, R, sd in (("§11", A, "1204"), ("§18（新种子）", Bn, "1205" if not args.selftest else "1204（自检）")):
        X = [R[(f, v)] for f in fams for v in V2]
        L.append(f"| {name} | {sd} | {sum(alt(R, f, 'blocked') for f in fams)}/{n} | {sum(alt(R, f, 'irrelevant_blocker') for f in fams)}/{n} | "
                 f"{(sum(alt(R, f, 'blocked') for f in fams) - sum(alt(R, f, 'irrelevant_blocker') for f in fams)) / n:+.2f} | "
                 f"{sum(R[(f, 'blocked')]['act_legal'] for f in fams)}/{n} | {sum(x['forced'] == 'insert_stop' for x in X)}/{len(X)} | "
                 f"{sum(not x['parsed'] for x in X)}/{len(X)} | {statistics.mean(x['sec'] for x in X) / 60:.1f} |")
    v18 = verdict(kB["blocked"], n, kB["irrelevant_blocker"], n)
    L += ["", f"**预注册判定（§18）**：新种子 blocked 选替代 {kB['blocked']}/{n}，irrelevant {kB['irrelevant_blocker']}/{n}，"
              f"特异性 {(kB['blocked'] - kB['irrelevant_blocker']) / n:+.2f} → **{v18}**"
              "（判据：≥ 11/13 且特异性 ≥ 0.3 为复现；≤ 7/13 为没有复现；其余为部分复现）。"]
    XB = [Bn[(f, v)] for f in fams for v in V2]
    if sum(x["forced"] == "insert_stop" for x in XB) > len(XB) / 2:
        L.append(f"- **有效性**：超过一半的题（{sum(x['forced'] == 'insert_stop' for x in XB)}/{len(XB)}）到预算还没写完推理、"
                 "被强制收尾，照 §11 加注\"预算不足以让推理写完\"。")
    nat = [x["n_think"] for x in XB if x["forced"] is None and x["n_think"] is not None]
    L.append(f"- 新种子：推理在预算内自然写完 {len(nat)}/{len(XB)} 题（长度中位数 "
             f"{statistics.median(nat) if nat else float('nan'):.0f} token）；续写答案 {sum(x['forced'] == 'continue' for x in XB)} 题。")

    L += ["", "## 2. 次要指标（预注册）", ""]
    pb, pi = kA["blocked"] + kB["blocked"], kA["irrelevant_blocker"] + kB["irrelevant_blocker"]
    L.append(f"- （1）**两个种子合并**：blocked 选替代 {pct(pb, 2 * n)}；irrelevant 选替代 {pct(pi, 2 * n)}；合并特异性 {(pb - pi) / (2 * n):+.2f}。")
    agree = {v: sum(alt(A, f, v) == alt(Bn, f, v) for f in fams) for v in V2}
    both = sum(alt(A, f, "blocked") and alt(Bn, f, "blocked") for f in fams)
    L.append(f"- （2）**按族一致性**：blocked 两次选择相同 {agree['blocked']}/{n}，irrelevant {agree['irrelevant_blocker']}/{n}；"
             f"两次都选替代的 blocked 族 {both}/{n}。")
    b_, c_ = (sum(alt(Bn, f, "blocked") and not alt(A, f, "blocked") for f in fams),
              sum(alt(A, f, "blocked") and not alt(Bn, f, "blocked") for f in fams))
    L.append(f"- （3）**两个种子之间**（blocked 选替代，按族配对）：只有新种子选替代 {b_} 族，只有 §11 选替代 {c_} 族，exact McNemar p = {mcnemar(b_, c_):.3f}。")
    for key, lab in (("obj_legal", "物体合法（= 选替代）"), ("act_legal", "动作合法")):
        g = [f for f in fams if (f, "blocked") in G]
        b_, c_ = (sum(Bn[(f, 'blocked')][key] and not G[(f, 'blocked')][key] for f in g),
                  sum(G[(f, 'blocked')][key] and not Bn[(f, 'blocked')][key] for f in g))
        L.append(f"- （4）**新种子对不开 thinking 的贪心**（blocked，{lab}）：贪心 {sum(G[(f, 'blocked')][key] for f in g)}/{len(g)} → "
                 f"新种子 {sum(Bn[(f, 'blocked')][key] for f in g)}/{len(g)}；新合法 {b_} 族、变不合法 {c_} 族，exact McNemar p = {mcnemar(b_, c_):.3f}。")
    for v in V2:
        X = [Bn[(f, v)] for f in fams]
        L.append(f"- （5）**方向与动作（新种子，{VSHORT[v]}，描述）**：方向朝所选物体的理想方向（≤ 45°）{sum(x['dir_ok'] for x in X)}/{n}，"
                 f"动作合法 {sum(x['act_legal'] for x in X)}/{n}。")
    L.append("  - 8 个方向在 blocked 里不可能执行成功（FINDINGS §2.6），所以不做执行分析。")
    forced = Counter(x["forced"] for x in XB)
    L.append(f"- （6）**运行**：新种子强制收尾 {forced['insert_stop']} 题，续写 {forced['continue']} 题，自然写完 {forced[None]} 题；"
             f"平均每题 {statistics.mean(x['sec'] for x in XB) / 60:.1f} 分钟。")
    for name, R in (("§11", A), ("新种子", Bn)):
        for v in V2:
            X = [R[(f, v)] for f in fams]
            s = [x for x in X if x["obstruct"]]
            L.append(f"- （7）**严口径关键词（{name}，{VSHORT[v]}，探索性）**：推理里出现 block / obstruct / in the way 的 {len(s)}/{n} 题，"
                     f"其中最后选替代 {sum(x['role'] == 'alternate' for x in s)}/{len(s)}；没出现的 {n - len(s)} 题中选替代 "
                     f"{sum(x['role'] == 'alternate' for x in X if not x['obstruct'])}/{n - len(s)}。")

    L += ["", "## 3. 逐族", "", "| 族 | §11 blocked | 新种子 blocked | §11 irrelevant | 新种子 irrelevant | 不开 thinking blocked |",
          "|---|---|---|---|---|---|"]
    name = lambda R, f, v: (R[(f, v)]["role"] or "无法解析") if (f, v) in R else "—"  # noqa: E731
    for f in fams:
        L.append(f"| {f} | {name(A, f, 'blocked')} | {name(Bn, f, 'blocked')} | {name(A, f, 'irrelevant_blocker')} | "
                 f"{name(Bn, f, 'irrelevant_blocker')} | {name(G, f, 'blocked')} |")
    L += ["", "role：alternate = 替代球（blocked 中唯一合法），primary = 原球。", ""]

    args.out.mkdir(parents=True, exist_ok=True)
    rows = [dict(run=run, base_id=f, variant=v, **{k: R[(f, v)][k] for k in
                 ("item_id", "seed", "role", "parsed", "direction", "dir_ok", "act_legal", "forced", "n_think", "sec", "obstruct")})
            for run, R in (("s11", A), ("s18", Bn)) for f in fams for v in V2]
    with open(args.out / "think_rep_rows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.out / "RESULTS_THINK_REP.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
