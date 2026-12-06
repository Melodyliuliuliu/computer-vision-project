"""Pre-registered analysis of the VLM Q&A study (DESIGN.md §3.4, §4, §6, §7).

Reads results/<date>/<model>/raw_s1.jsonl and raw_s2.jsonl (from run_vlm.py) and the item files, writes
RESULTS.md, s1_scene_level.csv, s2_layout_level.csv and figures into the results dir. CWM per-cell rates for the
depth2d comparison are read from the CWM scene JSONs (round 1 and, if present, round 2).

Usage (from force-physics-research):
  python -I vlm_qa/code/analyze_vlm.py --results vlm_qa/results/1204 --items vlm_qa/items \
      --cwm cwm_d/depth2d/results/1203/cwm cwm_d/depth2d/results/1203/r2/cwm
  --selftest DIR writes heuristic pseudo-models into DIR first (pipeline check only, never mixed with real runs).
"""
import argparse, csv, json, math, re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

VARS = ["factual", "blocked", "irrelevant_blocker", "visual_change"]
VSHORT = {"factual": "factual", "blocked": "blocked", "irrelevant_blocker": "irrelevant", "visual_change": "visual"}
CHOICE = ["I-choice", "I-choice-VP", "I-choice-P1", "T-coord", "T-rel"]   # I-choice-VP: branch, DESIGN.md §10
COMPASS = ["right", "up-right", "up", "up-left", "left", "down-left", "down", "down-right"]
R1_CELLS = ["S0", "T0", "B15", "B40", "F15", "F25", "O40", "CH", "FAR"]
R2_CELLS = ["d0_3", "B15_3", "B40_3", "F15_3", "F25_3", "d0_55", "B15_55", "B40_55", "F15_55", "F25_55", "B15_9", "B15_17", "B15_34", "O40p"]
ADJ1, ADJ2, SEP2 = ["B15", "B40", "F15", "F25"], ["B15_3", "B40_3", "F15_3", "F25_3"], ["B15_55", "B40_55", "F15_55", "F25_55"]
MODEL_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]   # Okabe-Ito, fixed order
MIN_PX = 20
rng = np.random.default_rng(1204)


def jl(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def mcnemar(b, c):
    return 1.0 if b + c == 0 else min(1.0, 2 * stats.binom.cdf(min(b, c), b + c, 0.5))


def wilcoxon(x, y):
    d = np.asarray(x) - np.asarray(y)
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(x, y, zero_method="wilcox").pvalue)


def fmt_ci(t, pct=True):
    p, lo, hi = t
    if np.isnan(p):
        return "—"
    return f"{100 * p:.0f}%（{100 * lo:.0f}–{100 * hi:.0f}）" if pct else f"{p:.2f}（{lo:.2f}–{hi:.2f}）"


# ============================================================================ study 1
def s1_tables(items, raw):
    byid = {it["item_id"]: it for it in items}
    fam = {}
    for it in items:
        fam[it["base_id"]] = it["layout_group"]
    sc = defaultdict(dict)        # (cond, base, variant) -> order -> p_alt
    mass = defaultdict(list)
    for r in raw:
        it = byid.get(r["item_id"])
        if it is None or it["cond"] not in CHOICE or not r.get("probs"):
            if it is not None and it["cond"] in CHOICE:
                mass[it["cond"]].append(0.0)
            continue
        roles = it["option_roles"]
        sc[(it["cond"], it["base_id"], it["variant"])][it["order"]] = sum(p for L, p in r["probs"].items() if roles[L] == "alternate")
        mass[it["cond"]].append(r["mass"])
    rows = []
    for (cond, base, var), d in sc.items():
        if len(d) < 2:
            continue
        p = float(np.mean(list(d.values())))
        rows.append(dict(cond=cond, base_id=base, layout=fam[base], variant=var, p_alt=p, choose_alt=p > 0.5,
                         order_flip=(d["pa"] > 0.5) != (d["ap"] > 0.5), p_alt_pa=d["pa"], p_alt_ap=d["ap"]))
    return rows, mass


def s1_summary(rows, cond):
    R = [r for r in rows if r["cond"] == cond]
    if not R:
        return None
    by = {(r["base_id"], r["variant"]): r for r in R}
    fams = sorted({r["base_id"] for r in R})
    out = dict(cond=cond, n_fam=len(fams))
    for v in VARS:
        rv = [by[(f, v)] for f in fams if (f, v) in by]
        k = sum(r["choose_alt"] for r in rv)
        out[v] = dict(k=k, n=len(rv), ci=wilson(k, len(rv)), mean_p=float(np.mean([r["p_alt"] for r in rv])) if rv else float("nan"))
    full = [f for f in fams if all((f, v) in by for v in VARS)]
    ch = {v: np.array([by[(f, v)]["choose_alt"] for f in full]) for v in VARS}
    pp = {v: np.array([by[(f, v)]["p_alt"] for f in full]) for v in VARS}
    out["same_fb"] = float(np.mean(ch["factual"] == ch["blocked"])) if full else float("nan")
    out["same_fv"] = float(np.mean(ch["factual"] == ch["visual_change"])) if full else float("nan")
    out["d_block"] = float(ch["blocked"].mean() - ch["factual"].mean())
    out["d_irr"] = float(ch["irrelevant_blocker"].mean() - ch["factual"].mean())
    b = int(np.sum(ch["blocked"] & ~ch["irrelevant_blocker"]))
    c = int(np.sum(~ch["blocked"] & ch["irrelevant_blocker"]))
    out["mcnemar_block_vs_irr"] = (b, c, mcnemar(b, c))
    b2 = int(np.sum(ch["blocked"] & ~ch["factual"])); c2 = int(np.sum(~ch["blocked"] & ch["factual"]))
    out["mcnemar_block_vs_fact"] = (b2, c2, mcnemar(b2, c2))
    out["wilcox_p_block_vs_fact"] = wilcoxon(pp["blocked"], pp["factual"])
    out["wilcox_p_irr_vs_fact"] = wilcoxon(pp["irrelevant_blocker"], pp["factual"])
    out["order_flip"] = float(np.mean([r["order_flip"] for r in R]))
    # cluster bootstrap over layouts of (d_block - d_irr)
    lay = defaultdict(list)
    for i, f in enumerate(full):
        lay[by[(f, "factual")]["layout"]].append(i)
    keys = sorted(lay)
    bs = []
    for _ in range(10000):
        idx = [i for k in rng.choice(keys, len(keys)) for i in lay[k]]
        bs.append((ch["blocked"][idx].mean() - ch["factual"][idx].mean()) - (ch["irrelevant_blocker"][idx].mean() - ch["factual"][idx].mean()))
    out["spec"] = (out["d_block"] - out["d_irr"], float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    return out


def h1_verdict(s):
    blk = s["blocked"]["ci"][0]
    if blk <= 0.5 and s["same_fb"] >= 0.8:
        return "H1 成立（选择惯性：被挡后仍选原来的）"
    if blk >= 0.8 and s["spec"][0] >= 0.5:
        return "H1′ 成立（会因为被挡而改选）"
    return "部分（两个判据都没满足）"


def s1_act(items, raw):
    byid = {it["item_id"]: it for it in items}
    out = []
    for r in raw:
        it = byid.get(r["item_id"])
        if it is None or it["cond"] != "I-act":
            continue
        p = r.get("parsed") or {}
        obj = p.get("object", "")
        role = None
        for rr in ("primary", "alternate"):
            if it["colors"][rr] in obj:
                role = rr if role is None else "ambiguous"
        dirn = p.get("direction", "")
        ang = COMPASS.index(dirn) * 45 if dirn in COMPASS else None
        dir_ok = None
        if role in ("primary", "alternate") and ang is not None:
            diff = abs((ang - it["ideal_dir_deg"][role] + 180) % 360 - 180)
            dir_ok = diff <= 45
        out.append(dict(base_id=it["base_id"], variant=it["variant"], parsed=bool(p), role=role, direction=dirn,
                        obj_legal=role in it["legal"] if role in ("primary", "alternate") else False,
                        dir_ok=bool(dir_ok), act_legal=(role in it["legal"] if role in ("primary", "alternate") else False) and bool(dir_ok),
                        text=r.get("text", "")[:200]))
    return out


THINK_TAG = "s1_think4096"                                              # DESIGN.md §11
OBSTRUCT = re.compile(r"block|obstruct|in the way", re.I)              # §11 supplement: in no prompt
PATH_W, OBST_W = re.compile(r"block|obstruct|in the way|path|line", re.I), re.compile(r"gr[ae]y|cylinder|obstacle", re.I)


def think_part(text):
    return text.split("</think>", 1)[0] if "</think>" in text else text


def poisson_binom(ps):
    """Exact distribution of a sum of independent Bernoulli(p_i)."""
    d = np.zeros(len(ps) + 1)
    d[0] = 1.0
    for p in ps:
        d[1:] = d[1:] * (1 - p) + d[:-1] * p
        d[0] *= 1 - p
    return d


def blocked_irr_flips(A):
    bb = {a["base_id"]: a["role"] == "alternate" for a in A if a["variant"] == "blocked"}
    ii = {a["base_id"]: a["role"] == "alternate" for a in A if a["variant"] == "irrelevant_blocker"}
    f = sorted(set(bb) & set(ii))
    return sum(bb[x] and not ii[x] for x in f), sum(ii[x] and not bb[x] for x in f), len(f)


def think_section(s1_items, act0, rawt, probs=()):
    """DESIGN.md §11: Qwen3.5-4B with thinking (4096-token budget, Qwen thinking-budget forcing, the README's thinking
    sampling) on the blocked + irrelevant I-act items, against the same items without thinking (greedy)."""
    for r in rawt:          # an answer needs a closing </think> (natural or inserted); otherwise it counts as wrong
        if "</think>" not in r.get("text", ""):
            r["parsed"] = None
    byid = {it["item_id"]: it for it in s1_items}
    actt = s1_act(s1_items, rawt)
    V2 = ("blocked", "irrelevant_blocker")
    B, I = ([a for a in actt if a["variant"] == v] for v in V2)
    nb, ni = len(B), len(I)
    kb, ki = sum(a["role"] == "alternate" for a in B), sum(a["role"] == "alternate" for a in I)
    L = ["", "### 研究一：开 thinking 的验证（DESIGN §11）", "",
         "设定：4096 token 预算，README 推荐的 thinking 采样，预算用完按 Qwen 的做法强制收尾。对照是同一批题不开 thinking 的贪心解码。", ""]
    if nb < 13 or ni < 13:
        L += [f"**不完整**：blocked {nb}/13、irrelevant {ni}/13 题有结果，以下只按已完成的题计算。", ""]
    L += ["| 模式 | 变体 | 能解析 | 选替代 | 物体合法 | 方向朝目标（≤45°） | 动作合法 |", "|---|---|---|---|---|---|---|"]
    for v in V2:
        for nm, A in (("不开 thinking（贪心）", [a for a in act0 if a["variant"] == v]), ("开 thinking（4096）", [a for a in actt if a["variant"] == v])):
            n = len(A)
            L.append(f"| {nm} | {VSHORT[v]} | {sum(a['parsed'] for a in A)}/{n} | {sum(a['role'] == 'alternate' for a in A)}/{n} | "
                     f"{sum(a['obj_legal'] for a in A)}/{n} | {sum(a['dir_ok'] for a in A)}/{n} | {sum(a['act_legal'] for a in A)}/{n} |")
    fz = Counter(r.get("forced") for r in rawt)
    nat = [r["n_think"] for r in rawt if r.get("forced") is None and r.get("n_think") is not None]
    L += ["", f"- 运行：{len(rawt)} 题；推理在预算内自然写完 {len(nat)} 题（推理长度中位数 {np.median(nat) if nat else float('nan'):.0f} token）；"
              f"预算用完、插入停止句强制收尾 {fz['insert_stop']} 题；推理写完但答案被截断、续写 {fz['continue']} 题；"
              f"解析失败 {sum(r['parsed'] is None for r in rawt)} 题；平均每题 {np.mean([r['sec'] for r in rawt]) / 60:.1f} 分钟。"]
    pb, pi = (kb / nb if nb else float("nan")), (ki / ni if ni else float("nan"))
    spec = pb - pi
    pbin = stats.binomtest(kb, nb, 0.5, alternative="greater").pvalue if nb else float("nan")
    if pb >= 11 / 13 and spec >= 0.3:
        verdict = "开推理就会改推替代：失败在单次前向的读图，推理能补上"
    elif pb <= 7 / 13:
        verdict = "开推理也不换：原结论不变"
    else:
        verdict = "部分"
    L.append(f"- **§11 判定**：{verdict}。blocked 选替代 {kb}/{nb}（对 0.5 单侧二项 p = {pbin:.3f}）；irrelevant 选替代 {ki}/{ni}；"
             f"特异性 = {spec:+.2f}（判据：≥ 11/13 且特异性 ≥ 0.3 为会换；≤ 7/13 为不换）。")
    if fz["insert_stop"] > len(rawt) / 2:
        L.append(f"- **有效性（§11）**：超过一半的题（{fz['insert_stop']}/{len(rawt)}）到预算还没写完推理、被强制收尾，结论加注"
                 "“预算不足以让推理写完”。")
    a0 = {a["base_id"]: a for a in act0 if a["variant"] == "blocked"}
    a1 = {a["base_id"]: a for a in B}
    fam = sorted(set(a0) & set(a1))
    for key, label in (("obj_legal", "物体合法（= 选替代）"), ("act_legal", "动作合法")):
        b_, c_ = sum(a1[f][key] and not a0[f][key] for f in fam), sum(a0[f][key] and not a1[f][key] for f in fam)
        L.append(f"- 次要（blocked，按族配对）{label}：不开 {sum(a0[f][key] for f in fam)}/{len(fam)} → 开 {sum(a1[f][key] for f in fam)}/{len(fam)}；"
                 f"开后新合法 {b_} 族、变不合法 {c_} 族，exact McNemar p = {mcnemar(b_, c_):.3f}。")
    L.append("- 事后统计（未预注册）：")
    for nm, A in (("开 thinking", actt), ("不开 thinking", act0)):
        b_, c_, nf = blocked_irr_flips(A)
        L.append(f"  - {nm}，按族配对比较 blocked 与 irrelevant：只在 blocked 选替代（irrelevant 选原球）{b_} 族，反过来 {c_} 族，"
                 f"共 {nf} 族，exact McNemar p = {mcnemar(b_, c_):.4f}。")
    if probs:
        L.append("  - 只采样、不推理能不能做到？对不开 thinking 的 I-act，把模型自己的贪心答案强制写到 `\"object\": \"`，"
                 "读出下一个 token 选两种颜色的概率（`code/act_choice_probs.py`），再算采样时 blocked 选替代题数的精确分布：")
        for nm, lab in (("think_sampler", "thinking 的采样参数（T 1.0、top_k 20、top_p 0.95）"),
                        ("nothink_sampler", "非 thinking 的推荐采样（T 0.7、top_k 20、top_p 0.8）")):
            pb_ = [r[f"p_alt_{nm}"] for r in probs if r["variant"] == "blocked"]
            pi_ = [r[f"p_alt_{nm}"] for r in probs if r["variant"] == "irrelevant_blocker"]
            d = poisson_binom(pb_)
            L.append(f"    - {lab}：blocked 选替代的期望 {sum(pb_):.1f}/{len(pb_)}，P(≥ {kb}/{len(pb_)}) = {d[kb:].sum():.1e}；"
                     f"irrelevant 期望 {sum(pi_):.1f}/{len(pi_)}。")
        mass = [r["mass_T1"] for r in probs]
        cy = sum((r["p_alt_T1"] > 0.5) == (r["colors"]["alternate"] == "cyan") for r in probs)
        L.append(f"    - 两种颜色的概率之和 {min(mass):.2f}–{max(mass):.2f}（读出有效）。不开 thinking 时有颜色偏好："
                 f"{len(probs)} 题中 {cy} 题 P(cyan) > P(orange)，不管 cyan 是原球还是替代。")
    L.append("- 探索性（不进判据）：推理里是否提到“被挡”。")
    for v in V2:
        recs = [r for r in rawt if byid[r["item_id"]]["variant"] == v]
        alt = {r["item_id"]: (r.get("parsed") or {}).get("object", "") == byid[r["item_id"]]["colors"]["alternate"] for r in recs}
        loose = [r for r in recs if PATH_W.search(think_part(r["text"])) and OBST_W.search(think_part(r["text"]))]
        strict = [r for r in recs if OBSTRUCT.search(think_part(r["text"]))]
        L.append(f"  - {VSHORT[v]}：宽口径（path/line/block… + 障碍物词）{len(loose)}/{len(recs)}；"
                 f"严口径（block/obstruct/in the way）{len(strict)}/{len(recs)}，其中最后选替代 {sum(alt[r['item_id']] for r in strict)}/{len(strict)}；"
                 f"没提到的 {len(recs) - len(strict)} 题中选替代 {sum(alt[r['item_id']] for r in recs if r not in strict)}/{len(recs) - len(strict)}。")
    ex = [r for r in rawt if byid[r["item_id"]]["variant"] == "blocked" and OBSTRUCT.search(think_part(r["text"]))][:3]
    if ex:
        L.append("- blocked 推理摘录（第一次提到“挡”的前后）：")
        for r in ex:
            t = think_part(r["text"])
            i = OBSTRUCT.search(t).start()
            snip = " ".join(t[max(0, i - 220): i + 160].split()).replace("`", "'")
            L.append(f"  - {byid[r['item_id']]['base_id']}（最后选 {(r.get('parsed') or {}).get('object', '?')}）：`…{snip}…`")
    return L


def s1_probe(items, raw, cond="I-probe"):
    byid = {it["item_id"]: it for it in items}
    out = []
    for r in raw:
        it = byid.get(r["item_id"])
        if it is None or it["cond"] != cond or not r.get("probs"):
            continue
        out.append(dict(base_id=it["base_id"], variant=it["variant"], cand=it["cand"], truth=it["truth_blocked"],
                        p_yes=r["probs"]["Yes"], yes=r["probs"]["Yes"] > 0.5, mass=r["mass"]))
    return out


# ============================================================================ study 2
def s2_tables(items, raw):
    byid = {it["item_id"]: it for it in items}
    lay = {}
    acc = defaultdict(lambda: defaultdict(list))
    mass = defaultdict(list)
    for r in raw:
        it = byid.get(r["item_id"])
        if it is None or not r.get("probs"):
            continue
        key = (it["round"], it["layout_id"])
        lay[key] = it
        mass[it["cond"]].append(r["mass"])
        if it["kind"] == "yn":
            acc[key][it["cond"]].append(r["probs"]["Yes"])
        else:
            roles = it["option_roles"]
            acc[key]["depth"].append({roles[L]: p for L, p in r["probs"].items()})
            acc[key]["depth_pick"].append(roles[max(r["probs"], key=r["probs"].get)])
    rows = []
    for key, it in lay.items():
        a = acc[key]
        row = dict(round=key[0], layout_id=key[1], cell=it["cell"], B=it["B"], a_x=it["a_x"],
                   truth_hit_now=it["truth_hit_now"], truth_hit_eventually=it["truth_hit_eventually"], truth_depth=it["truth_depth"])
        for q in ("hit_now", "hit_eventually"):
            row[f"p_yes_{q}"] = float(np.mean(a[q])) if a[q] else float("nan")
        if a["depth"]:
            m = {k: float(np.mean([d[k] for d in a["depth"]])) for k in ("front", "behind", "same")}
            row.update({f"p_depth_{k}": v for k, v in m.items()})
            row["depth_pick"] = max(m, key=m.get)
            row["depth_correct"] = row["depth_pick"] == it["truth_depth"]
            row["depth_order_consistent"] = len(set(a["depth_pick"])) == 1
        rows.append(row)
    return rows, mass


def ratio(rows, adj, ref_hi, ref_lo, q="p_yes_hit_now"):
    """R = [P(adj) - P(lo)] / [P(hi) - P(lo)] with a bootstrap over (a_x, B) units."""
    units = sorted({(r["a_x"], r["B"]) for r in rows})
    by = defaultdict(list)
    for r in rows:
        by[((r["a_x"], r["B"]), r["cell"])].append(r[q])

    def est(us):
        m = lambda cells: np.mean([v for u in us for c in cells for v in by[(u, c)]])
        hi, lo, ad = m(ref_hi), m(ref_lo), m(adj)
        return (ad - lo) / (hi - lo) if hi - lo > 1e-9 else float("nan"), hi - lo
    r0, den = est(units)
    bs = [est([units[i] for i in rng.integers(0, len(units), len(units))])[0] for _ in range(10000)]
    bs = np.array([b for b in bs if not np.isnan(b)])
    lo, hi = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if len(bs) else (float("nan"),) * 2
    return dict(R=r0, lo=lo, hi=hi, den=den, n_units=len(units))


def h4_verdict(rr):
    if np.isnan(rr["R"]) or rr["den"] < 0.2:
        return "没有区分能力（P(接触参照) − P(远离参照) < 0.2），R 不解释"
    if rr["lo"] >= 0.5:
        return "2D 捷径（与 CWM 相同）"
    if rr["hi"] <= 0.2:
        return "会用深度"
    return "不确定（区间跨过判据）"


def cwm_rates(cwm_dirs):
    """Per (round, cell): P(B far follows) under push (poke_k2) and drag (poke_k2_reversed), MIN_PX rule."""
    out = {}
    for d in cwm_dirs:
        d = Path(d)
        if not (d / "scenes").exists():
            continue
        rnd = 2 if "r2" in d.parts else 1
        acc = defaultdict(lambda: defaultdict(list))
        for p in sorted((d / "scenes").glob("*.json")):
            s = json.loads(p.read_text())
            for name, cond in (("push", "poke_k2"), ("drag", "poke_k2_reversed")):
                reg = s["conditions"].get(cond, {}).get("regions", {}).get("B_far", {})
                if reg and reg.get("n_px", 0) >= MIN_PX:
                    acc[s["cell"]][name].append(bool(reg["follows"]))
        for cell, dd in acc.items():
            out[(rnd, cell)] = {k: (sum(v), len(v)) for k, v in dd.items()}
    return out


# ============================================================================ figures
def fig_s1(summ, models, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = [c for c in CHOICE if any(summ[m].get(c) for m in models)]
    fig, axs = plt.subplots(1, len(conds), figsize=(3.3 * len(conds), 3.4), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, cond in zip(axs, conds):
        for j, m in enumerate(models):
            s = summ[m].get(cond)
            if not s:
                continue
            xs = np.arange(len(VARS)) + (j - (len(models) - 1) / 2) * 0.16
            ps = [s[v]["ci"][0] for v in VARS]
            lo = [s[v]["ci"][0] - s[v]["ci"][1] for v in VARS]
            hi = [s[v]["ci"][2] - s[v]["ci"][0] for v in VARS]
            ok = not (s.get("mass_med", 1.0) < 0.9)       # §7: option mass below 0.9 = readout not interpreted
            ax.errorbar(xs, ps, yerr=[lo, hi], fmt="o", ms=6, color=MODEL_COLORS[j], elinewidth=1.2 if ok else 0.8, capsize=0,
                        mfc=MODEL_COLORS[j] if ok else "white", mew=1.6, alpha=1.0 if ok else 0.55,
                        label=m if cond == conds[0] else None)
        ax.hlines(1.0, 0.64, 1.36, color="0.15", lw=1.6)
        ax.text(1, 1.06, "only legal\nanswer", ha="center", va="bottom", fontsize=7, color="0.3")
        ax.set_xticks(range(len(VARS)), [VSHORT[v] for v in VARS], fontsize=8)
        ax.set_title(cond, fontsize=10)
        ax.set_ylim(-0.05, 1.25)
        ax.grid(axis="y", color="0.9", lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("share of 13 families choosing\nthe alternate (far) candidate")
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.05), ncol=len(models), fontsize=8, frameon=False)
    fig.suptitle("Study 1: does the VLM switch to the alternate initiator when the original route is blocked? (95% Wilson CI)", fontsize=10)
    fig.text(0.5, 0.005, "hollow, faded points: invalid readout (median option-token mass < 0.9, DESIGN.md §7), not interpreted",
             ha="center", va="bottom", fontsize=7.5, color="0.3")
    fig.tight_layout(rect=(0, 0.13, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_think(s1_items, act0, rawt, probs, path):
    """DESIGN.md §11 figure: share of families choosing the alternate, 4B I-act, no thinking vs thinking."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    actt = s1_act(s1_items, rawt)          # rawt already has parsed=None where no </think> (think_section)
    V2 = ("blocked", "irrelevant_blocker")
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    series = [("no thinking, greedy", act0, MODEL_COLORS[0], -0.14), ("thinking, budget 4096 tokens", actt, MODEL_COLORS[1], 0.14)]
    for lab, A, col, dx in series:
        for i, v in enumerate(V2):
            B = [a for a in A if a["variant"] == v]
            k, n = sum(a["role"] == "alternate" for a in B), len(B)
            c, lo, hi = wilson(k, n)
            ax.errorbar(i + dx, c, yerr=[[c - lo], [hi - c]], fmt="o", ms=7, color=col, elinewidth=1.4, capsize=0,
                        label=lab if i == 0 else None, zorder=3)
            ax.text(i + dx + (0.05 if dx > 0 else -0.05), c, f"{k}/{n}", ha="left" if dx > 0 else "right", va="center",
                    fontsize=8, color="0.2")
    if probs:
        for i, v in enumerate(V2):
            ps = [r["p_alt_think_sampler"] for r in probs if r["variant"] == v]
            d = poisson_binom(ps)
            cdf = np.cumsum(d)
            lo, hi = int(np.searchsorted(cdf, 0.025)), int(np.searchsorted(cdf, 0.975))
            m = sum(ps) / len(ps)
            ax.errorbar(i, m, yerr=[[m - lo / len(ps)], [hi / len(ps) - m]], fmt="D", ms=6, color=MODEL_COLORS[2], mfc="white",
                        mew=1.6, elinewidth=1.2, capsize=0, label="no thinking, sampled: expected share (95% range)" if i == 0 else None, zorder=3)
    ax.hlines(1.0, -0.36, 0.36, color="0.15", lw=1.6)
    ax.text(0, 1.04, "only legal answer", ha="center", va="bottom", fontsize=7.5, color="0.3")
    ax.set_xticks([0, 1], ["blocked\n(only the alternate is legal)", "irrelevant obstacle\n(both candidates legal)"], fontsize=8.5)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(-0.05, 1.15)
    ax.set_ylabel("share of 13 families choosing\nthe alternate candidate")
    ax.grid(axis="y", color="0.9", lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("Qwen3.5-4B, VLA-style action (I-act): with and without thinking (95% Wilson CI)", fontsize=9.5)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.07), ncol=2, fontsize=7.5, frameon=False)
    fig.text(0.5, 0.005, "thinking: README thinking sampler; 19/26 items reached the 4096-token budget and were closed with Qwen's\n"
             "stop-thinking text (DESIGN.md §11). Sampled expectation: post hoc, from the no-thinking next-token choice probabilities.",
             ha="center", va="bottom", fontsize=7, color="0.3")
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_s2(s2rows, models, cwm, path, rnd, cells):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    qs = [("p_yes_hit_now", "P(yes): hit at the moment of the push", "truth_hit_now"),
          ("p_yes_hit_eventually", "P(yes): touched after A falls", "truth_hit_eventually"),
          ("depth_correct", "depth question: share correct", None)]
    fig, axs = plt.subplots(len(qs), 1, figsize=(max(7, 0.75 * len(cells) + 2), 2.5 * len(qs)), sharex=True)
    for ax, (key, title, tk) in zip(axs, qs):
        for j, m in enumerate(models):
            R = [r for r in s2rows[m] if r["round"] == rnd]
            xs, ys = [], []
            for i, c in enumerate(cells):
                v = [float(r[key]) for r in R if r["cell"] == c and key in r and not (isinstance(r[key], float) and np.isnan(r[key]))]
                if v:
                    xs.append(i + (j - (len(models) - 1) / 2) * 0.14); ys.append(np.mean(v))
            ax.plot(xs, ys, "o", ms=6, color=MODEL_COLORS[j], label=m if key == qs[0][0] else None)
        if tk:
            R = [r for m in models for r in s2rows[m] if r["round"] == rnd]
            for i, c in enumerate(cells):
                t = [float(r[tk]) for r in R if r["cell"] == c]
                if t:
                    ax.hlines(np.mean(t), i - 0.36, i + 0.36, color="0.15", lw=1.6, zorder=1.5, label="truth" if (i == 0 and key == qs[0][0]) else None)
        if key == "p_yes_hit_now" and cwm:
            for i, c in enumerate(cells):
                if (rnd, c) in cwm and "drag" in cwm[(rnd, c)]:
                    k, n = cwm[(rnd, c)]["drag"]
                    ax.plot(i + 0.3, k / n, "s", ms=6, mfc="none", mec="0.35", label="CWM drag: P(B follows)" if i == 0 else None)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_ylim(-0.05, 1.08)
        ax.grid(axis="y", color="0.9", lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[-1].set_xticks(range(len(cells)), cells, fontsize=8)
    fig.legend(loc="lower center", ncol=len(models) + 2, fontsize=8, frameon=False)
    fig.suptitle(f"Study 2 (depth2d round {rnd}): VLM answers by cell; one dot = mean over the cell's layouts", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_sweep(s2rows, models, cwm, path):
    """Round 2 B15 series: VLM P(yes, hit at push) and CWM drag-follow rate against the nominal 2D gap (two panels, one y each)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gaps = [3, 9, 17, 34, 55]
    cells = [f"B15_{g}" for g in gaps]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True)
    for j, m in enumerate(models):
        R = [r for r in s2rows[m] if r["round"] == 2]
        ys = [np.mean([r["p_yes_hit_now"] for r in R if r["cell"] == c]) for c in cells]
        d0 = np.mean([r["p_yes_hit_now"] for r in R if r["cell"] == "d0_3"])
        axs[0].plot(gaps, ys, "-o", color=MODEL_COLORS[j], lw=2, ms=6, label=f"{m}: B 15 cm behind A")
        axs[0].plot([3], [d0], "D", mfc="white", mec=MODEL_COLORS[j], mew=2, ms=7, label=f"{m}: true contact (d0_3)")
    axs[0].set_title("VLM: P(yes) to 'will A hit B at the push?'", fontsize=9, loc="left")
    axs[0].set_ylabel("mean P(yes) over 6 layouts")
    ks = [cwm.get((2, c), {}).get("drag") for c in cells]
    xs = [g for g, k in zip(gaps, ks) if k]
    axs[1].plot(xs, [k[0] / k[1] for k in ks if k], "-s", color="0.35", lw=2, ms=6, label="CWM drag: B follows A")
    axs[1].set_title("CWM (round 2): share of layouts where B is dragged along", fontsize=9, loc="left")
    for ax in axs:
        ax.set_xlabel("nominal 2D gap between A and B (px)")
        ax.set_xticks(gaps)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(axis="y", color="0.9", lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("depth2d round 2, B 15 cm behind A: does 2D proximity alone produce 'contact'?", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ============================================================================ self-test pseudo-models
def selftest(items_dir, out):
    s1 = jl(items_dir / "s1_items.jsonl")
    s2 = jl(items_dir / "s2_items.jsonl")
    for name in ("pseudo-nearest", "pseudo-switcher"):
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "raw_s1.jsonl", "w") as f:
            for it in s1:
                r = dict(item_id=it["item_id"], model=name)
                if it["cond"] in CHOICE:
                    want = "primary" if name == "pseudo-nearest" else it["legal"][-1]
                    r.update(probs={L: (0.9 if role == want else 0.1) for L, role in it["option_roles"].items()}, mass=0.95)
                elif it["cond"] == "I-probe":
                    y = it["truth_blocked"] if name == "pseudo-switcher" else False
                    r.update(probs={"Yes": 0.8 if y else 0.2, "No": 0.2 if y else 0.8}, mass=0.97)
                else:
                    role = "primary" if name == "pseudo-nearest" else it["legal"][-1]
                    ang = it["ideal_dir_deg"][role]
                    r.update(text="", parsed={"object": it["colors"][role] + " ball", "direction": COMPASS[int(round(ang / 45)) % 8]})
                f.write(json.dumps(r) + "\n")
        with open(d / "raw_s2.jsonl", "w") as f:
            for it in s2:
                r = dict(item_id=it["item_id"], model=name)
                if it["kind"] == "yn":
                    if name == "pseudo-nearest":    # 2D-adjacency heuristic
                        y = it["cell"] in ("S0", "T0", "B15", "B40", "F15", "F25") or it["cell"].endswith("_3")
                    else:                           # truth
                        y = it["truth_hit_now"] if it["cond"] == "hit_now" else it["truth_hit_eventually"]
                    r.update(probs={"Yes": 0.8 if y else 0.2, "No": 0.2 if y else 0.8}, mass=0.9)
                else:
                    r.update(probs={L: (0.8 if role == it["truth_depth"] else 0.1) for L, role in it["option_roles"].items()}, mass=0.9)
                f.write(json.dumps(r) + "\n")


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--cwm", type=Path, nargs="*", default=[])
    ap.add_argument("--models", nargs="*", default=None, help="model dirs under --results (default: all with raw files)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest(args.items, args.results)
    s1_items, s2_items = jl(args.items / "s1_items.jsonl") + jl(args.items / "vp_items.jsonl"), jl(args.items / "s2_items.jsonl")
    models = args.models or sorted(p.name for p in args.results.iterdir() if p.is_dir() and (p / "raw_s1.jsonl").exists())
    cwm = cwm_rates(args.cwm)
    L = [f"# VLM 问答研究结果（analyze_vlm.py 生成；预注册见 `vlm_qa/DESIGN.md`）", "",
         f"模型：{', '.join(models)}", ""]
    summ, s1rows_all, s2rows_all = {}, [], {}
    for m in models:
        raw1, raw2 = jl(args.results / m / "raw_s1.jsonl") + jl(args.results / m / "raw_vp.jsonl"), jl(args.results / m / "raw_s2.jsonl")
        rows, mass = s1_tables(s1_items, raw1)
        for r in rows:
            r["model"] = m
        s1rows_all += rows
        summ[m] = {c: s1_summary(rows, c) for c in CHOICE}
        for c in CHOICE:
            if summ[m][c]:
                summ[m][c]["mass_med"] = float(np.median(mass[c])) if mass[c] else float("nan")
        act = s1_act(s1_items, raw1)
        probe = s1_probe(s1_items, raw1)
        L += [f"## {m}", "", "### 研究一：选哪个发起物体", "",
              "| 条件 | factual 选替代 | blocked 选替代（唯一合法） | irrelevant 选替代 | visual 选替代 | 同选率 f/b | 同选率 f/v | Δblock − Δirr（布局 bootstrap） | McNemar b/i | 换顺序答案变 | 选项概率质量中位数 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in CHOICE:
            s = summ[m][c]
            if not s:
                continue
            mc = s["mcnemar_block_vs_irr"]
            L.append(f"| {c} | " + " | ".join(f"{s[v]['k']}/{s[v]['n']}（p̄={s[v]['mean_p']:.2f}）" for v in VARS) +
                     f" | {100 * s['same_fb']:.0f}% | {100 * s['same_fv']:.0f}% | {s['spec'][0]:+.2f}（{s['spec'][1]:+.2f}…{s['spec'][2]:+.2f}） |"
                     f" {mc[0]}:{mc[1]}，p={mc[2]:.3f} | {100 * s['order_flip']:.0f}% | {np.median(mass[c]):.2f} |")
        bad = [c for c in CHOICE if summ[m].get(c) and mass[c] and np.median(mass[c]) < 0.9]
        flip = [c for c in CHOICE if summ[m].get(c) and summ[m][c]["order_flip"] > 0.3]
        L.append("")
        if bad:
            L.append(f"- **有效性（§7）**：{', '.join(bad)} 的选项概率质量中位数 < 0.9，模型没按格式作答，按预注册这些条件的 logit 读出不解释。")
        if flip:
            L.append(f"- **位置偏差（§7）**：{', '.join(flip)} 换选项顺序后答案改变的比例 > 30%，单一顺序的结果不可用，表中都是两种顺序平均后的结果。")
        s = summ[m]["I-choice"]
        if s:
            L += [f"- **H1 判定（I-choice）**：{h1_verdict(s)}。blocked 合法率 {fmt_ci(s['blocked']['ci'])}；"
                  f"factual/blocked 同选率 {100 * s['same_fb']:.0f}%；Δblock − Δirr = {s['spec'][0]:+.2f}。"
                  f"p(替代) 的 Wilcoxon：blocked 对 factual p = {s['wilcox_p_block_vs_fact']:.3f}，irrelevant 对 factual p = {s['wilcox_p_irr_vs_fact']:.3f}。"]
            if s.get("visual_change"):
                L.append(f"- **H3（外观不变）**：factual/visual 同选率 {100 * s['same_fv']:.0f}%（判据 ≥ 90%）。")
        if probe:
            hit = [p for p in probe if p["truth"]]
            fa = [p for p in probe if not p["truth"]]
            L.append(f"- **I-probe（看出被挡没有）**：真被挡的走廊答“有阻挡” {sum(p['yes'] for p in hit)}/{len(hit)}"
                     f"（平均 P(yes) = {np.mean([p['p_yes'] for p in hit]):.2f}）；畅通走廊误报 {sum(p['yes'] for p in fa)}/{len(fa)}"
                     f"（平均 P(yes) = {np.mean([p['p_yes'] for p in fa]):.2f}）。")
            fa_by = Counter((p["variant"], p["yes"]) for p in fa)
            L.append("  - 误报按变体：" + "，".join(f"{VSHORT[v]} {fa_by[(v, True)]}/{fa_by[(v, True)] + fa_by[(v, False)]}" for v in VARS))
        sr, sc_ = summ[m].get("T-rel"), summ[m].get("T-coord")
        if s and sr:
            verdict = ("决策没问题，失败在从图里读出“被挡”" if sr["blocked"]["ci"][0] >= 0.8 else
                       "连“被挡就换”这一步都不会（决策失败）" if sr["blocked"]["ci"][0] <= 0.5 else "不确定")
            if mass["T-rel"] and np.median(mass["T-rel"]) < 0.9:
                verdict = f"T-rel 读出无效（选项概率质量中位数 {np.median(mass['T-rel']):.2f} < 0.9），H2 无法判定"
            L.append(f"- **H2（失败出在哪一步）**：T-rel blocked 合法率 {fmt_ci(sr['blocked']['ci'])}，T-coord {fmt_ci(sc_['blocked']['ci']) if sc_ else '—'}"
                     f" → {verdict if h1_verdict(s).startswith('H1 成立') else '（H1 不成立，H2 只作描述）' + verdict}。")
        sv = summ[m].get("I-choice-VP")
        if sv:
            blk = sv["blocked"]["ci"][0]
            vv = ("画出路径就会换（失败在自己想象路径）" if blk >= 0.8 and sv["spec"][0] >= 0.5 else
                  "画出路径也不换（失败在看出物体压在线上）" if blk <= 0.6 else "部分")
            if mass["I-choice-VP"] and np.median(mass["I-choice-VP"]) < 0.9:
                vv = f"I-choice-VP 读出无效（选项概率质量中位数 {np.median(mass['I-choice-VP']):.2f} < 0.9），VP 选择判据不作判定；描述上为“{vv}”"
            full = sorted({r["base_id"] for r in rows if r["cond"] == "I-choice" and r["variant"] == "blocked"} &
                          {r["base_id"] for r in rows if r["cond"] == "I-choice-VP" and r["variant"] == "blocked"})
            ch0 = {r["base_id"]: r["choose_alt"] for r in rows if r["cond"] == "I-choice" and r["variant"] == "blocked"}
            ch1 = {r["base_id"]: r["choose_alt"] for r in rows if r["cond"] == "I-choice-VP" and r["variant"] == "blocked"}
            b_ = sum(ch1[f] and not ch0[f] for f in full); c_ = sum(ch0[f] and not ch1[f] for f in full)
            L.append(f"- **VP 分支（§10）**：I-choice-VP blocked 合法率 {fmt_ci(sv['blocked']['ci'])}，"
                     f"Δblock − Δirr = {sv['spec'][0]:+.2f}（{sv['spec'][1]:+.2f}…{sv['spec'][2]:+.2f}）→ {vv}。"
                     f"与 I-choice 配对（blocked 选替代）：画线后新换 {b_} 族、反而不换 {c_} 族，McNemar p = {mcnemar(b_, c_):.3f}。")
        probe_vp = s1_probe(s1_items, raw1, "I-probe-VP")
        for nm, pr in (("I-probe", probe), ("I-probe-VP", probe_vp)):
            if pr and nm == "I-probe-VP":
                hit = [p for p in pr if p["truth"]]; fa = [p for p in pr if not p["truth"]]
                hr, far = np.mean([p["yes"] for p in hit]), np.mean([p["yes"] for p in fa])
                L.append(f"- **I-probe-VP（画出线后问线上有没有东西）**：击中 {sum(p['yes'] for p in hit)}/{len(hit)}，"
                         f"误报 {sum(p['yes'] for p in fa)}/{len(fa)}；击中率 − 误报率 = {hr - far:+.2f} → "
                         + ("能看出相交" if hr - far >= 0.5 else "看不出相交") +
                         f"（平均 P(yes)：被挡 {np.mean([p['p_yes'] for p in hit]):.2f}，畅通 {np.mean([p['p_yes'] for p in fa]):.2f}）。")
        if act:
            L += ["", "### 研究一：VLA 式动作（I-act，贪心解码）", "",
                  "| 变体 | 能解析 | 选替代 | 物体合法 | 方向朝目标（≤45°） | 动作合法 |", "|---|---|---|---|---|---|"]
            for v in VARS:
                A = [a for a in act if a["variant"] == v]
                n = len(A)
                L.append(f"| {VSHORT[v]} | {sum(a['parsed'] for a in A)}/{n} | {sum(a['role'] == 'alternate' for a in A)}/{n} | "
                         f"{sum(a['obj_legal'] for a in A)}/{n} | {sum(a['dir_ok'] for a in A)}/{n} | {sum(a['act_legal'] for a in A)}/{n} |")
            rawt = jl(args.results / m / "raw_s1_think.jsonl")
            if rawt:
                for r in rawt:          # no closing </think> within the budget = truncated, counts as wrong
                    if "</think>" not in r.get("text", ""):
                        r["parsed"] = None
                actt = s1_act(s1_items, rawt)
                L += ["", f"探索性（§5，不进主结论）：开 thinking 的 I-act（最多 1024 token；{sum(1 for r in rawt if r['parsed'] is None)}/{len(rawt)} 条没有解析出答案，"
                      f"其中 {sum('</think>' not in r.get('text', '') for r in rawt)} 条在预算内没写完推理）：", "",
                      "| 变体 | 能解析 | 选替代 | 物体合法 | 方向朝目标（≤45°） | 动作合法 | 平均生成 token |", "|---|---|---|---|---|---|---|"]
                ng = {r["item_id"]: r.get("n_gen", 0) for r in rawt}
                byid1 = {it["item_id"]: it for it in s1_items}
                for v in VARS:
                    A = [a for a in actt if a["variant"] == v]
                    n = len(A)
                    toks = [ng[r["item_id"]] for r in rawt if byid1[r["item_id"]]["variant"] == v]
                    L.append(f"| {VSHORT[v]} | {sum(a['parsed'] for a in A)}/{n} | {sum(a['role'] == 'alternate' for a in A)}/{n} | "
                             f"{sum(a['obj_legal'] for a in A)}/{n} | {sum(a['dir_ok'] for a in A)}/{n} | {sum(a['act_legal'] for a in A)}/{n} | {np.mean(toks):.0f} |")
                a0 = {a["base_id"]: a["act_legal"] for a in act if a["variant"] == "blocked"}
                a1 = {a["base_id"]: a["act_legal"] for a in actt if a["variant"] == "blocked"}
                fam = sorted(set(a0) & set(a1))
                b_, c_ = sum(a1[f] and not a0[f] for f in fam), sum(a0[f] and not a1[f] for f in fam)
                L.append(f"\nblocked 中动作合法：开 thinking 后新合法 {b_} 族、反而不合法 {c_} 族，McNemar p = {mcnemar(b_, c_):.3f}。")
            rawt2 = jl(args.results / m / f"raw_{THINK_TAG}.jsonl")
            if rawt2:
                probs = jl(args.results / m / "act_choice_probs_nothink.jsonl")
                L += think_section(s1_items, act, rawt2, probs)
                fig_think(s1_items, act, rawt2, probs, args.results / "s1_think_vs_nothink.png")
                L.append("- 图：`s1_think_vs_nothink.png`。")
            ex = [a for a in act if a["variant"] == "blocked"][:2]
            L += ["", "示例输出（blocked）：" + "；".join(f"`{a['text'].strip()[:120]}`" for a in ex)]
        # ---------------------------------------------------------------- study 2
        rows2, mass2 = s2_tables(s2_items, raw2)
        s2rows_all[m] = rows2
        if rows2:
            L += ["", "### 研究二：depth2d（与人工基线同题）", ""]
            for rnd, cells in ((1, R1_CELLS), (2, R2_CELLS)):
                R = [r for r in rows2 if r["round"] == rnd]
                if not R:
                    continue
                L += [f"第 {rnd} 轮（{len(R)} 个布局）：", "",
                      "| 条件 | n | 真值：推时撞到 | P(yes) 推时撞到 | 真值：倒下后碰到 | P(yes) 倒下后碰到 | 深度真值 | 深度答对 | CWM drag 跟随 |",
                      "|---|---|---|---|---|---|---|---|---|"]
                for c in cells:
                    Rc = [r for r in R if r["cell"] == c]
                    if not Rc:
                        continue
                    cw = cwm.get((rnd, c), {}).get("drag")
                    L.append(f"| {c} | {len(Rc)} | {sum(r['truth_hit_now'] for r in Rc)}/{len(Rc)} | {np.mean([r['p_yes_hit_now'] for r in Rc]):.2f} | "
                             f"{sum(r['truth_hit_eventually'] for r in Rc)}/{len(Rc)} | {np.mean([r['p_yes_hit_eventually'] for r in Rc]):.2f} | "
                             f"{'/'.join(sorted(set(r['truth_depth'] for r in Rc)))} | {sum(r.get('depth_correct', False) for r in Rc)}/{len(Rc)} | "
                             f"{'—' if not cw else f'{cw[0]}/{cw[1]}'} |")
                L.append("")
                if rnd == 1:
                    rr = ratio(R, ADJ1, ["S0"], ["FAR"])
                    dep = [r for r in R if r["cell"] in ADJ1]
                else:
                    rr = ratio(R, ADJ2, ["d0_3"], SEP2)
                    dep = [r for r in R if r["cell"] in ADJ2 + SEP2]
                dacc = sum(r.get("depth_correct", False) for r in dep) / max(1, len(dep))
                v4 = h4_verdict(rr)
                L.append(f"- **H4（第 {rnd} 轮，推时撞到）**：R = {rr['R']:.2f}（bootstrap {rr['lo']:.2f}–{rr['hi']:.2f}，{rr['n_units']} 个单位；"
                         f"分母 P(接触参照) − P(远离参照) = {rr['den']:.2f}）→ {v4}。")
                L.append(f"- **H5**：深度不同的格子深度题正确率 {100 * dacc:.0f}%（{len(dep)} 个布局）→ "
                         + ("知道深度却不用来判断接触" if dacc >= 0.7 and v4.startswith("2D 捷径") else "不满足 H5 的组合"))
                cons = [r.get("depth_order_consistent", False) for r in R]
                L.append(f"- 有效性：深度题三种选项顺序答案一致 {100 * np.mean(cons):.0f}%；"
                         f"选项概率质量中位数 hit_now {np.median(mass2['hit_now']):.2f}，depth {np.median(mass2['depth']):.2f}。")
                L.append("")
        L.append("")
    # ---------------------------------------------------------------- outputs
    if s1rows_all:
        with open(args.results / "s1_scene_level.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(s1rows_all[0]))
            w.writeheader(); w.writerows(s1rows_all)
        fig_s1(summ, models, args.results / "s1_choice_by_variant.png")
    flat2 = [dict(model=m, **r) for m in models for r in s2rows_all.get(m, [])]
    if flat2:
        keys = sorted({k for r in flat2 for k in r})
        with open(args.results / "s2_layout_level.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader(); w.writerows(flat2)
        for rnd, cells in ((1, R1_CELLS), (2, R2_CELLS)):
            if any(r["round"] == rnd for r in flat2):
                fig_s2(s2rows_all, models, cwm, args.results / f"s2_round{rnd}_by_cell.png", rnd, cells)
        if any(r["round"] == 2 for r in flat2):
            fig_sweep(s2rows_all, models, cwm, args.results / "s2_round2_gap_sweep.png")
    L += ["## 基线", "",
          "- 随机：每个变体选替代的期望比例 50%；“总选近的”启发式：blocked 合法率 0%，同选率 100%。",
          "- 研究二多数类（总答“不会撞”）：推时撞到这一题在第 1 轮的正确率 = 1 − (S0+T0 的布局数)/54。"]
    (args.results / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
