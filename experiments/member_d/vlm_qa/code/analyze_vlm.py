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
    return f"{100 * p:.0f}% ({100 * lo:.0f}–{100 * hi:.0f})" if pct else f"{p:.2f} ({lo:.2f}–{hi:.2f})"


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
        return "H1 holds (choice inertia: still chooses the original after it is blocked)"
    if blk >= 0.8 and s["spec"][0] >= 0.5:
        return "H1′ holds (switches because of the block)"
    return "partial (neither criterion met)"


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
    L = ["", "### Study 1: validating thinking mode (DESIGN §11)", "",
         "Setup: 4096-token budget, the thinking sampling recommended in the README; when the budget runs out the reasoning is force-ended the way Qwen does it. The control is greedy decoding without thinking on the same items.", ""]
    if nb < 13 or ni < 13:
        L += [f"**Incomplete**: results for {nb}/13 blocked and {ni}/13 irrelevant items; everything below uses only the finished items.", ""]
    L += ["| Mode | Variant | Parsed | Chose alternate | Object legal | Direction towards the goal (≤45°) | Action legal |", "|---|---|---|---|---|---|---|"]
    for v in V2:
        for nm, A in (("thinking off (greedy)", [a for a in act0 if a["variant"] == v]), ("thinking on (4096)", [a for a in actt if a["variant"] == v])):
            n = len(A)
            L.append(f"| {nm} | {VSHORT[v]} | {sum(a['parsed'] for a in A)}/{n} | {sum(a['role'] == 'alternate' for a in A)}/{n} | "
                     f"{sum(a['obj_legal'] for a in A)}/{n} | {sum(a['dir_ok'] for a in A)}/{n} | {sum(a['act_legal'] for a in A)}/{n} |")
    fz = Counter(r.get("forced") for r in rawt)
    nat = [r["n_think"] for r in rawt if r.get("forced") is None and r.get("n_think") is not None]
    L += ["", f"- Runs: {len(rawt)} items; reasoning finished naturally within the budget on {len(nat)} (median reasoning length {np.median(nat) if nat else float('nan'):.0f} tokens); "
              f"budget exhausted and force-ended by inserting the stop sentence on {fz['insert_stop']}; reasoning finished but the answer was cut off and continued on {fz['continue']}; "
              f"parse failures {sum(r['parsed'] is None for r in rawt)}; mean {np.mean([r['sec'] for r in rawt]) / 60:.1f} minutes per item."]
    pb, pi = (kb / nb if nb else float("nan")), (ki / ni if ni else float("nan"))
    spec = pb - pi
    pbin = stats.binomtest(kb, nb, 0.5, alternative="greater").pvalue if nb else float("nan")
    if pb >= 11 / 13 and spec >= 0.3:
        verdict = "with reasoning it switches to the alternate: the failure lies in reading the image in a single forward pass, and reasoning makes up for it"
    elif pb <= 7 / 13:
        verdict = "it does not switch even with reasoning: the original conclusion stands"
    else:
        verdict = "partial"
    L.append(f"- **§11 verdict**: {verdict}. blocked chose the alternate {kb}/{nb} (one-sided binomial vs 0.5, p = {pbin:.3f}); irrelevant chose the alternate {ki}/{ni}; "
             f"specificity = {spec:+.2f} (criterion: ≥ 11/13 and specificity ≥ 0.3 means it switches; ≤ 7/13 means it does not).")
    if fz["insert_stop"] > len(rawt) / 2:
        L.append(f"- **Validity (§11)**: more than half of the items ({fz['insert_stop']}/{len(rawt)}) had not finished the reasoning when the budget ran out and were force-ended; the conclusion is noted with "
                 "“the budget was too small for the reasoning to finish”.")
    a0 = {a["base_id"]: a for a in act0 if a["variant"] == "blocked"}
    a1 = {a["base_id"]: a for a in B}
    fam = sorted(set(a0) & set(a1))
    for key, label in (("obj_legal", "object legal (= chose alternate)"), ("act_legal", "action legal")):
        b_, c_ = sum(a1[f][key] and not a0[f][key] for f in fam), sum(a0[f][key] and not a1[f][key] for f in fam)
        L.append(f"- Secondary (blocked, paired by family) {label}: off {sum(a0[f][key] for f in fam)}/{len(fam)} → on {sum(a1[f][key] for f in fam)}/{len(fam)}; "
                 f"families newly legal with thinking: {b_}, newly illegal: {c_}; exact McNemar p = {mcnemar(b_, c_):.3f}.")
    L.append("- Post-hoc statistics (not pre-registered):")
    for nm, A in (("thinking on", actt), ("thinking off", act0)):
        b_, c_, nf = blocked_irr_flips(A)
        L.append(f"  - {nm}, blocked vs irrelevant paired by family: families choosing the alternate only in blocked (the original in irrelevant): {b_}, the reverse: {c_}, "
                 f"out of {nf} families; exact McNemar p = {mcnemar(b_, c_):.4f}.")
    if probs:
        L.append("  - Can sampling alone, without reasoning, do it? For the I-act without thinking, the model's own greedy answer is forced up to `\"object\": \"`, "
                 "the next-token probabilities of the two colours are read out (`code/act_choice_probs.py`), and the exact distribution of the number of blocked items choosing the alternate under sampling is computed:")
        for nm, lab in (("think_sampler", "thinking sampling parameters (T 1.0, top_k 20, top_p 0.95)"),
                        ("nothink_sampler", "recommended non-thinking sampling (T 0.7, top_k 20, top_p 0.8)")):
            pb_ = [r[f"p_alt_{nm}"] for r in probs if r["variant"] == "blocked"]
            pi_ = [r[f"p_alt_{nm}"] for r in probs if r["variant"] == "irrelevant_blocker"]
            d = poisson_binom(pb_)
            L.append(f"    - {lab}: expected blocked items choosing the alternate {sum(pb_):.1f}/{len(pb_)}, P(≥ {kb}/{len(pb_)}) = {d[kb:].sum():.1e}; "
                     f"irrelevant expected {sum(pi_):.1f}/{len(pi_)}.")
        mass = [r["mass_T1"] for r in probs]
        cy = sum((r["p_alt_T1"] > 0.5) == (r["colors"]["alternate"] == "cyan") for r in probs)
        L.append(f"    - Sum of the two colour probabilities {min(mass):.2f}–{max(mass):.2f} (the readout is valid). Without thinking there is a colour preference: "
                 f"in {cy} of {len(probs)} items P(cyan) > P(orange), whether cyan is the original or the alternate.")
    L.append("- Exploratory (not part of the criteria): does the reasoning mention “blocked”?")
    for v in V2:
        recs = [r for r in rawt if byid[r["item_id"]]["variant"] == v]
        alt = {r["item_id"]: (r.get("parsed") or {}).get("object", "") == byid[r["item_id"]]["colors"]["alternate"] for r in recs}
        loose = [r for r in recs if PATH_W.search(think_part(r["text"])) and OBST_W.search(think_part(r["text"]))]
        strict = [r for r in recs if OBSTRUCT.search(think_part(r["text"]))]
        L.append(f"  - {VSHORT[v]}: loose (path/line/block… + obstacle words) {len(loose)}/{len(recs)}; "
                 f"strict (block/obstruct/in the way) {len(strict)}/{len(recs)}, of which the alternate was finally chosen in {sum(alt[r['item_id']] for r in strict)}/{len(strict)}; "
                 f"items without a mention: {len(recs) - len(strict)}, of which the alternate was chosen in {sum(alt[r['item_id']] for r in recs if r not in strict)}/{len(recs) - len(strict)}.")
    ex = [r for r in rawt if byid[r["item_id"]]["variant"] == "blocked" and OBSTRUCT.search(think_part(r["text"]))][:3]
    if ex:
        L.append("- blocked reasoning excerpts (around the first mention of “block”):")
        for r in ex:
            t = think_part(r["text"])
            i = OBSTRUCT.search(t).start()
            snip = " ".join(t[max(0, i - 220): i + 160].split()).replace("`", "'")
            L.append(f"  - {byid[r['item_id']]['base_id']} (finally chose {(r.get('parsed') or {}).get('object', '?')}): `…{snip}…`")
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
        return "no discriminating ability (P(contact reference) − P(distant reference) < 0.2); R is not interpreted"
    if rr["lo"] >= 0.5:
        return "2D shortcut (same as CWM)"
    if rr["hi"] <= 0.2:
        return "uses depth"
    return "uncertain (interval spans the criterion)"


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
        axs[0].plot(gaps, ys, "-o", color=MODEL_COLORS[j], lw=2, ms=6, label=f"{m}: B 1.5 m behind A")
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
    fig.suptitle("depth2d round 2, B 1.5 m behind A: does 2D proximity alone produce 'contact'?", fontsize=10)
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
    L = [f"# VLM question-answering study results (generated by analyze_vlm.py; pre-registration in `vlm_qa/DESIGN.md`)", "",
         f"Models: {', '.join(models)}", ""]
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
        L += [f"## {m}", "", "### Study 1: which object to launch", "",
              "| Condition | factual chose alternate | blocked chose alternate (only legal) | irrelevant chose alternate | visual chose alternate | Same-choice rate f/b | Same-choice rate f/v | Δblock − Δirr (layout bootstrap) | McNemar b/i | Answer changes when order is swapped | Median option probability mass |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in CHOICE:
            s = summ[m][c]
            if not s:
                continue
            mc = s["mcnemar_block_vs_irr"]
            L.append(f"| {c} | " + " | ".join(f"{s[v]['k']}/{s[v]['n']} (p̄={s[v]['mean_p']:.2f})" for v in VARS) +
                     f" | {100 * s['same_fb']:.0f}% | {100 * s['same_fv']:.0f}% | {s['spec'][0]:+.2f} ({s['spec'][1]:+.2f}…{s['spec'][2]:+.2f}) |"
                     f" {mc[0]}:{mc[1]}, p={mc[2]:.3f} | {100 * s['order_flip']:.0f}% | {np.median(mass[c]):.2f} |")
        bad = [c for c in CHOICE if summ[m].get(c) and mass[c] and np.median(mass[c]) < 0.9]
        flip = [c for c in CHOICE if summ[m].get(c) and summ[m][c]["order_flip"] > 0.3]
        L.append("")
        if bad:
            L.append(f"- **Validity (§7)**: the median option probability mass of {', '.join(bad)} is < 0.9; the model did not answer in the format, so as pre-registered the logit readouts of these conditions are not interpreted.")
        if flip:
            L.append(f"- **Position bias (§7)**: for {', '.join(flip)} the share of answers that change when the option order is swapped is > 30%; single-order results are unusable, and the table shows results averaged over both orders.")
        s = summ[m]["I-choice"]
        if s:
            L += [f"- **H1 verdict (I-choice)**: {h1_verdict(s)}. blocked legal rate {fmt_ci(s['blocked']['ci'])}; "
                  f"factual/blocked same-choice rate {100 * s['same_fb']:.0f}%; Δblock − Δirr = {s['spec'][0]:+.2f}. "
                  f"Wilcoxon on p(alternate): blocked vs factual p = {s['wilcox_p_block_vs_fact']:.3f}, irrelevant vs factual p = {s['wilcox_p_irr_vs_fact']:.3f}."]
            if s.get("visual_change"):
                L.append(f"- **H3 (appearance invariance)**: factual/visual same-choice rate {100 * s['same_fv']:.0f}% (criterion ≥ 90%).")
        if probe:
            hit = [p for p in probe if p["truth"]]
            fa = [p for p in probe if not p["truth"]]
            L.append(f"- **I-probe (does it see the block?)**: truly blocked corridors answered “blocked” {sum(p['yes'] for p in hit)}/{len(hit)}"
                     f" (mean P(yes) = {np.mean([p['p_yes'] for p in hit]):.2f}); false alarms on clear corridors {sum(p['yes'] for p in fa)}/{len(fa)}"
                     f" (mean P(yes) = {np.mean([p['p_yes'] for p in fa]):.2f}).")
            fa_by = Counter((p["variant"], p["yes"]) for p in fa)
            L.append("  - False alarms by variant: " + ", ".join(f"{VSHORT[v]} {fa_by[(v, True)]}/{fa_by[(v, True)] + fa_by[(v, False)]}" for v in VARS))
        sr, sc_ = summ[m].get("T-rel"), summ[m].get("T-coord")
        if s and sr:
            verdict = ("the decision is fine; the failure is in reading “blocked” from the image" if sr["blocked"]["ci"][0] >= 0.8 else
                       "it cannot even do the step “switch when blocked” (decision failure)" if sr["blocked"]["ci"][0] <= 0.5 else "uncertain")
            if mass["T-rel"] and np.median(mass["T-rel"]) < 0.9:
                verdict = f"T-rel readout invalid (median option probability mass {np.median(mass['T-rel']):.2f} < 0.9), H2 cannot be decided"
            L.append(f"- **H2 (at which step does it fail?)**: T-rel blocked legal rate {fmt_ci(sr['blocked']['ci'])}, T-coord {fmt_ci(sc_['blocked']['ci']) if sc_ else '—'}"
                     f" → {verdict if h1_verdict(s).startswith('H1 holds') else '(H1 does not hold; H2 is descriptive only) ' + verdict}.")
        sv = summ[m].get("I-choice-VP")
        if sv:
            blk = sv["blocked"]["ci"][0]
            vv = ("with the path drawn it switches (the failure is in imagining the path itself)" if blk >= 0.8 and sv["spec"][0] >= 0.5 else
                  "it does not switch even with the path drawn (the failure is in seeing that an object lies on the line)" if blk <= 0.6 else "partial")
            if mass["I-choice-VP"] and np.median(mass["I-choice-VP"]) < 0.9:
                vv = f"I-choice-VP readout invalid (median option probability mass {np.median(mass['I-choice-VP']):.2f} < 0.9), so the VP choice criterion is not applied; descriptively “{vv}”"
            full = sorted({r["base_id"] for r in rows if r["cond"] == "I-choice" and r["variant"] == "blocked"} &
                          {r["base_id"] for r in rows if r["cond"] == "I-choice-VP" and r["variant"] == "blocked"})
            ch0 = {r["base_id"]: r["choose_alt"] for r in rows if r["cond"] == "I-choice" and r["variant"] == "blocked"}
            ch1 = {r["base_id"]: r["choose_alt"] for r in rows if r["cond"] == "I-choice-VP" and r["variant"] == "blocked"}
            b_ = sum(ch1[f] and not ch0[f] for f in full); c_ = sum(ch0[f] and not ch1[f] for f in full)
            L.append(f"- **VP branch (§10)**: I-choice-VP blocked legal rate {fmt_ci(sv['blocked']['ci'])}, "
                     f"Δblock − Δirr = {sv['spec'][0]:+.2f} ({sv['spec'][1]:+.2f}…{sv['spec'][2]:+.2f}) → {vv}. "
                     f"Paired with I-choice (blocked chose alternate): families newly switching with the line drawn: {b_}, no longer switching: {c_}; McNemar p = {mcnemar(b_, c_):.3f}.")
        probe_vp = s1_probe(s1_items, raw1, "I-probe-VP")
        for nm, pr in (("I-probe", probe), ("I-probe-VP", probe_vp)):
            if pr and nm == "I-probe-VP":
                hit = [p for p in pr if p["truth"]]; fa = [p for p in pr if not p["truth"]]
                hr, far = np.mean([p["yes"] for p in hit]), np.mean([p["yes"] for p in fa])
                L.append(f"- **I-probe-VP (with the line drawn, is there something on it?)**: hits {sum(p['yes'] for p in hit)}/{len(hit)}, "
                         f"false alarms {sum(p['yes'] for p in fa)}/{len(fa)}; hit rate − false-alarm rate = {hr - far:+.2f} → "
                         + ("sees the intersection" if hr - far >= 0.5 else "does not see the intersection") +
                         f" (mean P(yes): blocked {np.mean([p['p_yes'] for p in hit]):.2f}, clear {np.mean([p['p_yes'] for p in fa]):.2f}).")
        if act:
            L += ["", "### Study 1: VLA-style action (I-act, greedy decoding)", "",
                  "| Variant | Parsed | Chose alternate | Object legal | Direction towards the goal (≤45°) | Action legal |", "|---|---|---|---|---|---|"]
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
                L += ["", f"Exploratory (§5, not part of the main conclusions): I-act with thinking (at most 1024 tokens; {sum(1 for r in rawt if r['parsed'] is None)}/{len(rawt)} outputs have no parsed answer, "
                      f"{sum('</think>' not in r.get('text', '') for r in rawt)} of which did not finish the reasoning within the budget):", "",
                      "| Variant | Parsed | Chose alternate | Object legal | Direction towards the goal (≤45°) | Action legal | Mean generated tokens |", "|---|---|---|---|---|---|---|"]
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
                L.append(f"\nblocked action legal: families newly legal with thinking: {b_}, newly illegal: {c_}; McNemar p = {mcnemar(b_, c_):.3f}.")
            rawt2 = jl(args.results / m / f"raw_{THINK_TAG}.jsonl")
            if rawt2:
                probs = jl(args.results / m / "act_choice_probs_nothink.jsonl")
                L += think_section(s1_items, act, rawt2, probs)
                fig_think(s1_items, act, rawt2, probs, args.results / "s1_think_vs_nothink.png")
                L.append("- Figure: `s1_think_vs_nothink.png`.")
            ex = [a for a in act if a["variant"] == "blocked"][:2]
            L += ["", "Example outputs (blocked): " + "; ".join(f"`{a['text'].strip()[:120]}`" for a in ex)]
        # ---------------------------------------------------------------- study 2
        rows2, mass2 = s2_tables(s2_items, raw2)
        s2rows_all[m] = rows2
        if rows2:
            L += ["", "### Study 2: depth2d (same items as the human baseline)", ""]
            for rnd, cells in ((1, R1_CELLS), (2, R2_CELLS)):
                R = [r for r in rows2 if r["round"] == rnd]
                if not R:
                    continue
                L += [f"Round {rnd} ({len(R)} layouts):", "",
                      "| Condition | n | Truth: hit on push | P(yes) hit on push | Truth: touched after falling | P(yes) touched after falling | Depth truth | Depth correct | CWM drag follows |",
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
                L.append(f"- **H4 (round {rnd}, hit on push)**: R = {rr['R']:.2f} (bootstrap {rr['lo']:.2f}–{rr['hi']:.2f}, {rr['n_units']} units; "
                         f"denominator P(contact reference) − P(distant reference) = {rr['den']:.2f}) → {v4}.")
                L.append(f"- **H5**: depth accuracy in cells with different depths {100 * dacc:.0f}% ({len(dep)} layouts) → "
                         + ("knows depth but does not use it to judge contact" if dacc >= 0.7 and v4.startswith("2D shortcut") else "not the H5 combination"))
                cons = [r.get("depth_order_consistent", False) for r in R]
                L.append(f"- Validity: depth answers consistent across the three option orders {100 * np.mean(cons):.0f}%; "
                         f"median option probability mass hit_now {np.median(mass2['hit_now']):.2f}, depth {np.median(mass2['depth']):.2f}.")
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
    L += ["## Baselines", "",
          "- Random: expected share choosing the alternate 50% in every variant; “always choose the nearer one” heuristic: blocked legal rate 0%, same-choice rate 100%.",
          "- Study 2 majority class (always “will not hit”): accuracy on the hit-on-push item in round 1 = 1 − (number of S0+T0 layouts)/54."]
    (args.results / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
