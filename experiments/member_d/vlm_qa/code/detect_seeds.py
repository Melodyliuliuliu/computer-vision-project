"""DESIGN §19 (D_DELIVERY_PLAN.md P1-3): is the modular baseline's greedy result one lucky decode?

§17's closed-vocabulary prompts (c4 on factual / blocked / irrelevant_blocker, c4v on visual_change) on all 52 variants
of A's scenes, sampled with the Qwen3.5 README's instruct-mode settings (run_vlm.py --sampling qwen-instruct:
temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5), five seeds (SEEDS), for Qwen3.5-4B (primary) and
Qwen3.5-0.8B (secondary). Everything downstream is §17's, unchanged: JSON parsing, 0-1000 reading, rule r17, the scan
planner, straight-disc scoring at T = 20 / 30 / 45 deg, and the label-free relation extraction.

Subcommands (run from force-physics-research):
  items     items/detect_seeds_items.jsonl (52 items; prompts and images asserted identical to the greedy c4 / c4v items
            of §15, §16 and §17)
  baseline  the greedy reference (§15 / §16 / §17 outputs) through the same code as `analyze`
  analyze   DESIGN §19 metrics -> results/1207/detect_seeds/ (RESULTS_DETECT_SEEDS.md + CSVs)
            --selftest feeds the greedy outputs in as every "seed": the per-seed numbers must equal §17's
"""
import argparse, collections, json, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_angle import mcnemar, wilson  # noqa: E402
from detect_neutral import audit, oracle_identity_success, parse_dets14  # noqa: E402
from detect_plan import TOLS, load_scene, plan, score  # noqa: E402
from detect_rel import (MODEL_NAME, NONBLOCKED, VARIANTS, box_stats, closed_arm, extract, geometry17, load_common,  # noqa: E402
                        load_runs, rel_prompt, scene_items, score_relations, tag_boxes17, target_xy, v_m1, v_m2, write_csv)

SEEDS = (1207, 1208, 1209, 1210, 1211)
RAW = "raw_s1_detect_seed{}.jsonl"
ITEMS = "detect_seeds_items.jsonl"
MODELS = ("4b", "0.8b")
GREEDY_FILES = ("detect_vocab_items.jsonl", "detect_xmodel_items.jsonl", "detect_rel_items_4b.jsonl", "detect_rel_items_08b.jsonl")


def cmd_items(args):
    src = scene_items(args.items)
    ref = collections.defaultdict(list)          # (base, variant, arm) -> greedy items that used this prompt
    for fname in GREEDY_FILES:
        for it in map(json.loads, open(args.items / fname)):
            ref[(it["base_id"], it["variant"], it["arm"])].append(it)
    out = []
    for b in sorted({b for b, _ in src}):
        for v in VARIANTS:
            s, arm = src[(b, v)], closed_arm(v)
            d = {k: s[k] for k in ("base_id", "variant", "colors", "image", "shape", "legal", "eval_group", "layout_group",
                                   "goal_deg", "study", "expected_initiator")}
            d.update(item_id=f"s1_detectS_{arm}_{b}_{v}", source_item_id=s["item_id"], arm=arm, cond=f"I-detect-seeds-{arm}",
                     kind="gen", prompt=rel_prompt(s["shape"], arm))
            refs = ref[(b, v, arm)]
            assert refs, (b, v, arm)
            for r in refs:          # same image, colours and prompt as every greedy run of this cell
                assert (r["image"], r["colors"], r["prompt"]) == (d["image"], d["colors"], d["prompt"]), (b, v, arm)
            out.append(d)
    assert len(out) == 52 and len({d["item_id"] for d in out}) == 52
    (args.items / ITEMS).write_text("".join(json.dumps(d) + "\n" for d in out))
    n_ref = sum(len(ref[(d["base_id"], d["variant"], d["arm"])]) for d in out)
    print(f"wrote items/{ITEMS} (52 items: c4 on factual / blocked / irrelevant_blocker, c4v on visual_change); "
          f"prompt, image and colours identical to {n_ref} greedy items of §15-§17")


# ---------------------------------------------------------------- shared evaluation (baseline, analyze, selftest)

def evaluate(args, man, recs):
    """recs: [(model, run, item, text)] -> one row per output, every metric of DESIGN §19."""
    rows = []
    for m, run, it, text in recs:
        b, v = it["base_id"], it["variant"]
        orc, goal = load_scene(args.a_package, man, it)
        dets = parse_dets14(text)
        tags = tag_boxes17(dets, it["colors"])
        objs, obst = geometry17(dets, tags)
        role, ang, how = plan(objs, obst, goal, "scan")
        sc = score(orc, goal, role, ang)
        _, au = audit(dets, tags, orc, it["colors"])
        rel = score_relations(extract(dets, target_xy(args.a_package, man, b, v)), orc)
        bx = box_stats(dets, orc)
        oid = oracle_identity_success(dets, tags, orc, goal)
        ok30 = sc["success_T30"]
        fail = "" if ok30 else ("no_boxes" if not dets else "label" if oid else "box")
        rows.append(dict(model=m, run=run, base_id=b, variant=v, n_boxes=len(dets), role=role or "",
                         angle="" if ang is None else round(ang, 2), how=how, **sc, oracle_id_success_T30=oid, failure=fail,
                         obstacle_found=au["obstacle_found"], obstacle_labelled=au["obstacle_labelled"],
                         balls_labelled=au["balls_labelled"],
                         rel_ok=sum(r["correct"] for r in rel),
                         rel_blocked_ok=sum(r["correct"] for r in rel if not r["oracle_clear"]),
                         rel_blocked_n=sum(not r["oracle_clear"] for r in rel),
                         rel_clear_err=sum(not r["correct"] for r in rel if r["oracle_clear"]),
                         rel_clear_n=sum(bool(r["oracle_clear"]) for r in rel),
                         rel_errors=";".join(r["error"] for r in rel if not r["correct"]),
                         loc_err_median=bx["loc_err_median"], n_spurious=bx["n_spurious"], missed=bx["missed"],
                         text_len=len(text)))
    return rows


def summarise(R):
    """Per-run summary of a list of evaluate() rows (one model, one run)."""
    blk = [x for x in R if x["variant"] == "blocked"]
    non = [x for x in R if x["variant"] in NONBLOCKED]
    irr = [x for x in R if x["variant"] == "irrelevant_blocker"]
    le = [x["loc_err_median"] for x in R if x["loc_err_median"] != ""]
    return dict(n=len(R), blk_n=len(blk), blk_alt=sum(x["role"] == "alternate" for x in blk),
                **{f"blk_T{T}": sum(x[f"success_T{T}"] for x in blk) for T in TOLS},
                non_n=len(non), pres=sum(x["role"] == "primary" for x in non), non_T30=sum(x["success_T30"] for x in non),
                rel_ok=sum(x["rel_ok"] for x in R), rel_n=2 * len(R),
                rel_blk=sum(x["rel_blocked_ok"] for x in R), rel_blk_n=sum(x["rel_blocked_n"] for x in R),
                rel_cerr=sum(x["rel_clear_err"] for x in R), rel_clear_n=sum(x["rel_clear_n"] for x in R),
                obst_blk=sum(x["obstacle_labelled"] for x in blk), obst_irr=sum(x["obstacle_labelled"] for x in irr),
                balls=sum(x["balls_labelled"] for x in R), no_boxes=sum(x["n_boxes"] == 0 for x in R),
                loc=round(statistics.median(le), 2) if le else "")


def v_primary(k, n):
    """DESIGN §19 primary verdict: 4B blocked execution (T = 30 deg) pooled over the five seeds (n = 65)."""
    assert n == 65, n
    if k >= 59:
        return "still robust under sampling: the greedy 13/13 is not a lucky single decode"
    if k <= 45:
        return "the greedy 13/13 overstates performance under sampling"
    return "partial: execution drops under sampling"


def load_seed_runs(args, selftest=False):
    """(model, seed) -> [(item, text)]. With selftest every seed is the greedy output (from `load_runs`)."""
    out = {}
    if selftest:
        g = greedy_recs(args)
        for m in MODELS:
            for s in SEEDS:
                out[(m, s)] = [(it, text) for mm, _, it, text in g if mm == m]
        return out
    items = {it["item_id"]: it for it in map(json.loads, open(args.items / ITEMS))}
    for m, d in (("4b", args.seeds4b), ("0.8b", args.seeds08)):
        for s in SEEDS:
            p = d / RAW.format(s)
            if p.exists():
                out[(m, s)] = [(items[r["item_id"]], r.get("text", "")) for r in map(json.loads, open(p))]
    return out


def greedy_recs(args):
    runs = load_runs(args)
    recs = [(m, "greedy", it, text) for (m, a, b, v), (it, text) in sorted(runs.items()) if a == closed_arm(v)]
    assert collections.Counter(m for m, *_ in recs) == {"4b": 52, "0.8b": 52}, collections.Counter(m for m, *_ in recs)
    return recs


def cmd_baseline(args):
    man, _, _ = load_common(args)
    rows = evaluate(args, man, greedy_recs(args))
    for m in MODELS:
        S = summarise([x for x in rows if x["model"] == m])
        print(f"{MODEL_NAME[m]} greedy: blocked choose alternate {S['blk_alt']}/13, execution T20/T30/T45 "
              f"{S['blk_T20']}/{S['blk_T30']}/{S['blk_T45']} of 13; non-blocked keep the original {S['pres']}/39, "
              f"execution {S['non_T30']}/39; relations {S['rel_ok']}/104 (blocked rows {S['rel_blk']}/13, clear rows wrong "
              f"{S['rel_cerr']}/91); obstacle labelled blocked {S['obst_blk']}/13, irrelevant {S['obst_irr']}/13; "
              f"balls labelled {S['balls']}/52; no boxes {S['no_boxes']}; box error median {S['loc']} px")


def cmd_analyze(args):
    man, _, _ = load_common(args)
    runs = load_seed_runs(args, args.selftest)
    greedy = {(x["model"], x["base_id"], x["variant"]): x for x in evaluate(args, man, greedy_recs(args))}
    gtext = {(m, it["base_id"], it["variant"]): text for m, _, it, text in greedy_recs(args)}
    rows = evaluate(args, man, [(m, s, it, text) for (m, s), R in sorted(runs.items()) for it, text in R])
    same_text = collections.Counter()
    for (m, s), R in runs.items():
        same_text[m] += sum(text == gtext[(m, it["base_id"], it["variant"])] for it, text in R)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "detect_seeds_rows.csv", rows)
    by = collections.defaultdict(list)
    for x in rows:
        by[(x["model"], x["run"])].append(x)

    L = ["# DESIGN §19 results: the detection pipeline with 5 sampling seeds (checklist P1-3)", "",
         "Computed with the pre-registered metrics of `vlm_qa/DESIGN.md` §19 by `vlm_qa/code/detect_seeds.py analyze`; per-item data in "
         "`detect_seeds_rows.csv`." + (" **This is the self-test: every \"seed\" is the greedy output.**" if args.selftest else ""), "",
         "## 0. Validity", ""]
    for m in MODELS:
        have = [s for s in SEEDS if (m, s) in runs]
        L.append(f"- {MODEL_NAME[m]}: {len(have)}/5 seeds have outputs; items per seed: "
                 + ", ".join(f"{s} {len(runs[(m, s)])}" for s in have) + ".")
        nb = sum(x["n_boxes"] == 0 for x in rows if x["model"] == m)
        L.append(f"  - outputs with no parsed box: {nb}; outputs identical to the greedy output word for word: {same_text[m]}/{sum(len(runs[(m, s)]) for s in have)}.")
    L.append("")

    # ---- per seed
    L += ["## 1. Per seed", "",
          "| Model | Seed | blocked: chooses alternate | blocked execution T=20° | T=30° | T=45° | other three variants: keeps original | other three: execution T=30° | Relation extraction | "
          "Blocked rows | Clear rows wrong | Obstacle label (blocked / irrelevant) | All three balls named right | Median box error (px) | M2 rule | M1 rule |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    summ = {}
    for m in MODELS:
        g = summarise([x for x in greedy.values() if x["model"] == m])
        L.append(f"| {MODEL_NAME[m]} | greedy (§15–§17) | {g['blk_alt']}/13 | {g['blk_T20']}/13 | {g['blk_T30']}/13 | {g['blk_T45']}/13 | "
                 f"{g['pres']}/39 | {g['non_T30']}/39 | {g['rel_ok']}/104 | {g['rel_blk']}/13 | {g['rel_cerr']}/91 | "
                 f"{g['obst_blk']}/13 / {g['obst_irr']}/13 | {g['balls']}/52 | {g['loc']} | {v_m2(g['pres'], g['blk_T30'])} | "
                 f"{v_m1(g['rel_blk'], g['rel_cerr'])} |")
        for s in SEEDS:
            if (m, s) not in by:
                continue
            S = summ[(m, s)] = summarise(by[(m, s)])
            L.append(f"| {MODEL_NAME[m]} | {s} | {S['blk_alt']}/{S['blk_n']} | {S['blk_T20']}/{S['blk_n']} | {S['blk_T30']}/{S['blk_n']} | "
                     f"{S['blk_T45']}/{S['blk_n']} | {S['pres']}/{S['non_n']} | {S['non_T30']}/{S['non_n']} | {S['rel_ok']}/{S['rel_n']} | "
                     f"{S['rel_blk']}/{S['rel_blk_n']} | {S['rel_cerr']}/{S['rel_clear_n']} | {S['obst_blk']}/13 / {S['obst_irr']}/13 | "
                     f"{S['balls']}/{S['n']} | {S['loc']} | {v_m2(S['pres'], S['blk_T30'])} | {v_m1(S['rel_blk'], S['rel_cerr'])} |")
    L.append("")

    # ---- pooled + primary verdict
    L += ["## 2. Five seeds pooled", "",
          "Wilson intervals treat every run as an independent sample; each family appears 5 times, so the intervals are too narrow and only indicative.", "",
          "| Model | Metric | Pooled | Proportion (Wilson 95%) | Range over seeds |", "|---|---|---|---|---|"]
    pooled = {}
    for m in MODELS:
        ss = [summ[(m, s)] for s in SEEDS if (m, s) in summ]
        if not ss:
            continue
        for key, nkey, name in (("blk_T30", "blk_n", "blocked execution (T=30°)"), ("blk_alt", "blk_n", "blocked: chooses alternate"),
                                ("pres", "non_n", "other three variants: keeps original (Preserve)"), ("non_T30", "non_n", "other three: execution (T=30°)"),
                                ("rel_ok", "rel_n", "relation extraction (per row)"), ("obst_blk", "blk_n", "blocked: obstacle label right")):
            k, n = sum(S[key] for S in ss), sum(S[nkey] for S in ss)
            lo, hi = wilson(k, n)
            pooled[(m, key)] = (k, n)
            L.append(f"| {MODEL_NAME[m]} | {name} | {k}/{n} | {100 * k / n:.0f}% ({100 * lo:.0f}–{100 * hi:.0f}) | "
                     f"{min(S[key] for S in ss)}–{max(S[key] for S in ss)} |")
    L.append("")
    if ("4b", "blk_T30") in pooled and len([s for s in SEEDS if ("4b", s) in summ]) == 5:
        k, n = pooled[("4b", "blk_T30")]
        L += [f"**Pre-registered verdict (4B, blocked execution, T = 30°, five seeds pooled)**: {k}/{n} → **{v_primary(k, n)}**.", ""]
    else:
        L += ["**Pre-registered verdict**: not all five 4B seeds have finished; no verdict yet.", ""]
    if ("0.8b", "blk_T30") in pooled and len([s for s in SEEDS if ("0.8b", s) in summ]) == 5:
        k, n = pooled[("0.8b", "blk_T30")]
        L += [f"The same thresholds applied to the 0.8B (secondary; greedy is 12/13): {k}/{n} → {v_primary(k, n)}.", ""]

    # ---- per family
    L += ["## 3. Stability by family", "",
          "How many of the 5 seeds succeed, per family and variant."]
    for m in MODELS:
        R = [x for x in rows if x["model"] == m]
        if not R:
            continue
        L += ["", f"### {MODEL_NAME[m]}", "",
              "| Variant | 5/5 | 4/5 | 3/5 | 2/5 | 1/5 | 0/5 | Families below 5/5 (successes; greedy outcome) |", "|---|---|---|---|---|---|---|---|"]
        for v in VARIANTS:
            fam = collections.defaultdict(int)
            nrun = collections.Counter()
            for x in R:
                if x["variant"] == v:
                    fam[x["base_id"]] += x["success_T30"]
                    nrun[x["base_id"]] += 1
            dist = collections.Counter(fam.values())
            weak = [f"{b} {k}/{nrun[b]}; greedy {'succeeded' if greedy[(m, b, v)]['success_T30'] else 'failed'}"
                    for b, k in sorted(fam.items()) if k < nrun[b]]
            L.append(f"| {v} | " + " | ".join(str(dist[k]) for k in (5, 4, 3, 2, 1, 0)) + f" | {'; '.join(weak) or 'none'} |")

    # ---- failures
    L += ["", "## 4. Failure types (T = 30°)", "",
          "- `label`: with the model's own boxes but oracle identities the push succeeds, so the failure comes from the labels;",
          "- `box`: fails even with oracle identities (missing, inaccurate or extra boxes);",
          "- `no_boxes`: no box parsed.", "",
          "| Model | Variant | Failures | label | box | no_boxes | Wrong ball | Right ball, push missed |", "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for v in VARIANTS:
            F = [x for x in rows if x["model"] == m and x["variant"] == v and not x["success_T30"]]
            want = "alternate" if v == "blocked" else "primary"
            c = collections.Counter(x["failure"] for x in F)
            L.append(f"| {MODEL_NAME[m]} | {v} | {len(F)} | {c['label']} | {c['box']} | {c['no_boxes']} | "
                     f"{sum(x['role'] != want for x in F)} | {sum(x['role'] == want for x in F)} |")

    # ---- seed vs greedy, paired by family (blocked execution)
    L += ["", "## 5. Paired with greedy by family (blocked execution, T = 30°)", ""]
    for m in MODELS:
        for s in SEEDS:
            if (m, s) not in by:
                continue
            B = {x["base_id"]: x["success_T30"] for x in by[(m, s)] if x["variant"] == "blocked"}
            b10 = sum(greedy[(m, b, "blocked")]["success_T30"] and not ok for b, ok in B.items())
            b01 = sum(ok and not greedy[(m, b, "blocked")]["success_T30"] for b, ok in B.items())
            L.append(f"- {MODEL_NAME[m]} seed {s}: greedy succeeded and sampling failed in {b10} families, the reverse in {b01}, exact McNemar p = {mcnemar(b10, b01):.3g}.")
    L += ["", "## 6. Files", "", "- `detect_seeds_rows.csv`: one row per model × seed × item (plan, score, label audit, relation extraction, boxes)."]
    (out / "RESULTS_DETECT_SEEDS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["items", "baseline", "analyze"])
    ap.add_argument("--a-package", type=Path, default=Path("A_scene_handoff_named"))
    ap.add_argument("--items", type=Path, default=Path("vlm_qa/items"))
    ap.add_argument("--results4b", type=Path, default=Path("vlm_qa/results/1205/qwen3.5-4b"),
                    help="greedy §15 / §17 outputs (4B)")
    ap.add_argument("--results08", type=Path, default=Path("vlm_qa/results/1205/qwen3.5-0.8b"),
                    help="greedy §16 / §17 outputs (0.8B)")
    ap.add_argument("--seeds4b", type=Path, default=Path("vlm_qa/results/1207/qwen3.5-4b"))
    ap.add_argument("--seeds08", type=Path, default=Path("vlm_qa/results/1207/qwen3.5-0.8b"))
    ap.add_argument("--out", type=Path, default=Path("vlm_qa/results/1207/detect_seeds"))
    ap.add_argument("--selftest", action="store_true", help="every seed = the greedy outputs (must reproduce §17)")
    args = ap.parse_args()
    if args.selftest:          # never write a selftest into the real results folder
        args.out = args.out.with_name(args.out.name + "_selftest")
    {"items": cmd_items, "baseline": cmd_baseline, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
