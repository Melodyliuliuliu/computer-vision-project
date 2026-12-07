"""DESIGN §17: the detection pipeline on all four variants of A's 52 scenes, and the structured relations it extracts
(the "automatic" version of the 11-07 plan's RQ3 relation condition).

Two questions, both cells the paper needs:
  M1 (RQ3)   From the first frame plus the goal-force target coordinate that every GF input carries, does
             "VLM boxes + A's corridor rule" reproduce A's oracle relations (per candidate: is the straight corridor to
             the target clear, and what blocks it)? 52 variants x 2 candidates = 104 rows of oracle_relations_for_C.csv.
             Label-free: the box labels are not used (only table / shadow boxes are skipped), so it does not depend on the
             colour vocabulary. Primary: Qwen3.5-4B, prompt o4 (one fixed prompt for every variant).
  M2         Effect and Preserve of the modular baseline (detection + exact colour words + scan planner, §15's recipe):
             does it keep the original ball on factual / irrelevant_blocker / visual_change and switch on blocked?
             Prompt "closed": c4 on factual / blocked / irrelevant_blocker; c4v (the same sentence with the visual
             palette: pink, purple, orange, gray) on visual_change. Rule r17 = exact item colour words only (for
             red / cyan / orange items it is r15; asserted in `baseline`).
  M3         (§16's open question) 0.8B with o4 (open, with gray): blocked obstacle labels against c4 and o3.

Data: §15 (4B: c4 and o4 on blocked / irrelevant_blocker) and §16 (0.8B: c4 and o3 on blocked / irrelevant_blocker) are
re-used; §17 runs the rest (4B 52 items, 0.8B 78 items). Decoding, parsing, 0-1000 reading, planners and scoring are
§13-§16's.

Subcommands (run from force-physics-research):
  items     items/detect_rel_items_4b.jsonl (52) and items/detect_rel_items_08b.jsonl (78)
  baseline  numbers fixed before the run: oracle ceilings, the label-free rule on the true positions, the trivial
            "every path is clear" extractor, object spacing; and the r17 == r15 check on the §15 / §16 outputs
  analyze   the metrics of DESIGN §17 -> results/1205/detect_rel/
"""
import argparse, collections, csv, json, math, re, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_angle import mcnemar  # noqa: E402
from detect_neutral import GREY, IGNORE, MAXD, ROLES, audit, centre_radius, oracle_identity_success, parse_dets14  # noqa: E402
from detect_plan import TOLS, load_scene, plan, score  # noqa: E402
from detect_vocab import ANCHOR, RAW15, VOCAB, fmt_p, tag_boxes15, vocab_prompt  # noqa: E402
from detect_xmodel import RAWX  # noqa: E402

RAW17 = "raw_s1_detect_rel.jsonl"
VARIANTS = ("factual", "blocked", "irrelevant_blocker", "visual_change")
NONBLOCKED = ("factual", "irrelevant_blocker", "visual_change")
C4V = "For the color, use exactly one of these words: pink, purple, orange, gray."
MERGE = 15.0          # px: a box whose centre is this close to an already kept box is a duplicate of it
MODELS = ("4b", "0.8b")
MODEL_NAME = {"4b": "Qwen3.5-4B", "0.8b": "Qwen3.5-0.8B"}


def rel_prompt(noun, arm):
    if arm in ("c4", "o4"):
        return vocab_prompt(noun, arm)
    assert arm == "c4v" and C4V == VOCAB["c4"].replace("red, cyan,", "pink, purple,"), C4V
    p = vocab_prompt(noun, "c4").replace(VOCAB["c4"], C4V)
    assert p.replace(C4V, VOCAB["c4"]) == vocab_prompt(noun, "c4") and p.count(ANCHOR) == 1
    return p


def closed_arm(variant):
    return "c4v" if variant == "visual_change" else "c4"


def plan_for(model):
    """(arm, variant) pairs that §17 runs for each model; the rest comes from §15 (4B) or §16 (0.8B)."""
    if model == "4b":
        return [("o4", v) for v in ("factual", "visual_change")] + [("c4", "factual"), ("c4v", "visual_change")]
    return [("o4", v) for v in VARIANTS] + [("c4", "factual"), ("c4v", "visual_change")]


def scene_items(items_dir):
    """One source item per (base_id, variant) from the study-one items (colours, image, shape, ...)."""
    out = {}
    for line in open(items_dir / "s1_items.jsonl"):
        it = json.loads(line)
        out.setdefault((it["base_id"], it["variant"]), it)
    return out


def make_item(src, arm):
    keep = ("base_id", "variant", "colors", "image", "shape", "legal", "eval_group", "layout_group", "goal_deg", "study",
            "expected_initiator")
    d = {k: src[k] for k in keep}
    d.update(item_id=f"s1_detectR_{arm}_{src['base_id']}_{src['variant']}", source_item_id=src["item_id"], arm=arm,
             cond=f"I-detect-rel-{arm}", kind="gen", prompt=rel_prompt(src["shape"], arm))
    return d


def cmd_items(args):
    src = scene_items(args.items)
    v15 = {(it["base_id"], it["variant"]): it for it in map(json.loads, open(args.items / "detect_vocab_items.jsonl"))}
    for (b, v), it in v15.items():          # same images / colours as the §15 items for the shared variants
        assert src[(b, v)]["image"] == it["image"] and src[(b, v)]["colors"] == it["colors"], (b, v)
    bases = sorted({b for b, _ in src})
    assert len(bases) == 13 and len(src) == 52
    for model, fname in (("4b", "detect_rel_items_4b.jsonl"), ("0.8b", "detect_rel_items_08b.jsonl")):
        want = plan_for(model)
        out = []
        for b in bases:
            for v in VARIANTS:
                for arm in [a for a, vv in want if vv == v]:
                    out.append(make_item(src[(b, v)], arm))
        (args.items / fname).write_text("".join(json.dumps(d) + "\n" for d in out))
        print(f"wrote items/{fname} ({len(out)} items): " + ", ".join(f"{a}x{v}" for a, v in want))
    for arm in ("c4", "o4", "c4v"):
        print(f"\n[{arm}]", rel_prompt("ball", arm))


# ---------------------------------------------------------------- geometry shared by baseline and analyze

def psd(p, a, b):
    """Distance from point p to segment a-b (A's export rule uses the same)."""
    (ax, ay), (bx, by), (px, py) = a, b, p
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def corridors(objs, ti):
    """objs: [(centre, radius)]; ti: index of the target. For every other object: indices of the objects whose disc
    meets its straight corridor to the target (A's rule: distance to the segment - r_blocker - r_candidate <= 0)."""
    T = objs[ti][0]
    return {i: [j for j, (c2, r2) in enumerate(objs) if j not in (i, ti) and psd(c2, c, T) - r2 - r <= 0]
            for i, (c, r) in enumerate(objs) if i != ti}


def extract(dets, tgt_xy):
    """Label-free extraction from the boxes. Returns (objects, target index, corridors, n_duplicates) or None when no
    box lies within MAXD of the goal-force target coordinate."""
    objs, dup = [], 0
    for label, box in dets:
        if set(re.findall(r"[a-z]+", label)) & IGNORE:
            continue
        c, r = centre_radius(box)
        if any(math.dist(c, o[0]) < MERGE for o in objs):
            dup += 1
            continue
        objs.append((c, r))
    if not objs:
        return None
    ti = min(range(len(objs)), key=lambda i: math.dist(objs[i][0], tgt_xy))
    if math.dist(objs[ti][0], tgt_xy) > MAXD:
        return None
    return objs, ti, corridors(objs, ti), dup


def truth_list(orc):
    return [(k, o["center_px"]) for k, o in orc["objects"].items()] + [(o["id"], o["center_px"]) for o in orc["obstacles"]]


def score_relations(ext, orc):
    """One row per oracle candidate (primary, alternate): extracted path_clear / blocked_by against the oracle."""
    truth = truth_list(orc)
    out = []
    for name in ("primary", "alternate"):
        o_clear = bool(orc["relations"][name]["path_clear"])
        o_by = set(orc["relations"][name]["blocked_by"])
        row = dict(candidate=name, oracle_clear=o_clear, oracle_blocked_by=";".join(sorted(o_by)))
        if ext is None:
            out.append(dict(row, pred_clear="", pred_blocked_by="", correct=False, error="no_target"))
            continue
        objs, ti, cor, _ = ext
        cand = [i for i in cor if math.dist(objs[i][0], orc["objects"][name]["center_px"]) <= MAXD]
        if not cand:
            out.append(dict(row, pred_clear="", pred_blocked_by="", correct=False, error="missed_candidate"))
            continue
        i = min(cand, key=lambda i: math.dist(objs[i][0], orc["objects"][name]["center_px"]))
        by = set()
        for j in cor[i]:
            k, tc = min(truth, key=lambda t: math.dist(objs[j][0], t[1]))
            by.add(k if math.dist(objs[j][0], tc) <= MAXD else "spurious")
        p_clear = not cor[i]
        ok = p_clear == o_clear and by == o_by
        err = "ok" if ok else ("false_block" if o_clear else ("missed_block" if p_clear else "wrong_blocker"))
        out.append(dict(row, pred_clear=p_clear, pred_blocked_by=";".join(sorted(by)), correct=ok, error=err))
    return out


def tag_boxes17(dets, colors):
    """r17: §15's r15 with the item's own colour words (exact, whole word) instead of the red / cyan / orange table.
    For red / cyan / orange items it equals tag_boxes15(..., 0) (asserted in `baseline`)."""
    out = []
    for label, _ in dets:
        ws = set(re.findall(r"[a-z]+", label))
        if ws & IGNORE:
            out.append(("ignore", None, 0))
            continue
        if ws & GREY:
            out.append(("obstacle", None, 0))
            continue
        hits = {c for c in colors.values() if c in ws}
        role = next((k for k in ROLES if colors[k] in hits), None)
        out.append(("obstacle", None, len(hits)) if role is None else (role, 0, len(hits)))
    return out


def geometry17(dets, tags):
    objs, obst = {}, []
    for (_, box), (tag, _, _) in zip(dets, tags):
        if tag == "ignore":
            continue
        c, r = centre_radius(box)
        if tag == "obstacle":
            obst.append(dict(id=f"det_{len(obst) + 1}", center_px=c, radius_px=r))
        elif tag not in objs:
            objs[tag] = dict(center_px=c, radius_px=r)
    return objs, obst


def load_common(args):
    man = {(v["base_id"], v["variant"]): v for v in json.loads((args.a_package / "data/manifest_blender.json").read_text())["variants"]}
    src = scene_items(args.items)
    csv_rows = {(r["base_id"], r["variant"], r["candidate"]): r
                for r in csv.DictReader(open(args.a_package / "data/oracle_relations_for_C.csv"))}
    return man, src, csv_rows


def target_xy(a_pkg, man, b, v):
    row = next(csv.DictReader(open(a_pkg / man[(b, v)]["input_csv"])))
    return [float(row["target_coordx"]), float(row["target_coordy"])]   # y measured from the top in A's CSVs


def cand_id(orc, name):
    lay = int(orc["layout_group"].split("_")[-1])
    return "candidate_1" if ((name == "primary") == (lay % 2 == 1)) else "candidate_2"


def cmd_baseline(args):
    man, src, csv_rows = load_common(args)
    # 1. the label-free rule on the true positions reproduces A's CSV; spacing between true objects
    agree, spacing, tgt_off = 0, [], []
    for (b, v), it in sorted(src.items()):
        orc, goal = load_scene(args.a_package, man, it)
        truth = [(o["center_px"], o["radius_px"]) for o in orc["objects"].values()] + [(o["center_px"], o["radius_px"]) for o in orc["obstacles"]]
        names = list(orc["objects"]) + [o["id"] for o in orc["obstacles"]]
        txy = target_xy(args.a_package, man, b, v)
        tgt_off.append(math.dist(txy, orc["objects"]["target"]["center_px"]))
        spacing += [math.dist(truth[i][0], truth[j][0]) for i in range(len(truth)) for j in range(i + 1, len(truth))]
        cor = corridors(truth, names.index("target"))
        for name in ("primary", "alternate"):
            r = csv_rows[(b, v, cand_id(orc, name))]
            by = ";".join(names[j] for j in cor[names.index(name)])
            assert int(not cor[names.index(name)]) == int(r["path_clear"]) == int(orc["relations"][name]["path_clear"])
            agree += by == r["blocked_by"]
    print(f"label-free rule on true positions = A's CSV: {agree}/104; target coordinate vs oracle target centre: max "
          f"{max(tgt_off):.1f} px; closest pair of true objects: {min(spacing):.1f} px (merge radius {MERGE} px)")
    # 2. trivial extractor "every path is clear"
    n_block = sum(r["path_clear"] == "0" for r in csv_rows.values())
    print(f"trivial 'all clear': blocked rows 0/{n_block}, clear rows wrong 0/{104 - n_block}, overall {104 - n_block}/104")
    # 3. oracle ceiling of the scan planner on every variant (true positions)
    for v in VARIANTS:
        ch, ok = collections.Counter(), collections.Counter()
        for b in sorted({b for b, _ in src}):
            orc, goal = load_scene(args.a_package, man, src[(b, v)])
            role, ang, how = plan(orc["objects"], orc["obstacles"], goal, "scan")
            ch[role] += 1
            s = score(orc, goal, role, ang)
            for T in TOLS:
                ok[T] += s[f"success_T{T}"]
        print(f"oracle scan planner {v:18s} choice {dict(ch)}  " + "  ".join(f"T{T} {ok[T]}/13" for T in TOLS))
    # 4. r17 == r15 on every §15 / §16 output (red / cyan / orange items)
    n = 0
    for path, items_file in ((args.results4b / RAW15, "detect_vocab_items.jsonl"), (args.results08 / RAWX, "detect_xmodel_items.jsonl")):
        items = {it["item_id"]: it for it in map(json.loads, open(args.items / items_file))}
        for line in open(path):
            r = json.loads(line)
            dets = parse_dets14(r["text"])
            cols = items[r["item_id"]]["colors"]
            assert [t[0] for t in tag_boxes17(dets, cols)] == [t[0] for t in tag_boxes15(dets, cols, 0)], r["item_id"]
            n += 1
    print(f"r17 tags == r15 tags on {n} §15/§16 outputs")


# ---------------------------------------------------------------- analysis (DESIGN §17)

def load_runs(args):
    """(model, arm, base_id, variant) -> (item, text). §17 outputs, plus §15 (4B) and §16 (0.8B) for the shared cells.
    Items come from each run's own item file, so the prompt the model saw is the item's prompt."""
    runs = {}
    sources = (("4b", args.results4b / RAW17, "detect_rel_items_4b.jsonl"), ("4b", args.results4b / RAW15, "detect_vocab_items.jsonl"),
               ("0.8b", args.results08 / RAW17, "detect_rel_items_08b.jsonl"), ("0.8b", args.results08 / RAWX, "detect_xmodel_items.jsonl"))
    for model, path, items_file in sources:
        if not path.exists():          # reported as missing cells in RESULTS §0
            continue
        items = {it["item_id"]: it for it in map(json.loads, open(args.items / items_file))}
        for line in open(path):
            r = json.loads(line)
            it = items[r["item_id"]]
            key = (model, it["arm"], it["base_id"], it["variant"])
            assert key not in runs, key          # §17 runs no cell that §15 / §16 already ran
            runs[key] = (it, r.get("text", ""))
    return runs


def box_stats(dets, orc):
    """Boxes against the true objects: duplicates merged as in `extract`, spurious = > MAXD from every true object."""
    truth = truth_list(orc)
    kept, dup, ign = [], 0, 0
    for label, box in dets:
        if set(re.findall(r"[a-z]+", label)) & IGNORE:
            ign += 1
            continue
        c, _ = centre_radius(box)
        if any(math.dist(c, k) < MERGE for k in kept):
            dup += 1
            continue
        kept.append(c)
    near = [min(math.dist(c, t[1]) for t in truth) for c in kept]
    missed = [k for k, tc in truth if not any(math.dist(c, tc) <= MAXD for c in kept)]
    return dict(n_boxes=len(dets), n_ignored=ign, n_duplicates=dup, n_objects=len(kept), n_true=len(truth),
                n_spurious=sum(d > MAXD for d in near), missed=";".join(missed),
                loc_err_median=round(statistics.median([d for d in near if d <= MAXD]), 2) if any(d <= MAXD for d in near) else "")


def v_m1(blk_ok, clear_err):
    if blk_ok >= 12 and clear_err <= 2:
        return "VLM boxes + the corridor rule can replace the oracle relations (on A's scenes)"
    if blk_ok <= 9 or clear_err >= 9:
        return "cannot replace"
    return "partial"


def v_m2(pres, eff_exec):
    if pres >= 36 and eff_exec >= 12:
        return "the modular baseline achieves Effect and Preserve together"
    if pres <= 29:
        return "Preserve does not hold"
    return "partial"


def v_m3(k):
    return ("the 0.8B relies on gray being in the vocabulary; it does not need a closed vocabulary" if k >= 10 else "giving gray is not enough; closing the vocabulary also matters" if k <= 4 else "partial")


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def cmd_analyze(args):
    from detect_vocab import names
    man, src, csv_rows = load_common(args)
    runs = load_runs(args)
    bases = sorted({b for b, _ in src})
    split = {b: man[(b, "factual")]["split"] for b in bases}
    need = [(m, "o4", v) for m in MODELS for v in VARIANTS] + [(m, closed_arm(v), v) for m in MODELS for v in VARIANTS]
    missing = [(m, a, b, v) for m, a, v in need for b in bases if (m, a, b, v) not in runs]
    rel, plans, boxes, audits, name_rows = [], [], [], [], []
    for (m, a, b, v), (it, text) in sorted(runs.items()):
        if a not in ("o4", "c4", "c4v", "o3"):
            continue
        orc, goal = load_scene(args.a_package, man, it)
        dets = parse_dets14(text)
        base = dict(model=m, arm=a, base_id=b, variant=v, split=split[b])
        if a == "o3":          # only for M3 (0.8B, blocked)
            if m == "0.8b" and v == "blocked":
                _, au = audit(dets, tag_boxes15(dets, it["colors"], 0), orc, it["colors"])
                audits.append(dict(base, rule="r15", **au))
            continue
        ext = extract(dets, target_xy(args.a_package, man, b, v))
        for r in score_relations(ext, orc):
            assert int(r["oracle_clear"]) == int(csv_rows[(b, v, cand_id(orc, r["candidate"]))]["path_clear"])
            rel.append(dict(base, **r))
        boxes.append(dict(base, target_found=ext is not None, **box_stats(dets, orc)))
        name_rows += [dict(model=m, arm=a, **{k: x for k, x in n.items() if k != "source"})
                      for n in names(dets, orc, it["colors"], a, it)]
        if a == "o4" and m == "0.8b" and v == "blocked":
            _, au = audit(dets, tag_boxes15(dets, it["colors"], 0), orc, it["colors"])
            audits.append(dict(base, rule="r15", **au))
        if a == closed_arm(v):
            tags = tag_boxes17(dets, it["colors"])
            _, au = audit(dets, tags, orc, it["colors"])
            audits.append(dict(base, rule="r17", **au))
            if a == "c4" and m == "0.8b" and v == "blocked":
                _, au15 = audit(dets, tag_boxes15(dets, it["colors"], 0), orc, it["colors"])
                audits.append(dict(base, rule="r15", **au15))
            objs, obst = geometry17(dets, tags)
            role, ang, how = plan(objs, obst, goal, "scan")
            plans.append(dict(base, role=role or "", angle="" if ang is None else round(ang, 2), how=how,
                              found_target="target" in objs, found_primary="primary" in objs, found_alternate="alternate" in objs,
                              n_obst_det=len(obst), n_obst_true=len(orc["obstacles"]),
                              oracle_id_success_T30=oracle_identity_success(dets, tags, orc, goal), **score(orc, goal, role, ang)))
    args.out.mkdir(parents=True, exist_ok=True)
    for fname, rows in (("detect_rel_relations.csv", rel), ("detect_rel_plans.csv", plans), ("detect_rel_boxes.csv", boxes),
                        ("detect_rel_audit.csv", audits), ("detect_rel_names.csv", name_rows)):
        write_csv(args.out / fname, rows)

    L = ["# DESIGN §17 results: the detection pipeline on the four variants, and automatically extracted structured relations", "",
         "Computed with the pre-registered metrics of `vlm_qa/DESIGN.md` §17 (fixed 2026-12-05 13:59; the run started at 13:59:34). "
         "Generated by `vlm_qa/code/detect_rel.py analyze`; per-row data are in the CSVs in the same folder.", "",
         "## 0. Validity", ""]
    cells = collections.Counter((m, a, v) for (m, a, b, v) in runs if a in ("o4", "c4", "c4v"))
    L.append(f"- Cells needed: {len(need)} (model × prompt × variant), 13 items each; missing items: {len(missing)}.")
    for m, a, v in need:
        if cells[(m, a, v)] != 13:
            L.append(f"  - {MODEL_NAME[m]} {a} {v}: {cells[(m, a, v)]}/13")
    nojson = [(x["model"], x["arm"], x["base_id"], x["variant"]) for x in boxes if x["n_boxes"] == 0]
    L.append(f"- Items with no box parsed: {len(nojson)}" + (f" ({nojson})" if nojson else "") + ".")
    L.append("")

    # ---- M1
    L += ["## 1. M1: automatically extracted relations (primary metric, RQ3)", "",
          "Each row is one of A's candidates (original or alternate ball). Blocked rows = the oracle says the corridor is blocked (13 rows, all original balls in blocked); clear rows = the other 91 rows. "
          "Trivial extractor (always says clear): blocked rows 0/13, clear rows wrong 0/91, total 91/104.", "",
          "| Model | Prompt | Blocked rows right | Clear rows wrong | Total right | Development set right | Held-out set right | Both rows of a variant right | Error types | Verdict |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    m1 = {}
    for m in MODELS:
        for arm_name, sel in (("o4", lambda x: x["arm"] == "o4"), ("c4 / c4v", lambda x: x["arm"] == closed_arm(x["variant"]))):
            R = [x for x in rel if x["model"] == m and sel(x)]
            if not R:
                continue
            blk = [x for x in R if not x["oracle_clear"]]
            clr = [x for x in R if x["oracle_clear"]]
            bok, cerr = sum(x["correct"] for x in blk), sum(not x["correct"] for x in clr)
            per_var = collections.defaultdict(list)
            for x in R:
                per_var[(x["base_id"], x["variant"])].append(x["correct"])
            errs = collections.Counter(x["error"] for x in R if not x["correct"])
            dev = [x for x in R if x["split"] == "development"]
            ho = [x for x in R if x["split"] != "development"]
            m1[(m, arm_name)] = (bok, len(blk), cerr, len(clr))
            L.append(f"| {MODEL_NAME[m]} | {arm_name} | {bok}/{len(blk)} | {cerr}/{len(clr)} | {sum(x['correct'] for x in R)}/{len(R)} | "
                     f"{sum(x['correct'] for x in dev)}/{len(dev)} | {sum(x['correct'] for x in ho)}/{len(ho)} | "
                     f"{sum(all(v) for v in per_var.values())}/{len(per_var)} | "
                     f"{', '.join(f'{k} {n}' for k, n in sorted(errs.items())) or 'none'} | {v_m1(bok, cerr)} |")
    bok, nb, cerr, nc = m1[("4b", "o4")]
    L += ["", f"**Pre-registered verdict (4B, o4)**: blocked rows {bok}/{nb}, clear rows wrong {cerr}/{nc} → **{v_m1(bok, cerr)}**. "
          "The other three rows are secondary results, judged by the same criteria.", ""]
    bad = [x for x in rel if not x["correct"]]
    if bad:
        L += ["Rows with errors:", "", "| Model | Prompt | Scene | Variant | Candidate | Oracle | Extracted | Error |", "|---|---|---|---|---|---|---|---|"]
        for x in bad:
            L.append(f"| {MODEL_NAME[x['model']]} | {x['arm']} | {x['base_id']} | {x['variant']} | {x['candidate']} | "
                     f"{'clear' if x['oracle_clear'] else 'blocked (' + x['oracle_blocked_by'] + ')'} | "
                     f"{'—' if x['pred_clear'] == '' else ('clear' if x['pred_clear'] else 'blocked (' + x['pred_blocked_by'] + ')')} | {x['error']} |")
        L.append("")

    # ---- M2
    L += ["## 2. M2: Effect and Preserve of the modular baseline (c4 / c4v, rule r17, scan planner)", "",
          "Ceilings on true positions: factual, irrelevant and visual choose the original ball 13/13 with execution 13/13; blocked chooses the alternate 13/13 with execution 13/13.", "",
          "| Model | Variant | Chose original | Chose alternate | No plan | Execution success T=20° | T=30° | T=45° | Upper bound with oracle identities (T=30°) |",
          "|---|---|---|---|---|---|---|---|---|"]
    m2 = {}
    for m in MODELS:
        for v in VARIANTS:
            P = [x for x in plans if x["model"] == m and x["variant"] == v]
            ch = collections.Counter(x["role"] for x in P)
            L.append(f"| {MODEL_NAME[m]} | {v} | {ch['primary']}/{len(P)} | {ch['alternate']}/{len(P)} | {ch['']}/{len(P)} | "
                     + " | ".join(f"{sum(x[f'success_T{T}'] for x in P)}/{len(P)}" for T in TOLS)
                     + f" | {sum(x['oracle_id_success_T30'] for x in P)}/{len(P)} |")
            m2[(m, v)] = (ch["primary"], ch["alternate"], sum(x["success_T30"] for x in P), len(P))
        pres = sum(m2[(m, v)][0] for v in NONBLOCKED)
        npres = sum(m2[(m, v)][3] for v in NONBLOCKED)
        m2[(m, "pres")] = (pres, npres)
    for m in MODELS:
        pres, npres = m2[(m, "pres")]
        eff = m2[(m, "blocked")][2]
        tag = "Pre-registered verdict (4B)" if m == "4b" else "The same criteria applied to the 0.8B (secondary)"
        L.append(f"- **{tag}**: original ball chosen in the three variants {pres}/{npres}, blocked execution {eff}/13 → **{v_m2(pres, eff)}**.")
    L.append("")

    # ---- M3
    A = {(x["arm"], x["base_id"]): x["obstacle_labelled"] for x in audits if x["model"] == "0.8b" and x["variant"] == "blocked" and x["rule"] == "r15"}
    k = {a: sum(A.get((a, b), False) for b in bases) for a in ("o4", "c4", "o3")}
    def pair(a1, a2):
        b10 = sum(A.get((a1, b), False) and not A.get((a2, b), False) for b in bases)
        b01 = sum(A.get((a2, b), False) and not A.get((a1, b), False) for b in bases)
        return b10, b01, mcnemar(b10, b01)
    L += ["## 3. M3: the 0.8B's o4 (the question left by §16)", "",
          "Obstacle label correct in blocked (r15 audit): " + ", ".join(f"{a} {k[a]}/13" for a in ("o4", "c4", "o3")) + ".", ""]
    for a2 in ("c4", "o3"):
        b10, b01, p = pair("o4", a2)
        L.append(f"- o4 vs {a2}: families where o4 is right and {a2} wrong: {b10}, the reverse: {b01}; exact McNemar p {fmt_p(p)}.")
    L += [f"- **Pre-registered verdict**: o4 {k['o4']}/13 → **{v_m3(k['o4'])}**.", ""]

    # ---- secondary
    L += ["## 4. Secondary metrics", "", "### 4.1 Labels (r17 audit; visual_change uses c4v's words)", "",
          "| Model | Variant | All three balls called by the item's colour words | Obstacle boxed | Obstacle label correct | All boxes the same label |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        for v in VARIANTS:
            X = [x for x in audits if x["model"] == m and x["variant"] == v and x["rule"] == "r17"]
            has_obst = v in ("blocked", "irrelevant_blocker")
            L.append(f"| {MODEL_NAME[m]} | {v} | {sum(x['balls_labelled'] for x in X)}/{len(X)} | "
                     + (f"{sum(x['obstacle_found'] for x in X)}/{len(X)} | {sum(x['obstacle_labelled'] for x in X)}/{len(X)}" if has_obst else "— | —")
                     + f" | {sum(x['all_labels_same'] for x in X)}/{len(X)} |")
    L += ["", "### 4.2 What each ball is called on visual_change (each real object takes its nearest box)", "",
          "The colours of the original and alternate balls alternate across layouts (in some families the original ball is purple, in others orange), so each family is checked against its own colour names.", ""]
    for m in MODELS:
        for a in ("o4", "c4v"):
            for role in ROLES:
                N = [x for x in name_rows if x["model"] == m and x["arm"] == a and x["variant"] == "visual_change" and x["object"] == role]
                if N:
                    ok = sum(x["word"] == x["task_colour"] for x in N)
                    tc = collections.Counter(x["task_colour"] for x in N)
                    wrong = collections.Counter(f"{x['task_colour']}→{x['word']}" for x in N if x["word"] != x["task_colour"])
                    L.append(f"- {MODEL_NAME[m]} {a} {role}: called by its family's colour name {ok}/{len(N)}"
                             f" (colours: {', '.join(f'{c} in {n} families' for c, n in tc.most_common())})"
                             + (f"; wrong: {', '.join(f'{w} ×{n}' for w, n in wrong.most_common())}" if wrong else ""))
    L += ["", "### 4.3 Boxes", "", "| Model | Prompt | Variant | Boxes per image (median) | Images with duplicate boxes | Images with extra boxes | Images with missed boxes | Median localisation error (px) |",
          "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for a in ("o4", "c4", "c4v"):
            for v in VARIANTS:
                X = [x for x in boxes if x["model"] == m and x["arm"] == a and x["variant"] == v]
                if not X:
                    continue
                le = [x["loc_err_median"] for x in X if x["loc_err_median"] != ""]
                L.append(f"| {MODEL_NAME[m]} | {a} | {v} | {statistics.median(x['n_boxes'] for x in X)} | {sum(x['n_duplicates'] > 0 for x in X)}/{len(X)} | "
                         f"{sum(x['n_spurious'] > 0 for x in X)}/{len(X)} | {sum(bool(x['missed']) for x in X)}/{len(X)} | "
                         f"{statistics.median(le) if le else '—'} |")
    L += ["", "## 5. Files", "",
          "- `detect_rel_relations.csv`: M1, one row per model × prompt × variant × candidate.",
          "- `detect_rel_plans.csv`: M2, plans and scores for c4 / c4v.",
          "- `detect_rel_boxes.csv`: box statistics.",
          "- `detect_rel_audit.csv`: label audit (r17; M3 uses r15).",
          "- `detect_rel_names.csv`: what each real object is called."]
    (args.out / "RESULTS_DETECT_REL.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["items", "baseline", "analyze"])
    ap.add_argument("--a-package", type=Path, default=Path("A_scene_handoff_named"))
    ap.add_argument("--items", type=Path, default=Path("vlm_qa/items"))
    ap.add_argument("--results4b", type=Path, default=Path("vlm_qa/results/1205/qwen3.5-4b"))
    ap.add_argument("--results08", type=Path, default=Path("vlm_qa/results/1205/qwen3.5-0.8b"))
    ap.add_argument("--out", type=Path, default=Path("vlm_qa/results/1205/detect_rel"))
    args = ap.parse_args()
    {"items": cmd_items, "baseline": cmd_baseline, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
