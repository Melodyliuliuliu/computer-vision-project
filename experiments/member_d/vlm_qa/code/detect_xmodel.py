"""DESIGN §16: does "listing the objects in the detection prompt induces obstacle mislabels" replicate on a second model?

§13-§15 (Qwen3.5-4B only): with the prompt that lists the objects (§13) the obstacle was labelled correctly in 4/13
blocked families; with the same three colour words but no object list (§15 o3) 13/13 (paired 9 vs 0, p = 0.004).
§16 runs the same four prompts, verbatim, on Qwen3.5-0.8B (same family and grounding format; the only other local model
that emits bbox_2d boxes):
  s13  §13, lists the objects            (prompt copied from items/detect_items.jsonl)
  s14  §14, neutral                      (items/detect_neutral_items.jsonl)
  o3   §15 o3, red / cyan / orange, open  (items/detect_vocab_items.jsonl)
  c4   §15 c4, closed four words          (items/detect_vocab_items.jsonl)
Primary: blocked obstacle labels (r15 audit), o3 against s13, on the 0.8B. Decoding, parsing, rules (r15 primary, r14
secondary), planners and scoring are those of §15 (detect_vocab.collect).

Subcommands (run from force-physics-research):
  smoke-items  2 factual first frames (not in the test set) x {s13, o3} -> items/detect_xmodel_smoke_items.jsonl
  smoke-check  format and coordinate convention of the smoke outputs (0-1000 vs pixel reading)
  items        the 26 test first frames x 4 prompts = 104 items, interleaved by image -> items/detect_xmodel_items.jsonl
  baseline     the 4B's numbers for the same four prompts (from §13-§15 outputs; written into DESIGN §16 before the run)
  analyze      the metrics of DESIGN §16 -> results/1205/detect_xmodel/
"""
import argparse, collections, csv, json, math, re, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_angle import mcnemar, wilson  # noqa: E402
from detect_neutral import MAXD, RAW13, RAW14, centre_radius, parse_dets14  # noqa: E402
from detect_plan import H, TOLS, W, load_scene  # noqa: E402
from detect_vocab import RAW15, collect, fmt_p, load_all  # noqa: E402

RAWX, RAWS = "raw_s1_detect_xmodel.jsonl", "raw_s1_detect_xmodel_smoke.jsonl"
ARMS = ("s13", "s14", "o3", "c4")
NAME = {"s13": "§13 listed objects", "s14": "§14 neutral", "o3": "§15 o3 open 3 words", "c4": "§15 c4 closed 4 words"}
MODELS = ("4b", "0.8b")
SMOKE_BASES = ("scene_01", "scene_06")


def prompt_sources(items_dir):
    """arm -> {(base_id, variant): item} with the exact prompts the 4B saw."""
    src = {"s13": [json.loads(l) for l in open(items_dir / "detect_items.jsonl")],
           "s14": [json.loads(l) for l in open(items_dir / "detect_neutral_items.jsonl")]}
    v = [json.loads(l) for l in open(items_dir / "detect_vocab_items.jsonl")]
    src.update(o3=[it for it in v if it["arm"] == "o3"], c4=[it for it in v if it["arm"] == "c4"])
    return {arm: {(it["base_id"], it["variant"]): it for it in its} for arm, its in src.items()}


def make_item(it, arm, variant, image, tag):
    keep = ("base_id", "colors", "shape", "legal", "eval_group", "layout_group", "goal_deg", "study", "source_item_id", "prompt")
    d = {k: it[k] for k in keep}
    d.update(variant=variant, image=image, item_id=f"s1_{tag}_{arm}_{it['base_id']}_{variant}", arm=arm,
             cond=f"I-{tag}-{arm}", kind="gen", prompt_from=it["item_id"])
    return d


def cmd_smoke_items(args):
    src = prompt_sources(args.items)
    man = {(v["base_id"], v["variant"]): v for v in json.loads((args.a_package / "data/manifest_blender.json").read_text())["variants"]}
    out = []
    for base in SMOKE_BASES:
        for arm in ("s13", "o3"):
            it = src[arm][(base, "blocked")]
            image = str((args.a_package / man[(base, "factual")]["input_png"]).resolve())
            out.append(make_item(it, arm, "factual", image, "detectXsmoke"))
    p = args.items / "detect_xmodel_smoke_items.jsonl"
    p.write_text("".join(json.dumps(d) + "\n" for d in out))
    print(f"wrote {p} ({len(out)} items): " + ", ".join(d["item_id"] for d in out))


def cmd_smoke_check(args):
    man = {(v["base_id"], v["variant"]): v for v in json.loads((args.a_package / "data/manifest_blender.json").read_text())["variants"]}
    items = {json.loads(l)["item_id"]: json.loads(l) for l in open(args.items / "detect_xmodel_smoke_items.jsonl")}
    for line in open(args.smoke_dir / RAWS):
        r = json.loads(line)
        it = items[r["item_id"]]
        orc, _ = load_scene(args.a_package, man, it)
        truth = [o["center_px"] for o in orc["objects"].values()] + [o["center_px"] for o in orc["obstacles"]]
        dets = parse_dets14(r["text"])
        d1000 = [min(math.dist(centre_radius(b)[0], t) for t in truth) for _, b in dets]
        dpx = [min(math.dist([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], t) for t in truth) for _, b in dets]
        print(f"{r['item_id']}: n_gen {r.get('n_gen')}, {r['sec']} s, {len(dets)} boxes; labels {[l for l, _ in dets]}")
        if dets:
            print(f"   centre -> nearest true object: 0-1000 reading median {statistics.median(d1000):.1f} px (max {max(d1000):.1f}); "
                  f"pixel reading median {statistics.median(dpx):.1f} px (max {max(dpx):.1f})")
        print("   text:", r["text"][:300].replace("\n", " "))


def cmd_items(args):
    src = prompt_sources(args.items)
    base13 = [json.loads(l) for l in open(args.items / "detect_items.jsonl")]
    out = []
    for it13 in base13:
        for arm in ARMS:
            it = src[arm][(it13["base_id"], it13["variant"])]
            assert it["image"] == it13["image"]
            out.append(make_item(it, arm, it13["variant"], it13["image"], "detectX"))
    p = args.items / "detect_xmodel_items.jsonl"
    p.write_text("".join(json.dumps(d) + "\n" for d in out))
    print(f"wrote {p} ({len(out)} items)")
    for arm in ARMS:
        ps = {d["prompt"] for d in out if d["arm"] == arm}
        print(f"[{arm}] {len(ps)} distinct prompt(s); e.g. {sorted(ps)[0][:150]}...")


def load_4b(args, man, items13, items14, orows):
    """The 4B's rows / audits / names for the four prompts, as in detect_vocab (rules r15 and r14)."""
    r13, a13, n13, _ = collect(args.results4b_1204 / RAW13, items13, man, args.a_package, orows, lambda it: "s13")
    r14, a14, n14, _ = collect(args.results4b_1205 / RAW14, items14, man, args.a_package, orows, lambda it: "s14")
    items15 = [json.loads(l) for l in open(args.items / "detect_vocab_items.jsonl")]
    items15 = [it for it in items15 if it["arm"] in ("o3", "c4")]
    r15, a15, n15, _ = collect(args.results4b_1205 / RAW15, items15, man, args.a_package, orows, lambda it: it["arm"])
    tag = lambda X: [dict(model="4b", **x) for x in X]  # noqa: E731
    return tag(r13 + r14 + r15), tag(a13 + a14 + a15), tag(n13 + n14 + n15)


def summarize(rows, audits, model, arm, var="blocked"):
    R = lambda rule: [r for r in rows if r["model"] == model and r["source"] == arm and r["rule"] == rule and r["planner"] == "scan"  # noqa: E731
                      and r["variant"] == var]
    A = [a for a in audits if a["model"] == model and a["source"] == arm and a["rule"] == "r15" and a["variant"] == var]
    return dict(n=len(A), obstacle_found=sum(a["obstacle_found"] for a in A), obstacle_labelled=sum(a["obstacle_labelled"] for a in A),
                balls_labelled=sum(a["balls_labelled"] for a in A), exec_r15=sum(r["success_T30"] for r in R("r15")),
                exec_r14=sum(r["success_T30"] for r in R("r14")), oracle_id=sum(a["oracle_id_success_T30"] for a in A))


def cmd_baseline(args):
    man, items13, items14, orows = load_all(args)
    rows, audits, _ = load_4b(args, man, items13, items14, orows)
    print("| Prompt | Variant | Obstacle boxed | Obstacle label correct | All three balls called by the original words | Execution (r15) | Execution (r14) | Upper bound with oracle identities |")
    print("|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        for var in ("blocked", "irrelevant_blocker"):
            s = summarize(rows, audits, "4b", arm, var)
            print(f"| {NAME[arm]} | {var} | {s['obstacle_found']}/{s['n']} | {s['obstacle_labelled']}/{s['n']} | {s['balls_labelled']}/{s['n']} | "
                  f"{s['exec_r15']}/{s['n']} | {s['exec_r14']}/{s['n']} | {s['oracle_id']}/{s['n']} |")


def paired(audits, model, arm_a, arm_b, key, var="blocked"):
    A = {a["base_id"]: a[key] for a in audits if a["model"] == model and a["source"] == arm_a and a["rule"] == "r15" and a["variant"] == var}
    B = {a["base_id"]: a[key] for a in audits if a["model"] == model and a["source"] == arm_b and a["rule"] == "r15" and a["variant"] == var}
    assert set(A) == set(B) and len(A) == 13, (model, arm_a, arm_b, len(A), len(B))
    b, c = sum(A[k] and not B[k] for k in A), sum(B[k] and not A[k] for k in A)
    return sum(A.values()), sum(B.values()), b, c, mcnemar(b, c)


def cmd_analyze(args):
    man, items13, items14, orows = load_all(args)
    rows4, aud4, names4 = load_4b(args, man, items13, items14, orows)
    itemsX = [json.loads(l) for l in open(args.items / "detect_xmodel_items.jsonl")]
    r8, a8, n8, keys8 = collect(args.results08 / RAWX, itemsX, man, args.a_package, orows, lambda it: it["arm"])
    tag = lambda X: [dict(model="0.8b", **x) for x in X]  # noqa: E731
    rows, audits, names = rows4 + tag(r8), aud4 + tag(a8), names4 + tag(n8)
    args.out.mkdir(parents=True, exist_ok=True)
    for fname, data in (("detect_xmodel_rows.csv", rows), ("detect_xmodel_audit.csv", audits), ("detect_xmodel_names.csv", names)):
        with open(args.out / fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    raw8 = [json.loads(l) for l in open(args.results08 / RAWX)]
    n_done = collections.Counter(a["source"] for a in a8 if a["rule"] == "r15")
    S = {(m, arm): summarize(rows, audits, m, arm) for m in MODELS for arm in ARMS}
    md = ["# Detection prompts on a second model (Qwen3.5-0.8B) (DESIGN §16): results", "",
          "- Generated by `code/detect_xmodel.py analyze`; per item: `detect_xmodel_rows.csv`, `detect_xmodel_audit.csv`, `detect_xmodel_names.csv`"
          " (including the 4B's same four prompts; the `model` column tells them apart). The criteria were fixed before the runs (DESIGN §16).",
          f"- 0.8B items done: {dict(n_done)} (26 expected per prompt); median generation length {statistics.median(r.get('n_gen', 0) for r in raw8):.0f} tokens, "
          f"{sum(r.get('n_gen', 0) >= 400 for r in raw8)} items filled all 400 tokens; median {statistics.median(r['sec'] for r in raw8):.1f} seconds per item.",
          "- The four prompts are word for word those used with the 4B; rules, planner and scoring as in §15 (main rule r15 accepts only the original words red / cyan / orange).", ""]

    # primary
    no3, n13, b, c, p = paired(audits, "0.8b", "o3", "s13", "obstacle_labelled")
    verdict = ("replicated on the 0.8B: listing the objects induces wrong obstacle labels" if b > c and p < 0.05 else
               "opposite on the 0.8B: with the object list the obstacle is labelled more correctly" if c > b and p < 0.05 else "not replicated on the 0.8B (difference not significant)")
    notes = []
    f13, fo3 = S[("0.8b", "s13")]["obstacle_found"], S[("0.8b", "o3")]["obstacle_found"]
    if min(f13, fo3) < 9:
        notes.append(f"the 0.8B's detection misses the obstacle too often (obstacle boxed: §13 prompt {f13}/13, o3 prompt {fo3}/13), so the verdict carries limited information")
    if not (p < 0.05) and min(no3, n13) >= 10:
        notes.append("the 0.8B rarely mislabels even with the object list; the effect may be specific to the 4B")
    if not (p < 0.05) and max(no3, n13) <= 3:
        notes.append("the 0.8B never labels the obstacle correctly, whatever the prompt")
    md += ["## 1. Primary metric: 0.8B, blocked obstacle labels (r15 audit), o3 vs §13 prompt, paired by family", "",
           f"- Obstacle label correct: o3 prompt **{no3}/13**, §13 prompt **{n13}/13**; families where only o3 is right: {b}, where only §13 is right: {c}; exact McNemar p {fmt_p(p)}.",
           f"- The same comparison on the 4B: o3 {S[('4b', 'o3')]['obstacle_labelled']}/13, §13 {S[('4b', 's13')]['obstacle_labelled']}/13 (9 to 0, p = 0.004).",
           f"- **Pre-registered verdict: {verdict}**" + (f" (note: {'; '.join(notes)})" if notes else ""),
           "- Criterion: replicated or opposite only if the direction agrees and p < 0.05; otherwise not replicated, with the reason noted as pre-registered.", ""]

    # secondary 1: §15-style mechanism verdict on the 0.8B
    _, _, b1, c1, p1 = paired(audits, "0.8b", "o3", "s13", "obstacle_labelled")
    _, n14, b2, c2, p2 = paired(audits, "0.8b", "o3", "s14", "obstacle_labelled")
    better13, worse14 = b1 > c1 and p1 < 0.05, c2 > b2 and p2 < 0.05
    mech = ("mainly from listing the objects, not from the colour words themselves" if better13 and not worse14 else
            "giving only the task's colour words is enough to make the obstacle mislabelled" if worse14 and not better13 else
            "both the object list and the colour words matter" if better13 and worse14 else "cannot be separated (differences not significant)")
    md += ["## 2. Secondary metrics", "",
           f"1. §15's four-way verdict applied to the 0.8B: o3 vs §13 is {b1} to {c1} (p {fmt_p(p1)}), o3 vs §14 neutral is {b2} to {c2} (families where only o3 is right: {b2}, where only §14 is right: {c2}; p {fmt_p(p2)}). "
           f"Verdict: \"{mech}\"."]
    C = [r for r in rows if r["model"] == "0.8b" and r["source"] == "c4" and r["rule"] == "r15" and r["planner"] == "scan" and r["variant"] == "blocked"]
    ok = sum(r["success_T30"] for r in C)
    lo, hi = wilson(ok, len(C))
    pv = "0.8B detection + colour words + code geometry can execute" if ok >= 10 else "0.8B detection + colour words + code geometry cannot execute" if ok <= 4 else "partial"
    md.append(f"2. Practical: the 0.8B with the c4 prompt, blocked execution success (r15, scan, T = 30°) **{ok}/{len(C)}** (Wilson 95% {lo:.2f}–{hi:.2f}). "
              f"Verdict: \"{pv}\" (criterion: ≥ 10/13 can execute; ≤ 4/13 cannot; otherwise partial). The 4B has 13/13.")
    md += ["", "### 2.1 The two models compared (blocked, n = 13; r15 audit; execution with the scan planner, T = 30°)", "",
           "| Prompt | Model | Obstacle boxed | Obstacle label correct | All three balls called by the original words | Execution: original words only (r15) | Execution: synonym table (r14) | Upper bound with oracle identities |",
           "|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for m in MODELS:
            s = S[(m, arm)]
            md.append(f"| {NAME[arm]} | {m} | {s['obstacle_found']}/13 | {s['obstacle_labelled']}/13 | {s['balls_labelled']}/13 | {s['exec_r15']}/13 | "
                      f"{s['exec_r14']}/13 | {s['oracle_id']}/13 |")
    md += ["", "### 2.2 The 0.8B's boxes and labels (r15 audit)", "",
           "| Prompt | Variant | Boxes (median / max) | Distance from each box to the nearest real object px (median / max) | Obstacle boxed | Obstacle label correct | All three balls called by the original words | All boxes the same label | Dropped duplicate boxes | Execution r15 / r14 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for var in ("blocked", "irrelevant_blocker"):
            A = [a for a in audits if a["model"] == "0.8b" and a["source"] == arm and a["rule"] == "r15" and a["variant"] == var]
            d = [float(x.split("(")[1].split("px")[0]) for a in A for x in a["labels"].split(" ; ") if "(" in x]
            nb = [a["n_boxes"] for a in A]
            s = summarize(rows, audits, "0.8b", arm, var)
            md.append(f"| {NAME[arm]} | {var} | {statistics.median(nb):.0f} / {max(nb)} | "
                      + (f"{statistics.median(d):.1f} / {max(d):.1f}" if d else "—")
                      + f" | {s['obstacle_found']}/13 | {s['obstacle_labelled']}/13 | {s['balls_labelled']}/13 | "
                        f"{sum(a['all_labels_same'] for a in A)}/13 | {sum(a['n_dropped'] for a in A)} | {s['exec_r15']}/13 / {s['exec_r14']}/13 |")
    md += ["", "### 2.3 What each real object is called (0.8B; colour word of the nearest box within ≤ 20 px)", "",
           "| Variant | Object (colour in the task) | " + " | ".join(NAME[a] for a in ARMS) + " |", "|---|---|" + "---|" * len(ARMS)]
    tally = collections.defaultdict(collections.Counter)
    for n in names:
        if n["model"] != "0.8b":
            continue
        kind = "obstacle (gray)" if n["kind"] == "obstacle" else {"target": "red ball", "primary": "original ball", "alternate": "alternate ball"}[n["kind"]] + f" ({n['task_colour']})"
        tally[(n["variant"], kind, n["source"])][n["word"]] += 1
    kinds = sorted({k[1] for k in tally}, key=lambda s_: ("red ball" not in s_, "original ball" not in s_, "alternate ball" not in s_, s_))
    for var in ("blocked", "irrelevant_blocker"):
        for kind in kinds:
            cells = [", ".join(f"{w} ×{c_}" for w, c_ in tally[(var, kind, a)].most_common()) or "—" for a in ARMS]
            if any(c_ != "—" for c_ in cells):
                md.append(f"| {var} | {kind} | " + " | ".join(cells) + " |")
    md += ["", f"- JSON keys (counts): {', '.join(f'{s_} {list(k)} ×{v}' for (s_, k), v in keys8.most_common())}.", "",
           "### 2.4 The 0.8B's execution (all tolerances; oracle upper bound 13/13)", "",
           "| Prompt | Rules | Planner | Variant | Chose alternate | Hit the red ball first | T = 20° | T = 30° | T = 45° | Missing ball (no plan) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for rule in ("r15", "r14"):
            for mode in ("scan", "centre"):
                for var in ("blocked", "irrelevant_blocker"):
                    X = [r for r in rows if r["model"] == "0.8b" and r["source"] == arm and r["rule"] == rule and r["planner"] == mode and r["variant"] == var]
                    md.append(f"| {NAME[arm]} | {rule} | {mode} | {var} | {sum(x['role'] == 'alternate' for x in X)}/{len(X)} | "
                              f"{sum(x['hit_first'] for x in X)}/{len(X)} | " + " | ".join(f"{sum(x[f'success_T{T}'] for x in X)}/{len(X)}" for T in TOLS)
                              + f" | {sum(x['how'] == 'missing' for x in X)} |")
    md += ["", "## 3. blocked per item (0.8B, r15 audit; ✗ = wrong label)", "", "| Family | §13 prompt labels → nearest real object | o3 prompt labels → nearest real object |", "|---|---|---|"]
    A13 = {a["base_id"]: a for a in audits if a["model"] == "0.8b" and a["source"] == "s13" and a["rule"] == "r15" and a["variant"] == "blocked"}
    AO3 = {a["base_id"]: a for a in audits if a["model"] == "0.8b" and a["source"] == "o3" and a["rule"] == "r15" and a["variant"] == "blocked"}
    for base in sorted(A13):
        md.append(f"| {base} | {A13[base]['labels'] or '(no boxes)'} | {AO3[base]['labels'] or '(no boxes)'} |")
    (args.out / "RESULTS_DETECT_XMODEL.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke-items", "smoke-check", "items", "baseline", "analyze"])
    ap.add_argument("--a-package", type=Path, default=Path("A_scene_handoff_named"))
    ap.add_argument("--items", type=Path, default=Path("vlm_qa/items"))
    ap.add_argument("--results13", type=Path, default=Path("vlm_qa/results/1204/qwen3.5-4b"), help="(load_all compatibility)")
    ap.add_argument("--results4b-1204", type=Path, default=Path("vlm_qa/results/1204/qwen3.5-4b"))
    ap.add_argument("--results4b-1205", type=Path, default=Path("vlm_qa/results/1205/qwen3.5-4b"))
    ap.add_argument("--results08", type=Path, default=Path("vlm_qa/results/1205/qwen3.5-0.8b"))
    ap.add_argument("--smoke-dir", type=Path, default=Path("vlm_qa/results/smoke_1205_xmodel/qwen3.5-0.8b"))
    ap.add_argument("--out", type=Path, default=Path("vlm_qa/results/1205/detect_xmodel"))
    args = ap.parse_args()
    {"smoke-items": cmd_smoke_items, "smoke-check": cmd_smoke_check, "items": cmd_items, "baseline": cmd_baseline,
     "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
