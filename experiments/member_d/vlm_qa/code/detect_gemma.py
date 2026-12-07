"""DESIGN §21 (D_DELIVERY_PLAN.md P1-4): do the detection-prompt effects of §15-§16 hold outside the Qwen family?

§16 ran four detection prompts, verbatim, on Qwen3.5-4B and Qwen3.5-0.8B. §21 runs the same four prompts, verbatim and
with the same decoding (greedy, prefill "```json\\n[", <= 400 new tokens), on the only other local VLM, Gemma-4-E2B-it:
  s13  §13, lists the objects             (items/detect_items.jsonl)
  s14  §14, neutral                       (items/detect_neutral_items.jsonl)
  o3   §15 o3, red / cyan / orange, open  (items/detect_vocab_items.jsonl)
  c4   §15 c4, closed four words          (items/detect_vocab_items.jsonl)
Gemma's model card lists object detection but gives no box format. A smoke run on 2 factual first frames that are not
in the test set (scene_01 and scene_06, as in §16) x {s13, o3, c4} fixes the coordinate convention by a rule written
before the smoke run (CONVENTIONS, pick_convention). Every Gemma box is then converted to the Qwen frame
([x1, y1, x2, y2] on 0-1000) and the converted outputs go through the §15 pipeline unchanged (detect_vocab.collect:
parsing, rules r15 / r14, planners, scoring).

Subcommands (from force-physics-research):
  smoke-items  -> items/detect_gemma_smoke_items.jsonl (6 items)
  smoke-check  the convention rule on the smoke outputs -> <smoke dir>/SMOKE_CHECK.md and, if a convention passes,
               <smoke dir>/convention.txt (exit code 3 if none passes: no main run)
  items        26 test first frames x 4 prompts = 104 items, same order as §16 -> items/detect_gemma_items.jsonl
  analyze      the metrics of DESIGN §21 -> results/1207/detect_gemma/ (convention read from convention.txt)
  analyze --selftest   the 0.8B's §16 outputs relabelled as Gemma's (convention q1000_xyxy): the Gemma rows must
               equal the 0.8B's §16 rows exactly (written to <out>_selftest)
"""
import argparse, collections, csv, json, math, re, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_angle import wilson  # noqa: E402
from detect_neutral import MAXD, centre_radius, parse_dets14  # noqa: E402
from detect_plan import H, OBJ, PREFILL, TOLS, W, load_scene  # noqa: E402
from detect_vocab import collect, fmt_p, load_all  # noqa: E402
from detect_xmodel import ARMS, NAME, RAWX, load_4b, make_item, paired, prompt_sources, summarize  # noqa: E402

RAWG, RAWGS, NORM = "raw_s1_detect_gemma.jsonl", "raw_s1_detect_gemma_smoke.jsonl", "raw_s1_detect_gemma_norm.jsonl"
SMOKE_BASES, SMOKE_ARMS = ("scene_01", "scene_06"), ("s13", "o3", "c4")
MODELS = ("4b", "0.8b", "gemma")
MNAME = {"4b": "Qwen3.5-4B", "0.8b": "Qwen3.5-0.8B", "gemma": "Gemma-4-E2B"}
GEMMA_WH = (1056, 576)   # Gemma4ImageProcessor resizes an 832 x 480 frame to 66 x 36 patches of 16 px (checked 12-07)
FRAMES = {"q1000": (1000, 1000), "px": (W, H), "pxm": GEMMA_WH, "unit": (1, 1)}
CONVENTIONS = tuple(f"{f}_{o}" for f in FRAMES for o in ("xyxy", "yxyx"))
PICK_MAX_PX, PICK_RATIO, PICK_MIN_BOXES = 15.0, 2.0, 8     # the convention rule (DESIGN §21)
DIST_RE = re.compile(r"\(([0-9.]+|inf|nan)px\)")   # audit entries: "<label>-><nearest>(<d>px)[✗]"


def to_q1000(box, conv):
    """A box under convention `conv` (frame_order) -> [x1, y1, x2, y2] on 0-1000; exact for q1000_xyxy."""
    frame, order = conv.split("_")
    fw, fh = FRAMES[frame]
    a, b, c, d = box
    x1, y1, x2, y2 = (a, b, c, d) if order == "xyxy" else (b, a, d, c)
    sx, sy = 1000 / fw, 1000 / fh
    return [x1 * sx, y1 * sy, x2 * sx, y2 * sy]


def box_dists(dets, orc, conv):
    """Per box: distance (px) from its centre to the nearest true object centre (balls and obstacles)."""
    T = [o["center_px"] for o in orc["objects"].values()] + [o["center_px"] for o in orc["obstacles"]]
    return [min(math.dist(centre_radius(to_q1000(b, conv))[0], t) for t in T) for _, b in dets]


def pick_convention(dist):
    """dist: convention -> distances (px) of all smoke boxes. Rule (DESIGN §21, fixed before the smoke run): the
    convention with the smallest median distance, if there are >= PICK_MIN_BOXES boxes, that median is <= PICK_MAX_PX
    and the runner-up's median is >= PICK_RATIO x it; otherwise none (no main run)."""
    n = len(dist[CONVENTIONS[0]])
    if n < PICK_MIN_BOXES:
        return None, f"only {n} boxes parsed (at least {PICK_MIN_BOXES} needed)"
    med = sorted((statistics.median(v), k) for k, v in dist.items())
    (m1, best), (m2, second) = med[0], med[1]
    if m1 > PICK_MAX_PX:
        return None, f"best {best}: median {m1:.1f} px, above {PICK_MAX_PX:.0f} px"
    if m2 < PICK_RATIO * m1:
        return None, f"second best {second}: median {m2:.1f} px, less than {PICK_RATIO:.0f} times the best {best} ({m1:.1f} px)"
    return best, f"{best} median {m1:.1f} px; second best {second} {m2:.1f} px"


def manifest(args):
    return {(v["base_id"], v["variant"]): v for v in json.loads((args.a_package / "data/manifest_blender.json").read_text())["variants"]}


def cmd_smoke_items(args):
    src, man = prompt_sources(args.items), manifest(args)
    out = []
    for base in SMOKE_BASES:
        for arm in SMOKE_ARMS:
            it = src[arm][(base, "blocked")]
            image = str((args.a_package / man[(base, "factual")]["input_png"]).resolve())
            out.append(make_item(it, arm, "factual", image, "detectGsmoke"))
    p = args.items / "detect_gemma_smoke_items.jsonl"
    p.write_text("".join(json.dumps(d) + "\n" for d in out))
    print(f"wrote {p} ({len(out)} items): " + ", ".join(d["item_id"] for d in out))


def cmd_smoke_check(args):
    man = manifest(args)
    items = {json.loads(l)["item_id"]: json.loads(l) for l in open(args.items / "detect_gemma_smoke_items.jsonl")}
    raw = [json.loads(l) for l in open(args.smoke_dir / RAWGS)]
    dist = {c: [] for c in CONVENTIONS}
    L = ["# Gemma-4-E2B smoke run: the box coordinate convention (DESIGN §21)", "",
         f"- Generated by `code/detect_gemma.py smoke-check`; outputs `{args.smoke_dir / RAWGS}` ({len(raw)} items).",
         f"- Rule (fixed before the run): for every smoke box, the distance to the nearest true object centre; pick the convention with the smallest median; require ≥ {PICK_MIN_BOXES} boxes, "
         f"a median ≤ {PICK_MAX_PX:.0f} px, and a second-best median ≥ {PICK_RATIO:.0f} times it. Otherwise no main run.", "", "## Per item", ""]
    for r in raw:
        it = items[r["item_id"]]
        orc, _ = load_scene(args.a_package, man, it)
        dets = parse_dets14(r["text"])
        for c in CONVENTIONS:
            dist[c] += box_dists(dets, orc, c)
        L += [f"- `{r['item_id']}`: {r.get('n_gen')} tokens generated, {r['sec']} s, {len(dets)} boxes; labels {[l for l, _ in dets]}; "
              f"raw boxes {[b for _, b in dets]}",
              f"  - start of the text: `{r['text'][:240].replace(chr(10), ' ').replace('`', chr(39))}`"]
    L += ["", "## Conventions", "", "| Convention | Boxes | Median px | Max px | Boxes ≤ 20 px |", "|---|---|---|---|---|"]
    for c in sorted(CONVENTIONS, key=lambda c: statistics.median(dist[c]) if dist[c] else math.inf):
        d = dist[c]
        L.append(f"| {c} | {len(d)} | " + (f"{statistics.median(d):.1f} | {max(d):.1f} | {sum(x <= MAXD for x in d)}" if d else "— | — | 0") + " |")
    pick, why = pick_convention(dist) if dist[CONVENTIONS[0]] else (None, "no box parsed")
    L += ["", f"**Chosen by the rule: {pick}** ({why})." if pick else f"**No convention meets the rule: no main run** ({why})."]
    (args.smoke_dir / "SMOKE_CHECK.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    if pick is None:
        sys.exit(3)
    (args.smoke_dir / "convention.txt").write_text(pick + "\n")


def cmd_items(args):
    src = prompt_sources(args.items)
    out = []
    for it13 in (json.loads(l) for l in open(args.items / "detect_items.jsonl")):
        for arm in ARMS:
            it = src[arm][(it13["base_id"], it13["variant"])]
            assert it["image"] == it13["image"]
            out.append(make_item(it, arm, it13["variant"], it13["image"], "detectG"))
    key = lambda d: (d["arm"], d["base_id"], d["variant"], d["image"], d["prompt"])  # noqa: E731
    X = [json.loads(l) for l in open(args.items / "detect_xmodel_items.jsonl")]
    assert [key(d) for d in out] == [key(d) for d in X], "not the §16 items"
    p = args.items / "detect_gemma_items.jsonl"
    p.write_text("".join(json.dumps(d) + "\n" for d in out))
    print(f"wrote {p} ({len(out)} items; prompts, images and order identical to items/detect_xmodel_items.jsonl)")


def normalise(raw_path, conv, out_path):
    """Each output with its boxes in the Qwen frame: `text` becomes the canonical list (what follows the prefill),
    the model's own text is kept as `text_orig`."""
    recs = []
    for line in open(raw_path):
        r = json.loads(line)
        dets = parse_dets14(r["text"])
        conv_dets = [(lab, to_q1000(b, conv)) for lab, b in dets]
        text = ", ".join(json.dumps({"label": lab, "bbox_2d": b}) for lab, b in conv_dets) + "]"
        assert parse_dets14(text) == [(lab, [float(x) for x in b]) for lab, b in conv_dets], r["item_id"]
        recs.append(dict(r, text_orig=r["text"], text=text, convention=conv))
    out_path.write_text("".join(json.dumps(x) + "\n" for x in recs))
    return recs


def write_csv(path, data):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def cmd_analyze(args):
    man, items13, items14, orows = load_all(args)
    rows4, aud4, names4 = load_4b(args, man, items13, items14, orows)
    itemsX = [json.loads(l) for l in open(args.items / "detect_xmodel_items.jsonl")]
    r8, a8, n8, _ = collect(args.results08 / RAWX, itemsX, man, args.a_package, orows, lambda it: it["arm"])
    itemsG = [json.loads(l) for l in open(args.items / "detect_gemma_items.jsonl")]
    if args.selftest:
        out, conv = args.out.with_name(args.out.name + "_selftest"), "q1000_xyxy"
        out.mkdir(parents=True, exist_ok=True)
        raw_g = out / "raw_selftest.jsonl"
        raw_g.write_text("".join(json.dumps(dict(json.loads(l), item_id=json.loads(l)["item_id"].replace("s1_detectX_", "s1_detectG_"))) + "\n"
                                 for l in open(args.results08 / RAWX)))
    else:
        out, raw_g = args.out, args.results_gemma / RAWG
        conv = args.convention or (args.smoke_dir / "convention.txt").read_text().strip()
        assert conv in CONVENTIONS, conv
        out.mkdir(parents=True, exist_ok=True)
    norm = normalise(raw_g, conv, out / NORM)
    rg, ag, ng, _ = collect(out / NORM, itemsG, man, args.a_package, orows, lambda it: it["arm"])
    tag = lambda m, X: [dict(model=m, **x) for x in X]  # noqa: E731
    rows, audits, names = rows4 + tag("0.8b", r8) + tag("gemma", rg), aud4 + tag("0.8b", a8) + tag("gemma", ag), names4 + tag("0.8b", n8) + tag("gemma", ng)
    for fname, data in (("detect_gemma_rows.csv", rows), ("detect_gemma_audit.csv", audits), ("detect_gemma_names.csv", names)):
        write_csv(out / fname, data)
    S = {(m, arm, var): summarize(rows, audits, m, arm, var) for m in MODELS for arm in ARMS for var in ("blocked", "irrelevant_blocker")}
    if args.selftest:
        strip = lambda X, m: sorted(json.dumps({k: v for k, v in x.items() if k != "model"}, sort_keys=True) for x in X if x["model"] == m)  # noqa: E731
        same = {k: strip(X, "gemma") == strip(X, "0.8b") for k, X in (("rows", rows), ("audits", audits), ("names", names))}
        same["summaries"] = all(S[("gemma", a, v)] == S[("0.8b", a, v)] for a in ARMS for v in ("blocked", "irrelevant_blocker"))
        msg = f"selftest ({len(norm)} outputs, convention {conv}): " + ", ".join(f"{k} {'identical' if v else 'DIFFERENT'}" for k, v in same.items())
        (out / "SELFTEST.md").write_text(msg + "\n")
        print(msg)
        sys.exit(0 if all(same.values()) else 1)
    report(args, out, conv, rows, audits, names, S, norm, man, itemsG)


def report(args, out, conv, rows, audits, names, S, norm, man, itemsG):
    items = {it["item_id"]: it for it in itemsG}
    n_done = collections.Counter(a["source"] for a in audits if a["model"] == "gemma" and a["rule"] == "r15")
    keys = collections.Counter()
    best_conv, d_conv, zero = collections.Counter(), [], 0
    for r in norm:
        dets = parse_dets14(r["text_orig"])
        for m in OBJ.finditer(PREFILL + r["text_orig"]):
            try:
                keys[tuple(sorted(json.loads(m.group(0)).keys()))] += 1
            except json.JSONDecodeError:
                pass
        if not dets:
            zero += 1
            continue
        orc, _ = load_scene(args.a_package, man, items[r["item_id"]])
        med = {c: statistics.median(box_dists(dets, orc, c)) for c in CONVENTIONS}
        best_conv[min(med, key=med.get)] += 1
        d_conv += box_dists(dets, orc, conv)
    md = ["# The detection prompts on a third model (Gemma-4-E2B, another model family) (DESIGN §21): results", "",
          "- Generated by `code/detect_gemma.py analyze`; per item: `detect_gemma_rows.csv`, `detect_gemma_audit.csv`, `detect_gemma_names.csv`"
          " (they include the same four prompts for the 4B and 0.8B; column `model`). Decision rules fixed before the run (DESIGN §21).",
          f"- Gemma items completed: {dict(n_done)} (26 expected per prompt); median generated length {statistics.median(r.get('n_gen', 0) for r in norm):.0f} tokens, "
          f"items that used all 400 tokens: {sum(r.get('n_gen', 0) >= 400 for r in norm)}; median time per item {statistics.median(r['sec'] for r in norm):.1f} s.",
          f"- Box coordinate convention: **{conv}** (chosen in the smoke run by the pre-registered rule, see `{args.smoke_dir / 'SMOKE_CHECK.md'}`); converted to Qwen's 0–1000 frame, then §15's pipeline; "
          f"the converted outputs are in `{NORM}` (`text_orig` is the model's original text).",
          f"- Convention check (main run): over the {sum(best_conv.values())} items with boxes, the convention with the smallest median distance per item: {dict(best_conv.most_common())}; "
          f"converted with {conv}, the median distance of all boxes to the nearest true object is {statistics.median(d_conv) if d_conv else float('nan'):.1f} px. Outputs without boxes: {zero}.",
          f"- JSON keys in the model's original text (counts): {', '.join(f'{list(k)} ×{v}' for k, v in keys.most_common())}.",
          "- The four prompts are word for word those used with the 4B and 0.8B; rules, planners and scoring as in §15 (the main rule r15 accepts only the task words red / cyan / orange).", ""]

    no3, n13, b, c, p = paired(audits, "gemma", "o3", "s13", "obstacle_labelled")
    verdict = ("replicated on Gemma: listing the objects induces obstacle mislabelling" if b > c and p < 0.05 else
               "opposite direction on Gemma: the obstacle is labelled better when the objects are listed" if c > b and p < 0.05 else "not replicated on Gemma (difference not significant)")
    notes = []
    f13, fo3 = S[("gemma", "s13", "blocked")]["obstacle_found"], S[("gemma", "o3", "blocked")]["obstacle_found"]
    if min(f13, fo3) < 9:
        notes.append(f"Gemma's detection misses the obstacle too often (obstacle boxed: §13 prompt {f13}/13, o3 prompt {fo3}/13), so the verdict carries little information")
    if not (p < 0.05) and min(no3, n13) >= 10:
        notes.append("Gemma rarely mislabels even when the objects are listed; the effect may be specific to Qwen3.5-4B")
    if not (p < 0.05) and max(no3, n13) <= 3:
        notes.append("Gemma mislabels the obstacle with either prompt")
    md += ["## 1. Primary metric: Gemma, obstacle label in blocked scenes (r15 audit), o3 vs the §13 prompt, paired by family", "",
           f"- Obstacle label right: o3 prompt **{no3}/13**, §13 prompt **{n13}/13**; only o3 right in {b} families, only §13 right in {c}, exact McNemar p {fmt_p(p)}.",
           f"- The same comparison: the 4B has o3 {S[('4b', 'o3', 'blocked')]['obstacle_labelled']}/13 vs §13 {S[('4b', 's13', 'blocked')]['obstacle_labelled']}/13 (9 to 0, p = 0.004); "
           f"the 0.8B has {S[('0.8b', 'o3', 'blocked')]['obstacle_labelled']}/13 vs {S[('0.8b', 's13', 'blocked')]['obstacle_labelled']}/13 (§16: not replicated).",
           f"- **Pre-registered verdict: {verdict}**" + (f" (note: {'; '.join(notes)})" if notes else ""),
           "- Rule: replicated or opposite only with a consistent direction and p < 0.05; otherwise not replicated, with the reason noted as pre-registered.", ""]

    _, _, b1, c1, p1 = paired(audits, "gemma", "o3", "s13", "obstacle_labelled")
    _, _, b2, c2, p2 = paired(audits, "gemma", "o3", "s14", "obstacle_labelled")
    better13, worse14 = b1 > c1 and p1 < 0.05, c2 > b2 and p2 < 0.05
    mech = ("mainly from listing the objects, not from the colour words themselves" if better13 and not worse14 else
            "giving the task's colour words alone is enough to make the obstacle mislabelled" if worse14 and not better13 else
            "both listing the objects and the colour words play a role" if better13 and worse14 else "cannot be separated (differences not significant)")
    md += ["## 2. Secondary metrics", "",
           f"1. §15's four-way verdict applied to Gemma: o3 vs §13 is {b1} to {c1} (p {fmt_p(p1)}), o3 vs §14 neutral is {b2} to {c2}"
           f" (only o3 right in {b2} families, only §14 right in {c2}, p {fmt_p(p2)}). Verdict: \"{mech}\"."]
    C = [r for r in rows if r["model"] == "gemma" and r["source"] == "c4" and r["rule"] == "r15" and r["planner"] == "scan" and r["variant"] == "blocked"]
    ok = sum(r["success_T30"] for r in C)
    lo, hi = wilson(ok, len(C))
    pv = "Gemma detection + colour words + code geometry executes" if ok >= 10 else "Gemma detection + colour words + code geometry cannot execute" if ok <= 4 else "partial"
    md.append(f"2. Practical: Gemma with the c4 prompt, blocked execution success (r15, scan, T = 30°) **{ok}/{len(C)}** (Wilson 95% {lo:.2f}–{hi:.2f}). "
              f"Verdict: \"{pv}\" (rule: ≥ 10/13 executes; ≤ 4/13 cannot execute; otherwise partial). The 4B has 13/13, the 0.8B 12/13.")
    md += ["", "### 2.1 Three models side by side (blocked, n = 13; r15 audit; execution with the scan planner, T = 30°)", "",
           "| Prompt | Model | Obstacle boxed | Obstacle label right | All three balls named with task words | Execution: task words only (r15) | Execution: synonym table (r14) | Ceiling with oracle identities |",
           "|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for m in MODELS:
            s = S[(m, arm, "blocked")]
            md.append(f"| {NAME[arm]} | {MNAME[m]} | {s['obstacle_found']}/13 | {s['obstacle_labelled']}/13 | {s['balls_labelled']}/13 | "
                      f"{s['exec_r15']}/13 | {s['exec_r14']}/13 | {s['oracle_id']}/13 |")
    md += ["", "- Note (added on 12-07 after reading the results; no number changed): \"Ceiling with oracle identities\" pairs each true object with a box within 20 px of it and counts the object as missing otherwise. This radius was set for Qwen's boxes, which are about 1 px off; some of Gemma's boxes are more than 20 px off, so Gemma's column can be below the actual execution and is not a ceiling. \"Obstacle boxed\" and \"not boxed\" (§2.3) use the same 20 px."]
    md += ["", "### 2.2 Gemma's boxes and labels (r15 audit)", "",
           "| Prompt | Variant | Boxes (median / max) | Distance of each box to the nearest true object, px (median / max) | Obstacle boxed | Obstacle label right | All three balls named with task words | All boxes one label | Duplicate boxes dropped | Execution r15 / r14 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for var in ("blocked", "irrelevant_blocker"):
            A = [a for a in audits if a["model"] == "gemma" and a["source"] == arm and a["rule"] == "r15" and a["variant"] == var]
            # the distance is the last "(<d>px)" of each entry; Gemma's labels can contain brackets themselves ("cyan (teal)")
            d = [float(m[-1]) for a in A for x in a["labels"].split(" ; ") if (m := DIST_RE.findall(x))]
            nb = [a["n_boxes"] for a in A]
            s = S[("gemma", arm, var)]
            md.append(f"| {NAME[arm]} | {var} | {statistics.median(nb):.0f} / {max(nb)} | "
                      + (f"{statistics.median(d):.1f} / {max(d):.1f}" if d else "—")
                      + f" | {s['obstacle_found']}/13 | {s['obstacle_labelled']}/13 | {s['balls_labelled']}/13 | "
                        f"{sum(a['all_labels_same'] for a in A)}/13 | {sum(a['n_dropped'] for a in A)} | {s['exec_r15']}/13 / {s['exec_r14']}/13 |")
    md += ["", "### 2.3 What each true object is called (Gemma; colour word of the nearest box within 20 px)", "",
           "| Variant | Object (task colour) | " + " | ".join(NAME[a] for a in ARMS) + " |", "|---|---|" + "---|" * len(ARMS)]
    tally = collections.defaultdict(collections.Counter)
    for n in names:
        if n["model"] != "gemma":
            continue
        kind = "obstacle (gray)" if n["kind"] == "obstacle" else {"target": "red ball", "primary": "original ball", "alternate": "alternate ball"}[n["kind"]] + f" ({n['task_colour']})"
        tally[(n["variant"], kind, n["source"])][n["word"]] += 1
    kinds = sorted({k[1] for k in tally}, key=lambda s_: ("red ball" not in s_, "original ball" not in s_, "alternate ball" not in s_, s_))
    for var in ("blocked", "irrelevant_blocker"):
        for kind in kinds:
            cells = [", ".join(f"{w} ×{c_}" for w, c_ in tally[(var, kind, a)].most_common()) or "—" for a in ARMS]
            if any(c_ != "—" for c_ in cells):
                md.append(f"| {var} | {kind} | " + " | ".join(cells) + " |")
    md += ["", "### 2.4 Gemma's execution (all tolerances; oracle ceiling 13/13)", "",
           "| Prompt | Rule | Planner | Variant | Chooses alternate | Hits the red ball first | T = 20° | T = 30° | T = 45° | Ball missing (no plan) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for rule in ("r15", "r14"):
            for mode in ("scan", "centre"):
                for var in ("blocked", "irrelevant_blocker"):
                    X = [r for r in rows if r["model"] == "gemma" and r["source"] == arm and r["rule"] == rule and r["planner"] == mode and r["variant"] == var]
                    md.append(f"| {NAME[arm]} | {rule} | {mode} | {var} | {sum(x['role'] == 'alternate' for x in X)}/{len(X)} | "
                              f"{sum(x['hit_first'] for x in X)}/{len(X)} | " + " | ".join(f"{sum(x[f'success_T{T}'] for x in X)}/{len(X)}" for T in TOLS)
                              + f" | {sum(x['how'] == 'missing' for x in X)} |")
    md += ["", "## 3. Blocked, per item (Gemma, r15 audit; ✗ = wrong label)", "", "| Family | §13 prompt: label → nearest true object | o3 prompt: label → nearest true object | c4 prompt: label → nearest true object |", "|---|---|---|---|"]
    A = {arm: {a["base_id"]: a for a in audits if a["model"] == "gemma" and a["source"] == arm and a["rule"] == "r15" and a["variant"] == "blocked"}
         for arm in ("s13", "o3", "c4")}
    for base in sorted(A["s13"]):
        md.append(f"| {base} | " + " | ".join(A[arm][base]["labels"] or "(no boxes)" for arm in ("s13", "o3", "c4")) + " |")
    (out / "RESULTS_DETECT_GEMMA.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke-items", "smoke-check", "items", "analyze"])
    ap.add_argument("--a-package", type=Path, default=Path("A_scene_handoff_named"))
    ap.add_argument("--items", type=Path, default=Path("vlm_qa/items"))
    ap.add_argument("--results13", type=Path, default=Path("vlm_qa/results/1204/qwen3.5-4b"), help="(load_all compatibility)")
    ap.add_argument("--results4b-1204", type=Path, default=Path("vlm_qa/results/1204/qwen3.5-4b"))
    ap.add_argument("--results4b-1205", type=Path, default=Path("vlm_qa/results/1205/qwen3.5-4b"))
    ap.add_argument("--results08", type=Path, default=Path("vlm_qa/results/1205/qwen3.5-0.8b"))
    ap.add_argument("--results-gemma", type=Path, default=Path("vlm_qa/results/1207/gemma-4-e2b"))
    ap.add_argument("--smoke-dir", type=Path, default=Path("vlm_qa/results/smoke_1207_gemma/gemma-4-e2b"))
    ap.add_argument("--convention", choices=CONVENTIONS, default=None, help="default: <smoke dir>/convention.txt")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("vlm_qa/results/1207/detect_gemma"))
    args = ap.parse_args()
    {"smoke-items": cmd_smoke_items, "smoke-check": cmd_smoke_check, "items": cmd_items, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
