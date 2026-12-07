"""DESIGN §22 (D_DELIVERY_PLAN.md P2-4): do the detection-prompt results of §13-§16 survive a change of wording?

Each §13-§16 arm used one wording. §22 writes two new wordings (w1, w2) of the three arms that carry the claims:
  list  the prompt names the expected objects (as §13 s13)
  o3    no object list; colour words red / cyan / orange, other colour names allowed (as §15 o3)
  c4    no object list; exactly one of red / cyan / orange / gray (as §15 c4, the recommended recipe)
The JSON reply format is the original sentence, verbatim. Same 26 test first frames (13 families x blocked /
irrelevant_blocker), same decoding (greedy, prefill "```json\\n[", <= 400 new tokens), same pipeline
(detect_vocab.collect: parsing, rules r15 / r14, planners, scoring).
Runs: Qwen3.5-4B on all six new prompts (156 items); Qwen3.5-0.8B on w1_c4 and w2_c4 (52 items).

Subcommands (from force-physics-research):
  items     -> items/detect_wording_items_4b.jsonl, items/detect_wording_items_08b.jsonl
  analyze   the metrics of DESIGN §22 -> results/1207/detect_wording/
  analyze --selftest   the original wording's outputs relabelled as w1 and w2 (s13 -> list, o3 -> o3, c4 -> c4; the
            0.8B's §16 c4 -> c4): every number must equal the original's (written to <out>_selftest)
"""
import argparse, collections, csv, json, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_angle import mcnemar, wilson  # noqa: E402
from detect_plan import TOLS  # noqa: E402
from detect_vocab import collect, fmt_p, load_all  # noqa: E402
from detect_xmodel import RAWX, load_4b, make_item, prompt_sources  # noqa: E402

RAWW = "raw_s1_detect_wording.jsonl"
JSON_FMT = 'Reply with JSON only, a list in this form: [{"label": "<color and type of the object>", "bbox_2d": [x1, y1, x2, y2]}, ...]'
TEMPLATES = {
    "w1_list": "The image shows a flat table seen from directly above. On the table there are a red {noun}, a cyan {noun} "
               "and an orange {noun}, and there may be other objects. Find every object on the table. " + JSON_FMT,
    "w1_o3": "The image shows a flat table seen from directly above. Find every object on the table. Name each object's "
             "color with one of these words: red, cyan, orange; if its color is none of these, use its actual color "
             "name. " + JSON_FMT,
    "w1_c4": "The image shows a flat table seen from directly above. Find every object on the table. Name each object's "
             "color with exactly one of these words: red, cyan, orange, gray. " + JSON_FMT,
    "w2_list": "Top-down photo of a tabletop. Locate all items on it, including the red {noun}, the cyan {noun} and the "
               "orange {noun}. " + JSON_FMT,
    "w2_o3": "Top-down photo of a tabletop. Locate all items on it. Colors: use red, cyan or orange, or another color "
             "name if none fits. " + JSON_FMT,
    "w2_c4": "Top-down photo of a tabletop. Locate all items on it. Colors: use exactly one of red, cyan, orange, gray. "
             + JSON_FMT,
}
ARMS4B = tuple(TEMPLATES)
ARMS08 = ("w1_c4", "w2_c4")
WORDINGS = ("w0", "w1", "w2")          # w0 = the original wording (§13 s13, §15 o3 / c4)
KINDS = ("list", "o3", "c4")
W0 = {"list": "s13", "o3": "o3", "c4": "c4"}
NAME = {"w0": "original wording", "w1": "wording 1", "w2": "wording 2", "list": "lists objects", "o3": "open, 3 words", "c4": "closed, 4 words"}


def cmd_items(args):
    out4, out8 = [], []
    for it13 in (json.loads(l) for l in open(args.items / "detect_items.jsonl")):
        assert set(it13["colors"].values()) == {"red", "cyan", "orange"}, it13["item_id"]
        noun = "puck" if it13["shape"] == "puck" else "ball"
        for arm in ARMS4B:
            d = make_item(dict(it13, prompt=TEMPLATES[arm].replace("{noun}", noun)), arm, it13["variant"], it13["image"], "detectW")
            out4.append(d)
            if arm in ARMS08:
                out8.append(d)
    for name, out in (("detect_wording_items_4b.jsonl", out4), ("detect_wording_items_08b.jsonl", out8)):
        (args.items / name).write_text("".join(json.dumps(d) + "\n" for d in out))
        print(f"wrote {args.items / name} ({len(out)} items)")
    for arm in ARMS4B:
        print(f"[{arm}] e.g. {next(d['prompt'] for d in out4 if d['arm'] == arm)}")


def split(arm):
    """'w1_list' -> ('w1', 'list'); original-wording sources map to w0."""
    if arm in ("s13", "o3", "c4"):
        return "w0", {"s13": "list", "o3": "o3", "c4": "c4"}[arm]
    w, k = arm.split("_")
    return w, k


def summ(rows, audits, model, w, k, var="blocked"):
    src = W0[k] if w == "w0" else f"{w}_{k}"
    A = [a for a in audits if a["model"] == model and a["source"] == src and a["rule"] == "r15" and a["variant"] == var]
    R = lambda rule: [r for r in rows if r["model"] == model and r["source"] == src and r["rule"] == rule  # noqa: E731
                      and r["planner"] == "scan" and r["variant"] == var]
    return dict(n=len(A), obstacle_found=sum(a["obstacle_found"] for a in A), obstacle_labelled=sum(a["obstacle_labelled"] for a in A),
                balls_labelled=sum(a["balls_labelled"] for a in A), exec_r15=sum(r["success_T30"] for r in R("r15")),
                exec_r14=sum(r["success_T30"] for r in R("r14")), oracle_id=sum(a["oracle_id_success_T30"] for a in A),
                all_same=sum(a["all_labels_same"] for a in A))


def pair(audits, model, src_a, src_b, key="obstacle_labelled", var="blocked"):
    A = {a["base_id"]: a[key] for a in audits if a["model"] == model and a["source"] == src_a and a["rule"] == "r15" and a["variant"] == var}
    B = {a["base_id"]: a[key] for a in audits if a["model"] == model and a["source"] == src_b and a["rule"] == "r15" and a["variant"] == var}
    assert set(A) == set(B) and len(A) == 13, (model, src_a, src_b, len(A), len(B))
    b, c = sum(A[k] and not B[k] for k in A), sum(B[k] and not A[k] for k in A)
    return sum(A.values()), sum(B.values()), b, c, mcnemar(b, c)


def verdict_w(no, nl, b, c, p, found):
    v = ("replicated: listing the objects induces obstacle mislabelling" if b > c and p < 0.05 else
         "opposite direction" if c > b and p < 0.05 else "not replicated (difference not significant)")
    notes = []
    if min(found) < 9:
        notes.append(f"too few obstacles boxed ({found[0]}/13, {found[1]}/13), little information")
    if not (p < 0.05) and min(no, nl) >= 10:
        notes.append("under this wording, listing the objects does not induce mislabelling")
    if not (p < 0.05) and max(no, nl) <= 3:
        notes.append("under this wording the obstacle is mislabelled with or without the list")
    return v, notes


def practical(k):
    return "executes" if k >= 10 else ("cannot execute" if k <= 4 else "partial")


def write_csv(path, data):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def cmd_analyze(args):
    man, items13, items14, orows = load_all(args)
    rows4, aud4, names4 = load_4b(args, man, items13, items14, orows)
    itemsX = [json.loads(l) for l in open(args.items / "detect_xmodel_items.jsonl")]
    r8, a8, n8, _ = collect(args.results08_1205 / RAWX, itemsX, man, args.a_package, orows, lambda it: it["arm"])
    I4 = [json.loads(l) for l in open(args.items / "detect_wording_items_4b.jsonl")]
    I8 = [json.loads(l) for l in open(args.items / "detect_wording_items_08b.jsonl")]
    out = args.out
    raw4, raw8 = args.results4b / RAWW, args.results08 / RAWW
    if args.selftest:
        out = args.out.with_name(args.out.name + "_selftest")
        out.mkdir(parents=True, exist_ok=True)
        # the original wording's outputs, relabelled: 4B §13 s13 (1204), §15 o3 / c4 (1205); 0.8B §16 c4
        src4 = {"list": (args.results4b_1204 / "raw_s1_detect.jsonl", "s1_detect_"),
                "o3": (args.results4b_1205 / "raw_s1_detect_vocab.jsonl", "s1_detectV_o3_"),
                "c4": (args.results4b_1205 / "raw_s1_detect_vocab.jsonl", "s1_detectV_c4_")}
        recs4, recs8 = [], []
        for k, (path, prefix) in src4.items():
            for l in open(path):
                r = json.loads(l)
                if not r["item_id"].startswith(prefix):
                    continue
                tail = r["item_id"][len(prefix):]
                for w in ("w1", "w2"):
                    recs4.append(dict(r, item_id=f"s1_detectW_{w}_{k}_{tail}"))
        for l in open(args.results08_1205 / RAWX):
            r = json.loads(l)
            if r["item_id"].startswith("s1_detectX_c4_"):
                tail = r["item_id"][len("s1_detectX_c4_"):]
                for w in ("w1", "w2"):
                    recs8.append(dict(r, item_id=f"s1_detectW_{w}_c4_{tail}"))
        raw4, raw8 = out / "raw_selftest_4b.jsonl", out / "raw_selftest_08b.jsonl"
        raw4.write_text("".join(json.dumps(r) + "\n" for r in recs4))
        raw8.write_text("".join(json.dumps(r) + "\n" for r in recs8))
    out.mkdir(parents=True, exist_ok=True)
    rw4, aw4, nw4, keys4 = collect(raw4, I4, man, args.a_package, orows, lambda it: it["arm"])
    rw8, aw8, nw8, keys8 = collect(raw8, I8, man, args.a_package, orows, lambda it: it["arm"])
    tag = lambda m, X: [dict(model=m, **x) for x in X]  # noqa: E731
    rows = rows4 + tag("0.8b", r8) + tag("4b", rw4) + tag("0.8b", rw8)
    audits = aud4 + tag("0.8b", a8) + tag("4b", aw4) + tag("0.8b", aw8)
    names = names4 + tag("0.8b", n8) + tag("4b", nw4) + tag("0.8b", nw8)
    for fname, data in (("detect_wording_rows.csv", rows), ("detect_wording_audit.csv", audits), ("detect_wording_names.csv", names)):
        write_csv(out / fname, data)
    S = {(m, w, k, var): summ(rows, audits, m, w, k, var) for m in ("4b", "0.8b") for w in WORDINGS for k in KINDS
         for var in ("blocked", "irrelevant_blocker")}
    if args.selftest:
        report(args, out, rows, audits, S, raw4, raw8, keys4, keys8)          # exercises the report code as well
        bad = [(m, w, k, var) for (m, w, k, var), s in S.items() if w != "w0" and (m == "4b" or k == "c4") and s != S[(m, "w0", k, var)]]
        msg = f"selftest: {len(bad)} summaries differ from the original wording" + (f": {bad}" if bad else " (all identical)")
        (out / "SELFTEST.md").write_text(msg + "\n")
        print(msg)
        sys.exit(1 if bad else 0)
    report(args, out, rows, audits, S, raw4, raw8, keys4, keys8)


def report(args, out, rows, audits, S, raw4, raw8, keys4, keys8):
    R4, R8 = [json.loads(l) for l in open(raw4)], [json.loads(l) for l in open(raw8)]
    n4 = collections.Counter(r["item_id"].split("_")[2] + "_" + r["item_id"].split("_")[3] for r in R4)
    md = ["# Detection prompts in other wordings (DESIGN §22, checklist P2-4): results", "",
          "- Generated by `code/detect_wording.py analyze`; per item: `detect_wording_rows.csv`, `detect_wording_audit.csv`, `detect_wording_names.csv`"
          " (they include the same three arms in the original wording; column `source`: s13 / o3 / c4 are the original wording). Decision rules fixed before the run (DESIGN §22).",
          f"- 4B items completed: {dict(n4)} (26 expected per arm); median generated length {statistics.median(r.get('n_gen', 0) for r in R4):.0f} tokens, "
          f"items that used all 400 tokens: {sum(r.get('n_gen', 0) >= 400 for r in R4)}. 0.8B items completed: {len(R8)} (52 expected).",
          f"- JSON keys (4B): {', '.join(f'{s_} {list(k)} ×{v}' for (s_, k), v in keys4.most_common())}.", ""]
    md += ["## 1. Primary metric: 4B, obstacle label in blocked scenes (r15 audit), no list (o3) vs listing the objects, paired by family", "",
           "| Wording | o3 right | List right | Only o3 right | Only list right | exact McNemar p | Verdict |", "|---|---|---|---|---|---|---|"]
    verdicts = {}
    for w in WORDINGS:
        sl, so = (("s13", "o3") if w == "w0" else (f"{w}_list", f"{w}_o3"))
        no, nl, b, c, p = pair(audits, "4b", so, sl)
        found = (S[("4b", w, "o3", "blocked")]["obstacle_found"], S[("4b", w, "list", "blocked")]["obstacle_found"])
        v, notes = verdict_w(no, nl, b, c, p, found)
        verdicts[w] = v
        md.append(f"| {NAME[w]} | {no}/13 | {nl}/13 | {b} | {c} | {fmt_p(p)} | {v}" + (f" ({'; '.join(notes)})" if notes else "") + " |")
    k = sum(verdicts[w].startswith("replicated") for w in ("w1", "w2"))
    overall = ("robust to wording: replicated under both new wordings" if k == 2 else "partial: replicated under only one new wording" if k == 1 else "not robust: not replicated under either new wording")
    md += ["", f"- **Pre-registered verdict (two new wordings): {overall}**. The original wording (§15) for reference: o3 13/13 vs §13 4/13, 9 to 0, p = 0.004.", ""]
    md += ["## 2. Secondary metrics", "", "### 2.1 Practical: blocked execution with the closed 4-word vocabulary (c4) (r15, scan, T = 30°)", "",
           "| Model | Wording | Execution | Wilson 95% | Verdict (≥ 10 executes; ≤ 4 cannot execute) |", "|---|---|---|---|---|"]
    for m in ("4b", "0.8b"):
        for w in WORDINGS:
            s = S[(m, w, "c4", "blocked")]
            lo, hi = wilson(s["exec_r15"], 13)
            md.append(f"| {m} | {NAME[w]} | {s['exec_r15']}/13 | {lo:.2f}–{hi:.2f} | {practical(s['exec_r15']) if w != 'w0' else '(original wording)'} |")
    md += ["", "### 2.2 4B per arm (blocked, n = 13)", "",
           "| Wording | Arm | Obstacle boxed | Obstacle label right | All three balls named with task words | All boxes one label | Execution r15 | Execution r14 | Ceiling with oracle identities |", "|---|---|---|---|---|---|---|---|---|"]
    for w in WORDINGS:
        for kk in KINDS:
            s = S[("4b", w, kk, "blocked")]
            md.append(f"| {NAME[w]} | {NAME[kk]} | {s['obstacle_found']}/13 | {s['obstacle_labelled']}/13 | {s['balls_labelled']}/13 | {s['all_same']}/13 | "
                      f"{s['exec_r15']}/13 | {s['exec_r14']}/13 | {s['oracle_id']}/13 |")
    md += ["", "### 2.3 4B per arm (irrelevant_blocker, n = 13; the original ball's path is clear, so execution success means pushing the original ball successfully)", "",
           "| Wording | Arm | Obstacle boxed | Obstacle label right | All three balls named with task words | Execution r15 | Execution r14 |", "|---|---|---|---|---|---|---|"]
    for w in WORDINGS:
        for kk in KINDS:
            s = S[("4b", w, kk, "irrelevant_blocker")]
            md.append(f"| {NAME[w]} | {NAME[kk]} | {s['obstacle_found']}/13 | {s['obstacle_labelled']}/13 | {s['balls_labelled']}/13 | {s['exec_r15']}/13 | {s['exec_r14']}/13 |")
    md += ["", "### 2.4 Three wordings together (4B, blocked)", ""]
    for kk in KINDS:
        tot_l = sum(S[("4b", w, kk, "blocked")]["obstacle_labelled"] for w in WORDINGS)
        tot_e = sum(S[("4b", w, kk, "blocked")]["exec_r15"] for w in WORDINGS)
        md.append(f"- {NAME[kk]}: obstacle label right {tot_l}/39, execution r15 {tot_e}/39.")
    md += ["", "### 2.5 0.8B (closed 4 words, two new wordings)", "",
           "| Wording | Variant | Obstacle boxed | Obstacle label right | All three balls named with task words | Execution r15 | Execution r14 |", "|---|---|---|---|---|---|---|"]
    for w in WORDINGS:
        for var in ("blocked", "irrelevant_blocker"):
            s = S[("0.8b", w, "c4", var)]
            md.append(f"| {NAME[w]} | {var} | {s['obstacle_found']}/13 | {s['obstacle_labelled']}/13 | {s['balls_labelled']}/13 | {s['exec_r15']}/13 | {s['exec_r14']}/13 |")
    md += ["", "## 3. Blocked, per item (4B, r15 audit; ✗ = wrong label)", "",
           "| Family | " + " | ".join(f"{NAME[w]}·{NAME[kk]}" for w in ("w1", "w2") for kk in ("list", "o3")) + " |", "|---|---|---|---|---|"]
    A = {(a["source"], a["base_id"]): a for a in audits if a["model"] == "4b" and a["rule"] == "r15" and a["variant"] == "blocked"}
    for base in sorted({a["base_id"] for a in audits if a["model"] == "4b" and a["variant"] == "blocked"}):
        md.append(f"| {base} | " + " | ".join((A.get((f"{w}_{kk}", base)) or {}).get("labels") or "(no boxes)" for w in ("w1", "w2") for kk in ("list", "o3")) + " |")
    (out / "RESULTS_DETECT_WORDING.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["items", "analyze"])
    ap.add_argument("--a-package", type=Path, default=Path("A_scene_handoff_named"))
    ap.add_argument("--items", type=Path, default=Path("vlm_qa/items"))
    ap.add_argument("--results13", type=Path, default=Path("vlm_qa/results/1204/qwen3.5-4b"), help="(load_all compatibility)")
    ap.add_argument("--results4b-1204", type=Path, default=Path("vlm_qa/results/1204/qwen3.5-4b"))
    ap.add_argument("--results4b-1205", type=Path, default=Path("vlm_qa/results/1205/qwen3.5-4b"))
    ap.add_argument("--results08-1205", type=Path, default=Path("vlm_qa/results/1205/qwen3.5-0.8b"))
    ap.add_argument("--results4b", type=Path, default=Path("vlm_qa/results/1207/qwen3.5-4b"))
    ap.add_argument("--results08", type=Path, default=Path("vlm_qa/results/1207/qwen3.5-0.8b"))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("vlm_qa/results/1207/detect_wording"))
    args = ap.parse_args()
    {"items": cmd_items, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
