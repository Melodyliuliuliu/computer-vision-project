"""Pre-registered analysis of the numeric-angle run (DESIGN.md §12 and its 22:06 supplement). Written before any
result of the thinking run was seen; tested on the two controls and the smoke test only.

Runs (all Qwen3.5-4B, items/angle_items.jsonl, 13 blocked then 13 irrelevant_blocker):
  thinking - raw_s1_angle_think4096.jsonl (thinking, budget 4096 + Qwen's forced stop, README thinking sampling)
  direct   - raw_s1_angle_direct.jsonl   (thinking off, greedy, prefill '{"object": "': direct answer; main control)
  nothink  - raw_s1_angle_nothink.jsonl  (thinking off, greedy, 128 tokens: the pre-registered control; descriptive)
Scoring: the straight-line disc model of make_fp_handoff.py (margin 0). Execution success at tolerance T = the chosen
object, pushed straight at angle_deg, touches the target first and the target leaves within T of the goal direction.
A run that is still going is analysed on the items it has finished (the report says how many).

Usage (from force-physics-research):
  python -I vlm_qa/code/analyze_angle.py --a-package A_scene_handoff_named --items vlm_qa/items \
      --results vlm_qa/results/1204/qwen3.5-4b --out vlm_qa/results/1204/angle
"""
import argparse, csv, json, math, re, statistics, sys
from pathlib import Path

from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_fp_handoff import ang_diff, straight_push  # noqa: E402

RUNS = {"thinking": "raw_s1_angle_think4096.jsonl", "direct": "raw_s1_angle_direct.jsonl",
        "nothink": "raw_s1_angle_nothink.jsonl"}
LABEL = {"thinking": "thinking on (≤ 4096 tokens)", "direct": "thinking off, direct answer (JSON opening prefilled)",
         "nothink": "thinking off, pre-registered control (128 tokens)"}
TOLS = (20, 30, 45)
W, H = 832, 480
PAIR = re.compile(r"\(\s*(\d{1,4}(?:\.\d+)?)\s*,\s*(\d{1,4}(?:\.\d+)?)\s*\)")
ANGLE_LINE = re.compile(r"atan|arctan|tan\s*\(|tan\^|degrees|°", re.I)


def mcnemar(b, c):
    return 1.0 if b + c == 0 else min(1.0, 2 * stats.binom.cdf(min(b, c), b + c, 0.5))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def wilcoxon_exact(x, y):
    d = [a - b for a, b in zip(x, y) if a != b]
    if len(d) < 1:
        return float("nan")
    try:
        return float(stats.wilcoxon(d, zero_method="wilcox", method="exact").pvalue)
    except ValueError:
        return float(stats.wilcoxon(d, zero_method="wilcox").pvalue)


def centre_angle(c, t, aspect=False):
    dx, dy = t[0] - c[0], t[1] - c[1]
    if aspect:                       # angle computed in a 0-1000 x 0-1000 frame without aspect correction
        dx, dy = dx / W, dy / H
    return math.degrees(math.atan2(-dy, dx)) % 360


def reasoning(text):
    return text.split("</think>", 1)[0] if "</think>" in text else text


def score(run, r, it, orc, goal):
    parsed = r.get("parsed")
    if run == "thinking" and "</think>" not in r.get("text", ""):
        parsed = None                                  # same rule as analyze_vlm.py / make_fp_handoff.py
    colors = it["colors"]
    obj = (parsed or {}).get("object", "")
    hit = [k for k in ("primary", "alternate") if colors[k] in obj]
    role = hit[0] if len(hit) == 1 else None
    ang = (parsed or {}).get("angle_deg")
    row = dict(run=run, item_id=it["item_id"], base_id=it["base_id"], variant=it["variant"], chosen_role=role or "",
               legal=bool(role and role in it["legal"]), angle_deg="" if ang is None else round(ang, 2),
               parse_ok=role is not None and ang is not None, forced=r.get("forced") or "", n_gen=r.get("n_gen"),
               n_think=r.get("n_think"), sec=r.get("sec"))
    objs, obst = orc["objects"], orc["obstacles"]
    if row["parse_ok"]:
        fc, td = straight_push(objs, obst, role, ang)
        err = None if td is None else ang_diff(td, goal)
        c, t = objs[role]["center_px"], objs["target"]["center_px"]
        ca, da = centre_angle(c, t), centre_angle(c, t, aspect=True)
        row.update(first_contact=fc, target_dir_error_deg="" if err is None else round(err, 2), hit_first=fc == "target",
                   centre_angle_deg=round(ca, 2), angle_err_centre_deg=round(ang_diff(ang, ca), 2),
                   aspect_angle_deg=round(da, 2), closer_to_aspect=ang_diff(ang, da) < ang_diff(ang, ca),
                   sign_flip=ang_diff(ang, (-ca) % 360) <= 10 and ang_diff(ang, (-ca) % 360) < ang_diff(ang, ca),
                   hit_halfwidth_deg=round(math.degrees(math.asin(min(1.0, (objs[role]["radius_px"] + objs["target"]["radius_px"]) / math.dist(c, t)))), 2))
        for T in TOLS:
            row[f"success_T{T}"] = fc == "target" and err is not None and err <= T
    else:
        row.update(first_contact="unparsed", hit_first=False, **{f"success_T{T}": False for T in TOLS})
    return row


def coords_check(text, orc):
    """Exploratory: (x, y) pairs in the reasoning; nearest-object distance in the pixel frame vs a 0-1000 frame."""
    pts = [o["center_px"] for o in orc["objects"].values()] + [o["center_px"] for o in orc["obstacles"]]
    out = []
    for m in PAIR.finditer(reasoning(text)):
        x, y = float(m.group(1)), float(m.group(2))
        dp = min(math.dist((x, y), p) for p in pts)
        dn = min(math.dist((x * W / 1000, y * H / 1000), p) for p in pts)
        out.append((dp, dn))
    return out


def fmt_md(s):
    return s.replace("`", "'").replace("|", "/").replace("\n", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-package", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--think-file", default=RUNS["thinking"], help="override (smoke test of this script)")
    args = ap.parse_args()
    RUNS["thinking"] = args.think_file
    items = {json.loads(l)["item_id"]: json.loads(l) for l in open(args.items / "angle_items.jsonl")}
    man = {(v["base_id"], v["variant"]): v for v in json.loads((args.a_package / "data/manifest_blender.json").read_text())["variants"]}
    rows, raw, coords = [], {}, {}
    for run, fn in RUNS.items():
        p = args.results / fn
        if not p.exists():
            continue
        raw[run] = {}
        coords[run] = []
        for line in open(p):
            r = json.loads(line)
            it = items[r["item_id"]]
            v = man[(it["base_id"], it["variant"])]
            orc = json.loads((args.a_package / v["oracle_json"]).read_text())
            goal = float(next(csv.DictReader(open(args.a_package / v["input_csv"])))["target_indirect_force_angle"])
            rows.append(score(run, r, it, orc, goal))
            raw[run][r["item_id"]] = r
            coords[run] += coords_check(r.get("text", ""), orc)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "angle_rows.csv", "w", newline="") as f:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    by = {(r["run"], r["variant"]): [x for x in rows if x["run"] == r["run"] and x["variant"] == r["variant"]] for r in rows}
    md = ["# Numeric-angle I-act (DESIGN §12): results", "",
          "- Generated by `code/analyze_angle.py`; per-item data: `angle_rows.csv`. The criteria were fixed before the runs (DESIGN §12, including the 22:06 addendum).",
          "- Scoring: straight-line disc model, margin 0. Execution success (T) = the chosen ball, pushed in a straight line at the model's angle, first hits the red ball, and the red ball's direction is within T of the goal.", ""]
    md += ["## 1. Completion", "", "| Run | blocked done | irrelevant done | Parsed (blocked / irrelevant) | Forced ending | Seconds per item (median) |",
           "|---|---|---|---|---|---|"]
    for run in raw:
        B, I = by.get((run, "blocked"), []), by.get((run, "irrelevant_blocker"), [])
        allr = B + I
        forced = sum(bool(x["forced"]) for x in allr)
        md.append(f"| {LABEL[run]} | {len(B)}/13 | {len(I)}/13 | {sum(x['parse_ok'] for x in B)} / {sum(x['parse_ok'] for x in I)} | "
                  f"{forced}/{len(allr)} | {statistics.median(x['sec'] for x in allr):.0f} |")

    md += ["", "## 2. Primary metric: execution success on blocked (T = 30°)", ""]
    for run in raw:
        B = by.get((run, "blocked"), [])
        k = sum(x["success_T30"] for x in B)
        lo, hi = wilson(k, len(B))
        line = f"- {LABEL[run]}: **{k}/{len(B)}** (Wilson 95% {lo:.2f}–{hi:.2f})"
        if run == "thinking":
            verdict = ("reasoning makes up for execution" if k >= 9 else "reasoning does not make up for execution" if k <= 3 else "partial") if len(B) == 13 else "not finished, no verdict"
            notes = []
            allr = B + by.get((run, "irrelevant_blocker"), [])
            if sum(bool(x["forced"]) for x in allr) * 2 > len(allr):
                notes.append("the budget was too small for the reasoning to finish")
            if sum(not x["parse_ok"] for x in B) > 3:
                notes.append("format problems")
            line += f". **Pre-registered verdict: {verdict}**" + (f" (note: {'; '.join(notes)})" if notes else "")
        md.append(line)
    md += ["", "Criteria: ≥ 9/13 reasoning makes up for execution (equivalent to aiming precisely at the red ball's centre on every item); ≤ 3/13 it does not; 4–8/13 partial.", ""]

    md += ["## 3. Secondary metrics", "", "### 3.1 blocked: hitting the red ball first, different tolerances", "",
           "| Run | Chose alternate | Hit the red ball first (any direction) | T = 20° | T = 30° | T = 45° |", "|---|---|---|---|---|---|"]
    for run in raw:
        B = by.get((run, "blocked"), [])
        md.append(f"| {LABEL[run]} | {sum(x['chosen_role'] == 'alternate' for x in B)}/{len(B)} | {sum(x['hit_first'] for x in B)}/{len(B)} | "
                  + " | ".join(f"{sum(x[f'success_T{T}'] for x in B)}/{len(B)}" for T in TOLS) + " |")
    md += ["", "### 3.2 Does the object choice replicate §11 (alternate ≥ 11/13 and specificity ≥ 0.3)?", ""]
    for run in raw:
        B, I = by.get((run, "blocked"), []), by.get((run, "irrelevant_blocker"), [])
        if not B or not I:
            md.append(f"- {LABEL[run]}: no irrelevant results yet, specificity not computed.")
            continue
        ab, ai = sum(x["chosen_role"] == "alternate" for x in B), sum(x["chosen_role"] == "alternate" for x in I)
        spec = ab / len(B) - ai / len(I)
        ok = "replicated" if (len(B) == 13 and ab >= 11 and spec >= 0.3) else "not replicated"
        md.append(f"- {LABEL[run]}: blocked chose the alternate {ab}/{len(B)}, irrelevant chose the alternate {ai}/{len(I)}, specificity {spec:+.2f} → {ok if run == 'thinking' else '(control, descriptive only)'}")
    md += ["", "### 3.3 Angle error: model angle minus the angle at which the chosen ball points at the red ball's centre (degrees)", "",
           "| Run | Variant | n (parsed) | Median | Interquartile range | Error ≤ half-width needed to hit the red ball |", "|---|---|---|---|---|---|"]
    for run in raw:
        for var in ("blocked", "irrelevant_blocker"):
            S = [x for x in by.get((run, var), []) if x["parse_ok"]]
            if not S:
                continue
            e = sorted(x["angle_err_centre_deg"] for x in S)
            q = statistics.quantiles(e, n=4) if len(e) >= 2 else [e[0], e[0], e[0]]
            md.append(f"| {LABEL[run]} | {var} | {len(S)} | {statistics.median(e):.1f} | {q[0]:.1f}–{q[2]:.1f} | "
                      f"{sum(x['angle_err_centre_deg'] <= x['hit_halfwidth_deg'] for x in S)}/{len(S)} |")
    md += ["", "### 3.4 Paired with thinking off (blocked, by family)", ""]
    if "thinking" in raw:
        T_ = {x["base_id"]: x for x in by.get(("thinking", "blocked"), [])}
        for ctrl in ("direct", "nothink"):
            if ctrl not in raw:
                continue
            C_ = {x["base_id"]: x for x in by.get((ctrl, "blocked"), [])}
            fam = sorted(set(T_) & set(C_))
            b = sum(T_[f]["success_T30"] and not C_[f]["success_T30"] for f in fam)
            c = sum(C_[f]["success_T30"] and not T_[f]["success_T30"] for f in fam)
            both = [f for f in fam if T_[f]["parse_ok"] and C_[f]["parse_ok"]]
            pw = wilcoxon_exact([T_[f]["angle_err_centre_deg"] for f in both], [C_[f]["angle_err_centre_deg"] for f in both])
            tag = " (main control)" if ctrl == "direct" else " (pre-registered control, descriptive only)"
            md.append(f"- vs {LABEL[ctrl]}{tag}: execution success (T = 30°): families where only thinking succeeded: {b}, where only the control succeeded: {c}; exact McNemar p = {mcnemar(b, c):.3f}; "
                      f"angle errors paired over {len(both)} families, exact Wilcoxon p = {pw:.3f}.")
    md += ["", "### 3.5 irrelevant: split by the chosen ball", "", "| Run | Chose original: execution success T = 30° | Chose alternate: execution success T = 30° |", "|---|---|---|"]
    for run in raw:
        I = by.get((run, "irrelevant_blocker"), [])
        if not I:
            continue
        P = [x for x in I if x["chosen_role"] == "primary"]
        A = [x for x in I if x["chosen_role"] == "alternate"]
        md.append(f"| {LABEL[run]} | {sum(x['success_T30'] for x in P)}/{len(P)} | {sum(x['success_T30'] for x in A)}/{len(A)} |")

    md += ["", "## 4. Exploratory (not part of the criteria)", "", "| Run | Closer to the angle without aspect-ratio correction | Upside down (≤ 10°) | (x, y) pairs in the reasoning | Median distance to nearest object: as pixels / as 0–1000 | Pairs better explained by 0–1000 |",
           "|---|---|---|---|---|---|"]
    for run in raw:
        S = [x for x in rows if x["run"] == run and x["parse_ok"]]
        cc = coords[run]
        dp = statistics.median(d[0] for d in cc) if cc else float("nan")
        dn = statistics.median(d[1] for d in cc) if cc else float("nan")
        md.append(f"| {LABEL[run]} | {sum(x['closer_to_aspect'] for x in S)}/{len(S)} | {sum(x['sign_flip'] for x in S)}/{len(S)} | {len(cc)} | "
                  f"{dp:.0f} / {dn:.0f} px | {sum(d[1] < d[0] for d in cc)}/{len(cc)} |")
    if "thinking" in raw:
        md += ["", "### 4.1 blocked per item (thinking on)", "",
               "| Family | Chosen ball | Angle | Angle to centre | Error | Half-width needed to hit the red ball | First contact | Red ball direction error | Reasoning tokens | Forced ending |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for x in by.get(("thinking", "blocked"), []):
            md.append(f"| {x['base_id']} | {x['chosen_role'] or 'parse failure'} | {x['angle_deg']} | {x.get('centre_angle_deg', '')} | "
                      f"{x.get('angle_err_centre_deg', '')} | {x.get('hit_halfwidth_deg', '')} | {x['first_contact']} | "
                      f"{x.get('target_dir_error_deg', '')} | {x['n_think']} | {x['forced'] or 'no'} |")
        md += ["", "### 4.2 Sentences in the reasoning that compute the angle (at most 2 per item, verbatim, cut to 200 characters)", ""]
        for iid, r in raw["thinking"].items():
            if items[iid]["variant"] != "blocked":
                continue
            lines = [l.strip() for l in reasoning(r["text"]).splitlines() if ANGLE_LINE.search(l)]
            if lines:
                md.append(f"- {items[iid]['base_id']}: " + " ⏐ ".join(f"`{fmt_md(l[:200])}`" for l in lines[-2:]))
    (args.out / "RESULTS_ANGLE.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
