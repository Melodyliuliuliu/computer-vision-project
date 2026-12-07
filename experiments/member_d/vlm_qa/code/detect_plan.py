"""DESIGN §13: Qwen3.5-4B as an object detector only; the geometry is done in code.

Question: in §12 the 4B's in-language reasoning executed 2/13 blocked pushes, while the coordinates it wrote looked
accurate in its own (0-1000) frame. Is the 4B's PERCEPTION precise enough for execution once the geometry is done by
code? (If yes, the execution bottleneck is the reasoning over coordinates, not seeing.)

Subcommands (run from force-physics-research):
  items    write vlm_qa/items/detect_items.jsonl: the 26 first frames of §12, one detection prompt each (cond I-detect)
  oracle   both planners on A's oracle geometry = the ceiling (uses no model output)
  analyze  parse the 4B's boxes, plan on the detected geometry, score the plan on the oracle geometry

Planners (straight-line disc model of make_fp_handoff.straight_push, margin 0, the same as §2.6 and §12):
  scan   (main)      For each candidate, sweep every push angle (0.05 deg). Feasible = the candidate touches the red
                     ball first and the red ball leaves within 30 deg of the goal. Push the candidate whose widest
                     contiguous feasible interval is widest, at the middle of that interval.
  centre (secondary) Push each candidate straight at the red ball's centre; keep those that touch the red ball first;
                     take the one whose red-ball direction is closest to the goal.
  fallback           (either planner, when it finds nothing) the candidate whose centre line points closest to the goal,
                     pushed at the red ball's centre.
Detected geometry: box centre = object centre, radius = mean of the box's half-width and half-height. A box whose label
names red / the primary's colour / the alternate's colour is that ball (first such box); labels with "shadow" or
"table" are ignored; every other box is a fixed obstacle. Coordinates are read in Qwen's 0-1000 frame (main) and, as a
secondary check, as pixels.
Scoring: the planned (object, angle) is pushed on A's oracle geometry; success at T = the red ball is touched first
and leaves within T of the goal (T = 20 / 30 / 45; 30 is the main tolerance), exactly as in §12.
"""
import argparse, csv, json, math, re, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_angle import centre_angle, mcnemar, wilson  # noqa: E402
from make_fp_handoff import ang_diff, straight_push  # noqa: E402

W, H = 832, 480
STEP = 0.05
T_PLAN = 30
TOLS = (20, 30, 45)
RAW = "raw_s1_detect.jsonl"
PROMPT = ("This is a top-down view of a flat tabletop. Detect every object on the table: the red {noun}, the cyan {noun}, "
          "the orange {noun}, and any other objects. Reply with JSON only, a list in this form: "
          '[{{"label": "<color and type of the object>", "bbox_2d": [x1, y1, x2, y2]}}, ...]')
PREFILL = "```json\n["
OBJ = re.compile(r"\{[^{}]*\}")
BOX_KEYS = ("bbox_2d", "bbox", "box_2d", "box")
FAR = {"center_px": [-1e6, -1e6], "radius_px": 0.0}


def load_scene(a_pkg, man, it):
    v = man[(it["base_id"], it["variant"])]
    orc = json.loads((a_pkg / v["oracle_json"]).read_text())
    goal = float(next(csv.DictReader(open(a_pkg / v["input_csv"])))["target_indirect_force_angle"])
    return orc, goal


def parse_dets(text):
    dets = []
    for m in OBJ.finditer(PREFILL + text):
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        b = next((d[k] for k in BOX_KEYS if k in d), None)
        if isinstance(b, list) and len(b) == 4 and all(isinstance(x, (int, float)) for x in b):
            dets.append((str(d.get("label", "")).lower(), [float(x) for x in b]))
    return dets


def geometry(dets, colors, frame):
    sx, sy = (W / 1000, H / 1000) if frame == "k" else (1.0, 1.0)
    objs, obst = {}, []
    for label, (x1, y1, x2, y2) in dets:
        if "shadow" in label or "table" in label:
            continue
        c = [(x1 + x2) / 2 * sx, (y1 + y2) / 2 * sy]
        r = (abs(x2 - x1) * sx + abs(y2 - y1) * sy) / 4
        role = next((k for k in ("target", "primary", "alternate") if colors[k] in label), None)
        if role is None:
            obst.append(dict(id=f"det_{len(obst) + 1}", center_px=c, radius_px=r))
        elif role not in objs:
            objs[role] = dict(center_px=c, radius_px=r)
    return objs, obst


def circ_runs(mask):
    """(start index, length) of each contiguous True run of a circular boolean list."""
    n = len(mask)
    if all(mask):
        return [(0, n)]
    if not any(mask):
        return []
    s0 = mask.index(False)
    out, start, cur = [], None, 0
    for k in range(1, n + 1):
        i = (s0 + k) % n
        if mask[i]:
            if cur == 0:
                start = i
            cur += 1
        elif cur:
            out.append((start, cur))
            cur = 0
    return out


def plan(objs, obst, goal, mode):
    roles = [r for r in ("primary", "alternate") if r in objs]
    if "target" not in objs or not roles:
        return None, None, "missing"
    full = dict(objs)
    for r in ("primary", "alternate"):
        full.setdefault(r, FAR)
    t = full["target"]["center_px"]
    if mode == "scan":
        best = None
        for role in roles:
            mask = []
            for k in range(int(round(360 / STEP))):
                fc, td = straight_push(full, obst, role, k * STEP)
                mask.append(fc == "target" and ang_diff(td, goal) <= T_PLAN)
            for start, length in circ_runs(mask):
                if best is None or length > best[0]:
                    best = (length, role, ((start + (length - 1) / 2) * STEP) % 360)
        if best:
            return best[1], best[2], "scan"
    else:
        cands = []
        for role in roles:
            a = centre_angle(full[role]["center_px"], t)
            fc, td = straight_push(full, obst, role, a)
            if fc == "target":
                cands.append((ang_diff(td, goal), role, a))
        if cands:
            _, role, a = min(cands)
            return role, a, "centre"
    role = min(roles, key=lambda r: ang_diff(centre_angle(full[r]["center_px"], t), goal))
    return role, centre_angle(full[role]["center_px"], t), "fallback"


def score(orc, goal, role, ang):
    if role is None:
        return dict(first_contact="no_plan", hit_first=False, target_dir_error_deg="", **{f"success_T{T}": False for T in TOLS})
    fc, td = straight_push(orc["objects"], orc["obstacles"], role, ang)
    err = None if td is None else ang_diff(td, goal)
    return dict(first_contact=fc, hit_first=fc == "target", target_dir_error_deg="" if err is None else round(err, 2),
                **{f"success_T{T}": fc == "target" and err is not None and err <= T for T in TOLS})


def cmd_items(args):
    out = []
    for line in open(args.items / "angle_items.jsonl"):
        it = json.loads(line)
        assert set(it["colors"].values()) == {"red", "cyan", "orange"}, it["item_id"]
        d = {k: it[k] for k in ("base_id", "variant", "colors", "image", "shape", "legal", "eval_group", "layout_group",
                                "goal_deg", "study")}
        d.update(item_id=f"s1_detect_{it['base_id']}_{it['variant']}", source_item_id=it["item_id"], cond="I-detect",
                 kind="gen", prompt=PROMPT.format(noun=it["shape"]))
        out.append(d)
    p = args.items / "detect_items.jsonl"
    p.write_text("".join(json.dumps(d) + "\n" for d in out))
    print(f"wrote {p} ({len(out)} items); prompt of the first:\n{out[0]['prompt']}")


def oracle_rows(a_pkg, man, items):
    rows = []
    for it in items:
        orc, goal = load_scene(a_pkg, man, it)
        for mode in ("scan", "centre"):
            role, ang, how = plan(orc["objects"], orc["obstacles"], goal, mode)
            rows.append(dict(base_id=it["base_id"], variant=it["variant"], planner=mode, role=role, angle=round(ang, 2), how=how,
                             **score(orc, goal, role, ang)))
    return rows


def cmd_oracle(args):
    man = {(v["base_id"], v["variant"]): v for v in json.loads((args.a_package / "data/manifest_blender.json").read_text())["variants"]}
    items = [json.loads(l) for l in open(args.items / "detect_items.jsonl")]
    rows = oracle_rows(args.a_package, man, items)
    for mode in ("scan", "centre"):
        for var in ("blocked", "irrelevant_blocker"):
            R = [r for r in rows if r["planner"] == mode and r["variant"] == var]
            print(f"oracle {mode:6s} {var:18s} alternate {sum(r['role'] == 'alternate' for r in R)}/{len(R)}  "
                  + "  ".join(f"T{T} {sum(r[f'success_T{T}'] for r in R)}/{len(R)}" for T in TOLS)
                  + f"  fallback {sum(r['how'] == 'fallback' for r in R)}")
    for r in rows:
        if r["variant"] == "blocked":
            print(r)


def cmd_analyze(args):
    man = {(v["base_id"], v["variant"]): v for v in json.loads((args.a_package / "data/manifest_blender.json").read_text())["variants"]}
    items = [json.loads(l) for l in open(args.items / "detect_items.jsonl")]
    raw = {json.loads(l)["item_id"]: json.loads(l) for l in open(args.results / RAW)} if (args.results / RAW).exists() else {}
    ang12 = {r["item_id"]: r for r in csv.DictReader(open(args.angle_rows))} if args.angle_rows.exists() else {}
    orows = {(r["base_id"], r["variant"], r["planner"]): r for r in oracle_rows(args.a_package, man, items)}
    rows = []
    for it in items:
        r = raw.get(it["item_id"])
        if r is None:
            continue
        orc, goal = load_scene(args.a_package, man, it)
        dets = parse_dets(r.get("text", ""))
        for frame in ("k", "px"):
            objs, obst = geometry(dets, it["colors"], frame)
            loc = {k: math.dist(objs[k]["center_px"], orc["objects"][k]["center_px"]) for k in ("target", "primary", "alternate") if k in objs}
            for o in orc["obstacles"]:
                if obst:
                    loc[o["id"]] = min(math.dist(d["center_px"], o["center_px"]) for d in obst)
            for mode in ("scan", "centre"):
                role, ang, how = plan(objs, obst, goal, mode)
                orow = orows[(it["base_id"], it["variant"], mode)]
                t12 = ang12.get(it["source_item_id"], {})
                rows.append(dict(item_id=it["item_id"], base_id=it["base_id"], variant=it["variant"], frame=frame, planner=mode,
                                 n_boxes=len(dets), found_target="target" in objs, found_primary="primary" in objs,
                                 found_alternate="alternate" in objs, n_obst_det=len(obst), n_obst_true=len(orc["obstacles"]),
                                 loc_err_target=round(loc.get("target", float("nan")), 1),
                                 loc_err_primary=round(loc.get("primary", float("nan")), 1),
                                 loc_err_alternate=round(loc.get("alternate", float("nan")), 1),
                                 loc_err_obstacle=round(min((v for k, v in loc.items() if k.startswith("obstacle")), default=float("nan")), 1),
                                 role=role or "", angle="" if ang is None else round(ang, 2), how=how,
                                 oracle_role=orow["role"], oracle_angle=orow["angle"],
                                 angle_err_vs_oracle="" if ang is None or role != orow["role"] else round(ang_diff(ang, orow["angle"]), 2),
                                 success12_T30=t12.get("success_T30", ""), **score(orc, goal, role, ang)))
    args.out.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(args.out / "detect_rows.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    def sel(frame, mode, var):
        return [x for x in rows if x["frame"] == frame and x["planner"] == mode and x["variant"] == var]

    def osel(mode, var):
        return [r for (b, v, m), r in orows.items() if m == mode and v == var]

    md = ["# 4B detects only, code computes the geometry (DESIGN §13): results", "",
          "- Generated by `code/detect_plan.py analyze`; per-item data: `detect_rows.csv`. The criteria were fixed before the runs (DESIGN §13).",
          "- Scoring as in §12: the planned (object, angle) is pushed in a straight line on A's oracle geometry; it counts as a success only if it first hits the red ball and the red ball's direction is within T of the goal.", ""]
    B = sel("k", "scan", "blocked")
    md += ["## 1. Detection", "", "| Reading | Variant | Done | All three balls found | Obstacle count matches | Median localisation error px: red ball / original ball / alternate ball / obstacle |", "|---|---|---|---|---|---|"]
    for frame, fl in (("k", "0–1000 (main)"), ("px", "pixels (secondary)")):
        for var in ("blocked", "irrelevant_blocker"):
            X = sel(frame, "scan", var)
            if not X:
                continue
            med = lambda k: statistics.median([x[k] for x in X if not math.isnan(x[k])] or [float("nan")])  # noqa: E731
            md.append(f"| {fl} | {var} | {len(X)}/13 | {sum(x['found_target'] and x['found_primary'] and x['found_alternate'] for x in X)}/{len(X)} | "
                      f"{sum(x['n_obst_det'] == x['n_obst_true'] for x in X)}/{len(X)} | "
                      f"{med('loc_err_target'):.1f} / {med('loc_err_primary'):.1f} / {med('loc_err_alternate'):.1f} / {med('loc_err_obstacle'):.1f} |")
    md += ["", "## 2. Primary metric: blocked, scan planner, 0–1000 reading, T = 30°", ""]
    ok = sum(x["success_T30"] for x in B)
    lo, hi = wilson(ok, len(B))
    ceil = sum(r["success_T30"] for r in osel("scan", "blocked"))
    verdict = ("perception is precise enough: 4B detection + code geometry can execute" if ok >= 10 else "perception is not precise enough either" if ok <= 4 else "partial") if len(B) == 13 else "not finished, no verdict"
    notes = []
    if sum(not (x["found_target"] and (x["found_primary"] or x["found_alternate"])) for x in B) > 3:
        notes.append("format or detection problems: more than 3 blocked items did not yield a usable detection")
    md += [f"- **{ok}/{len(B)}** (Wilson 95% {lo:.2f}–{hi:.2f}); upper bound of the same planner with oracle geometry: {ceil}/13.",
           f"- **Pre-registered verdict: {verdict}**" + (f" (note: {'; '.join(notes)})" if notes else ""),
           "- Criteria: ≥ 10/13 perception is precise enough; ≤ 4/13 perception is not precise enough either; 5–9/13 partial.", ""]
    md += ["## 3. Secondary metrics", "", "| Planner | Reading | Variant | Chose alternate | Hit the red ball first | T = 20° | T = 30° | T = 45° | Used fallback | Oracle upper bound (T = 30°) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for mode in ("scan", "centre"):
        for frame in ("k", "px"):
            for var in ("blocked", "irrelevant_blocker"):
                X = sel(frame, mode, var)
                if not X:
                    continue
                md.append(f"| {mode} | {frame} | {var} | {sum(x['role'] == 'alternate' for x in X)}/{len(X)} | {sum(x['hit_first'] for x in X)}/{len(X)} | "
                          + " | ".join(f"{sum(x[f'success_T{T}'] for x in X)}/{len(X)}" for T in TOLS)
                          + f" | {sum(x['how'] == 'fallback' for x in X)} | {sum(r['success_T30'] for r in osel(mode, var))}/13 |")
    if B and all(x["success12_T30"] != "" for x in B):
        a = sum(x["success_T30"] and x["success12_T30"] != "True" for x in B)
        b = sum(x["success12_T30"] == "True" and not x["success_T30"] for x in B)
        md += ["", f"- Paired by family with §12 (4B with thinking gives the angle itself), blocked T = 30°: families where only this experiment succeeded: {a}, where only §12 succeeded: {b}, "
               f"exact McNemar p = {mcnemar(a, b):.3f} (the two set-ups differ; descriptive only)."]
    md += ["", "## 4. blocked per item (scan planner, 0–1000 reading)", "",
           "| Family | Boxes | All three balls found | Obstacles (detected/real) | Localisation error px: red / orig. / alt. / obst. | Plan: ball, angle | Oracle plan: ball, angle | Angle difference | Outcome |", "|---|---|---|---|---|---|---|---|---|"]
    for x in B:
        res = x["first_contact"] + (f", red ball off by {x['target_dir_error_deg']}°" if x["target_dir_error_deg"] != "" else "")
        md.append(f"| {x['base_id']} | {x['n_boxes']} | {'yes' if x['found_target'] and x['found_primary'] and x['found_alternate'] else 'no'} | "
                  f"{x['n_obst_det']}/{x['n_obst_true']} | {x['loc_err_target']} / {x['loc_err_primary']} / {x['loc_err_alternate']} / {x['loc_err_obstacle']} | "
                  f"{x['role'] or '—'}, {x['angle']} ({x['how']}) | {x['oracle_role']}, {x['oracle_angle']} | {x['angle_err_vs_oracle']} | "
                  f"{res}{', success' if x['success_T30'] else ''} |")
    (args.out / "RESULTS_DETECT.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["items", "oracle", "analyze"])
    ap.add_argument("--a-package", type=Path, default=Path("A_scene_handoff_named"))
    ap.add_argument("--items", type=Path, default=Path("vlm_qa/items"))
    ap.add_argument("--results", type=Path, default=Path("vlm_qa/results/1204/qwen3.5-4b"))
    ap.add_argument("--angle-rows", type=Path, default=Path("vlm_qa/results/1204/angle/angle_rows.csv"))
    ap.add_argument("--out", type=Path, default=Path("vlm_qa/results/1204/detect"))
    args = ap.parse_args()
    {"items": cmd_items, "oracle": cmd_oracle, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
