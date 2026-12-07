"""DESIGN §20 (D_DELIVERY_PLAN.md P1-2): do the straight-disc aiming windows of action_precision.py survive rigid-body
physics? Every push is simulated by `bullet_push.py` in A's own .blend scenes (Blender's Bullet, A's settings).

Arms (DESIGN §20):
  A8   A's settings (friction 0.55 on the objects, 0.8 table, 0.5 obstacles; restitution 0.65), speed 8 units/s (main)
  F0   every friction set to 0, speed 8: pipeline check (should reproduce the disc model)
  A4   A's settings, speed 4      A12  A's settings, speed 12     (speed sensitivity)

Pushes per arm:
  scan     every 0.05 deg over the disc model's "touches the target first" arc, widened by MARGIN deg on both sides
           (for a candidate with no such arc, the arc it would have without obstacles), for the blocked alternate,
           blocked primary, factual primary and factual alternate of all 13 families
  compass  the 8 directions k * 45 deg for the same candidates
  plan     (A8 and F0 only) the pushes the planners actually chose: the oracle scan planner, the 4B and 0.8B modular
           baselines (§15-§17, greedy), and §12's numeric angles (thinking and direct answer)

Subcommands (run from force-physics-research):
  jobs      results/1207/bullet/jobs_<arm>.jsonl
  analyze   results/1207/bullet/RESULTS_BULLET.md + CSVs (needs out_<arm>.jsonl from bullet_push.py)
"""
import argparse, collections, csv, json, math, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_angle import mcnemar  # noqa: E402
from detect_plan import load_scene, plan  # noqa: E402
from make_fp_handoff import ang_diff, straight_push  # noqa: E402

STEP = 0.05
NSTEP = int(round(360 / STEP))
MARGIN = 3.0
TOLS = (20, 30, 45)
ARMS = {"A8": dict(speed=8.0, friction=None), "F0": dict(speed=8.0, friction=0.0),
        "A4": dict(speed=4.0, friction=None), "A12": dict(speed=12.0, friction=None)}
CELLS = (("blocked", "alternate"), ("blocked", "primary"), ("factual", "primary"), ("factual", "alternate"))
MAX_S, AFTER_S = 6.0, 1.0
ROOT = Path(".")


def manifest(a_pkg):
    return {(v["base_id"], v["variant"]): v for v in json.loads((a_pkg / "data/manifest_blender.json").read_text())["variants"]}


def scene(a_pkg, man, b, v):
    orc = json.loads((a_pkg / man[(b, v)]["oracle_json"]).read_text())
    goal = float(next(csv.DictReader(open(a_pkg / man[(b, v)]["input_csv"])))["target_indirect_force_angle"])
    return orc, goal


def geo(orc, role, ang, obstacles=True):
    return straight_push(orc["objects"], orc["obstacles"] if obstacles else [], role, ang)


def scan_indices(orc, role):
    """0.05-deg grid indices to simulate: the disc model's target-first arc (or, if empty, the arc without obstacles),
    widened by MARGIN on both sides."""
    hit = [k for k in range(NSTEP) if geo(orc, role, k * STEP)[0] == "target"]
    if not hit:
        hit = [k for k in range(NSTEP) if geo(orc, role, k * STEP, obstacles=False)[0] == "target"]
    assert hit, role
    m = int(round(MARGIN / STEP))
    return sorted({(k + d) % NSTEP for k in hit for d in range(-m, m + 1)})


def blend(a_pkg, b, v):
    return str((ROOT / a_pkg / "data/blender" / b / f"{v}.blend").resolve())


def planner_pushes(args, man):
    """(source, base, variant, role, angle) of every planner push that DESIGN §20 re-scores."""
    out = []
    for b in sorted({b for b, _ in man}):
        for v in ("factual", "blocked", "irrelevant_blocker", "visual_change"):
            orc, goal = scene(args.a_package, man, b, v)
            role, ang, _ = plan(orc["objects"], orc["obstacles"], goal, "scan")
            out.append(("oracle_scan", b, v, role, round(ang, 2)))
    for r in csv.DictReader(open(args.plans17)):
        if r["role"]:
            out.append((f"modular_{r['model']}", r["base_id"], r["variant"], r["role"], float(r["angle"])))
    for r in csv.DictReader(open(args.angle12)):
        if r["chosen_role"] in ("primary", "alternate") and r["angle_deg"] not in ("", "None"):
            out.append((f"s12_{r['run']}", r["base_id"], r["variant"], r["chosen_role"], float(r["angle_deg"])))
    return out


def cmd_jobs(args):
    man = manifest(args.a_package)
    bases = sorted({b for b, _ in man})
    args.out.mkdir(parents=True, exist_ok=True)
    plans = planner_pushes(args, man)
    for arm, cfg in ARMS.items():
        jobs, seen = [], set()

        def add(kind, b, v, role, ang, src=""):
            jid = f"{arm}|{kind}|{src}|{b}|{v}|{role}|{ang:.2f}"
            if jid in seen:
                return
            seen.add(jid)
            jobs.append(dict(job_id=jid, arm=arm, kind=kind, source=src, base_id=b, variant=v, role=role,
                             angle_deg=round(ang % 360, 2), blend=blend(args.a_package, b, v), speed=cfg["speed"],
                             friction=cfg["friction"], max_s=MAX_S, after_s=AFTER_S))
        for b in bases:
            for v, role in CELLS:
                orc, _ = scene(args.a_package, man, b, v)
                for k in scan_indices(orc, role):
                    add("scan", b, v, role, k * STEP)
                for j in range(8):
                    add("compass", b, v, role, j * 45.0)
        if arm in ("A8", "F0"):
            for src, b, v, role, ang in plans:
                add("plan", b, v, role, ang, src)
        p = args.out / f"jobs_{arm}.jsonl"
        p.write_text("".join(json.dumps(j) + "\n" for j in jobs))
        c = collections.Counter(j["kind"] for j in jobs)
        print(f"{p}: {len(jobs)} jobs ({dict(c)})")
    print(f"planner pushes: {dict(collections.Counter(s for s, *_ in plans))}")


# ---------------------------------------------------------------- analysis

def ok_bullet(r, goal, T, key="dir_020"):
    return r["first"] == "target" and r[key] is not None and ang_diff(r[key], goal) <= T


def largest_run(angles, mask):
    """angles: grid angles of one contiguous scanned arc in arc order; returns (width deg, lo, hi) of the largest
    contiguous True run (lo/hi = the first/last True angle) or (0, None, None)."""
    best, cur, start = (0, None, None), 0, None
    for a, m in zip(angles, mask):
        if m:
            cur, start = cur + 1, start if cur else a
            if cur > best[0]:
                best = (cur, start, a)
        else:
            cur = 0
    return round(best[0] * STEP, 2), best[1], best[2]


def arc_order(idx):
    """Sort grid indices along the arc (handles the wrap at 0 deg)."""
    s = sorted(idx)
    gaps = [(s[(i + 1) % len(s)] - s[i]) % NSTEP for i in range(len(s))]
    cut = max(range(len(s)), key=lambda i: gaps[i])
    return s[cut + 1:] + s[:cut + 1]


def iou(a, b):
    """IoU of two arcs given as (lo, hi) grid angles (same arc, no wrap inside the scanned range assumed per pair)."""
    if a[0] is None or b[0] is None:
        return 0.0
    def off(x, ref):
        return (x - ref + 180) % 360 - 180
    ref = a[0]
    a0, a1, b0, b1 = 0.0, off(a[1], ref), off(b[0], ref), off(b[1], ref)
    inter = max(0.0, min(a1, b1) - max(a0, b0) + STEP)
    union = (a1 - a0 + STEP) + (b1 - b0 + STEP) - inter
    return inter / union


def mid(lo, hi):
    return (lo + ((hi - lo) % 360) / 2) % 360


def verdict_A(med):
    if med <= 8.0:
        return "holds: rigid-body physics still needs aiming precision of a few degrees"
    if med > 12.0:
        return "does not hold: under rigid-body physics the windows are clearly wider"
    return "partial: the windows widen but stay around ten degrees"


def verdict_B(k):
    return "holds" if k >= 11 else ("does not hold" if k <= 7 else "partial")


def verdict_C(k):
    return "holds" if k == 0 else ("does not hold" if k >= 3 else "partial")


def cmd_analyze(args):
    man = manifest(args.a_package)
    bases = sorted({b for b, _ in man})
    res = {}
    for arm in ARMS:
        p = args.out / f"out_{arm}.jsonl"
        if p.exists():
            res[arm] = {r["job_id"]: r for r in map(json.loads, open(p))}
    jobs = {arm: [json.loads(l) for l in open(args.out / f"jobs_{arm}.jsonl")] for arm in res}
    rows, compass_rows, plan_rows, throw = [], [], [], collections.defaultdict(list)
    for arm in res:
        J = collections.defaultdict(list)
        for j in jobs[arm]:
            J[(j["kind"], j["base_id"], j["variant"], j["role"])].append(j)
        for b in bases:
            for v, role in CELLS:
                orc, goal = scene(args.a_package, man, b, v)
                S = J[("scan", b, v, role)]
                idx = arc_order([int(round(j["angle_deg"] / STEP)) % NSTEP for j in S])
                byk = {int(round(j["angle_deg"] / STEP)) % NSTEP: j for j in S}
                angles = [k * STEP for k in idx]
                R = [res[arm].get(byk[k]["job_id"]) for k in idx]
                missing = sum(r is None for r in R)
                G = [geo(orc, role, a) for a in angles]
                row = dict(arm=arm, base_id=b, variant=v, role=role, goal=goal, n_scan=len(R), missing=missing)
                if missing:
                    rows.append(row)
                    continue
                row["hitfirst_w_bullet"] = round(sum(r["first"] == "target" for r in R) * STEP, 2)
                row["hitfirst_w_geo"] = round(sum(g[0] == "target" for g in G) * STEP, 2)
                for T in TOLS:
                    mb = [ok_bullet(r, goal, T) for r in R]
                    mg = [g[0] == "target" and ang_diff(g[1], goal) <= T for g in G]
                    wb, lb, hb = largest_run(angles, mb)
                    wg, lg, hg = largest_run(angles, mg)
                    row.update({f"w_bullet_T{T}": wb, f"w_geo_T{T}": wg, f"lo_bullet_T{T}": lb, f"hi_bullet_T{T}": hb,
                                f"lo_geo_T{T}": lg, f"hi_geo_T{T}": hg, f"total_bullet_T{T}": round(sum(mb) * STEP, 2),
                                f"iou_T{T}": round(iou((lb, hb), (lg, hg)), 3)})
                    if T == 30:
                        row["edge_T30"] = bool(mb[0] or mb[-1])
                        if lg is not None:
                            c = mid(lg, hg)
                            kc = min(idx, key=lambda k: ang_diff(k * STEP, c))
                            row["geo_centre_T30"] = round(c, 2)
                            row["geo_centre_ok_bullet_T30"] = ok_bullet(res[arm][byk[kc]["job_id"]], goal, 30)
                        if lb is not None and lg is not None:
                            row["centre_shift_T30"] = round((mid(lb, hb) - mid(lg, hg) + 180) % 360 - 180, 2)
                row["w_bullet_T30_dir050"] = largest_run(angles, [ok_bullet(r, goal, 30, "dir_050") for r in R])[0]
                for r, g in zip(R, G):
                    if r["first"] == "target" and g[0] == "target" and r["dir_020"] is not None:
                        throw[arm].append(ang_diff(r["dir_020"], g[1]))
                rows.append(row)
                for j in J[("compass", b, v, role)]:
                    r = res[arm][j["job_id"]]
                    g = geo(orc, role, j["angle_deg"])
                    compass_rows.append(dict(arm=arm, base_id=b, variant=v, role=role, angle=j["angle_deg"], first=r["first"],
                                             ok_bullet_T30=ok_bullet(r, goal, 30),
                                             ok_geo_T30=g[0] == "target" and ang_diff(g[1], goal) <= 30))
        for j in jobs[arm]:
            if j["kind"] != "plan":
                continue
            r = res[arm][j["job_id"]]
            orc, goal = scene(args.a_package, man, j["base_id"], j["variant"])
            g = geo(orc, j["role"], j["angle_deg"])
            plan_rows.append(dict(arm=arm, source=j["source"], base_id=j["base_id"], variant=j["variant"], role=j["role"],
                                  angle=j["angle_deg"], first_bullet=r["first"], dir_bullet=r["dir_020"],
                                  ok_bullet_T30=ok_bullet(r, goal, 30), first_geo=g[0],
                                  ok_geo_T30=g[0] == "target" and ang_diff(g[1], goal) <= 30))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, R in (("bullet_windows.csv", rows), ("bullet_compass.csv", compass_rows), ("bullet_plans.csv", plan_rows)):
        if R:
            keys = list(dict.fromkeys(k for r in R for k in r))
            with open(args.out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(R)

    def cell(arm, v, role):
        return [r for r in rows if r["arm"] == arm and r["variant"] == v and r["role"] == role and not r["missing"]]

    def med(xs):
        return round(statistics.median(xs), 2) if xs else None

    L = ["# DESIGN §20 results: aiming windows under real rigid-body physics (checklist P1-2)", "",
         "Computed with the pre-registered metrics of `vlm_qa/DESIGN.md` §20 by `vlm_qa/code/bullet_windows.py analyze`; "
         "each push is simulated by `bullet_push.py` with Blender's Bullet engine in A's .blend files. Row-level data are in the CSV files of this folder.", "",
         "## 0. Validity", ""]
    for arm in ARMS:
        if arm not in res:
            L.append(f"- {arm}: no output.")
            continue
        miss = sum(1 for j in jobs[arm] if j["job_id"] not in res[arm])
        L.append(f"- {arm}: {len(jobs[arm])} pushes, {miss} missing; windows touching the edge of the scan range: {sum(bool(r.get('edge_T30')) for r in rows if r['arm'] == arm)}.")
    L.append("")
    L += ["## 1. Window widths per arm (T = 30°, widest contiguous interval, degrees)", "",
          "| Arm | Candidate | Geometry: median (min–max) | Bullet: median (min–max) | Median IoU | Median centre shift (°) | Aiming at the geometric window's centre succeeds under Bullet |",
          "|---|---|---|---|---|---|---|"]
    for arm in res:
        for v, role in CELLS:
            C = cell(arm, v, role)
            if not C:
                continue
            wg, wb = [r["w_geo_T30"] for r in C], [r["w_bullet_T30"] for r in C]
            sh = [r["centre_shift_T30"] for r in C if "centre_shift_T30" in r]
            okc = [r["geo_centre_ok_bullet_T30"] for r in C if "geo_centre_ok_bullet_T30" in r]
            L.append(f"| {arm} | {v} {role} | {med(wg)} ({min(wg)}–{max(wg)}) | {med(wb)} ({min(wb)}–{max(wb)}) | "
                     f"{med([r['iou_T30'] for r in C])} | {med(sh)} | {sum(okc)}/{len(okc)} |")
    L.append("")
    # ---- verdicts
    L += ["## 2. Pre-registered verdicts", ""]
    for arm in res:
        BA, FP, FA = cell(arm, "blocked", "alternate"), cell(arm, "factual", "primary"), cell(arm, "factual", "alternate")
        BP = cell(arm, "blocked", "primary")
        if len(BA) < 13 or len(FP) < 13 or len(FA) < 13:
            L.append(f"- {arm}: windows incomplete, no verdict.")
            continue
        mA = med([r["w_bullet_T30"] for r in BA])
        fp = {r["base_id"]: r["w_bullet_T30"] for r in FP}
        nB = sum(r["w_bullet_T30"] < fp[r["base_id"]] for r in FA)
        cC = len({c["base_id"] for c in compass_rows if c["arm"] == arm and c["variant"] == "blocked" and c["role"] == "alternate" and c["ok_bullet_T30"]})
        nD = sum(r["hitfirst_w_bullet"] > 0 for r in BP)
        tag = "main verdict" if arm == "A8" else ("pipeline check" if arm == "F0" else "speed sensitivity")
        L.append(f"- **{arm} ({tag})**")
        L.append(f"  - Claim A (median window of the blocked alternate ball {mA}°) → **{verdict_A(mA)}**")
        L.append(f"  - Claim B (families where the alternate's window is narrower than the original's in factual {nB}/13) → **{verdict_B(nB)}**")
        L.append(f"  - Claim C (families where the blocked alternate succeeds with one of 8 directions {cC}/13) → **{verdict_C(cC)}**")
        L.append(f"  - Claim D (families where some push of the blocked original ball hits the red ball first {nD}/13) → **{'holds' if nD == 0 else 'does not hold'}**")
        if arm == "F0":
            d = [abs(r["w_bullet_T30"] - r["w_geo_T30"]) for r in BA + FP + FA]
            okc = [r["geo_centre_ok_bullet_T30"] for r in BA + FP + FA if "geo_centre_ok_bullet_T30" in r]
            passed = statistics.median(d) <= 0.5 and sum(okc) >= 38
            L.append(f"  - Pipeline check: median |Bullet − geometry| {med(d)}°, geometric centre succeeds under Bullet {sum(okc)}/{len(okc)} → "
                     f"**{'passed' if passed else 'failed'}**")
    L.append("")
    # ---- throw
    L += ["## 3. Collision-induced throw: difference in the red ball's direction between Bullet and the geometric model for the same push (pushes that hit the red ball first in both)", "",
          "| Arm | Pushes | Median | 90th percentile | Max |", "|---|---|---|---|---|"]
    for arm in res:
        t = sorted(throw[arm])
        if t:
            L.append(f"| {arm} | {len(t)} | {med(t)}° | {t[int(0.9 * (len(t) - 1))]:.2f}° | {t[-1]:.2f}° |")
    L.append("")
    # ---- per family (A8)
    if "A8" in res:
        L += ["## 4. Blocked alternate ball, per family (A8; T = 30°)", "",
              "| Family | Goal direction | Geometric window | Bullet window | Geometric width | Bullet width | IoU | Centre shift | Geometric centre succeeds | Width with dir_050 only |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in cell("A8", "blocked", "alternate"):
            L.append(f"| {r['base_id']} | {r['goal']:.0f}° | {r['lo_geo_T30']:.2f}–{r['hi_geo_T30']:.2f}° | {r['lo_bullet_T30']:.2f}–{r['hi_bullet_T30']:.2f}° | "
                     f"{r['w_geo_T30']} | {r['w_bullet_T30']} | {r['iou_T30']} | {r.get('centre_shift_T30', '—')} | "
                     f"{'yes' if r.get('geo_centre_ok_bullet_T30') else 'no'} | {r['w_bullet_T30_dir050']} |")
        L.append("")
    # ---- planners
    if plan_rows:
        L += ["## 5. The planners' actual pushes executed under Bullet (T = 30°)", "",
              "| Arm | Source | Variant | Pushes | Geometry succeeds | Bullet succeeds | Geometry succeeds, Bullet fails | Reverse | McNemar p |",
              "|---|---|---|---|---|---|---|---|---|"]
        for arm in ("A8", "F0"):
            for src in sorted({p["source"] for p in plan_rows}):
                for v in ("blocked", "factual", "irrelevant_blocker", "visual_change"):
                    P = [p for p in plan_rows if p["arm"] == arm and p["source"] == src and p["variant"] == v]
                    if not P:
                        continue
                    b10 = sum(p["ok_geo_T30"] and not p["ok_bullet_T30"] for p in P)
                    b01 = sum(p["ok_bullet_T30"] and not p["ok_geo_T30"] for p in P)
                    L.append(f"| {arm} | {src} | {v} | {len(P)} | {sum(p['ok_geo_T30'] for p in P)} | {sum(p['ok_bullet_T30'] for p in P)} | "
                             f"{b10} | {b01} | {mcnemar(b10, b01):.3g} |")
        L.append("")
    L += ["## 6. Files", "", "- `bullet_windows.csv`: windows per arm × family × candidate (T = 20°, 30°, 45°).",
          "- `bullet_compass.csv`: the 8 directions.", "- `bullet_plans.csv`: the planners' pushes."]
    (args.out / "RESULTS_BULLET.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["jobs", "analyze"])
    ap.add_argument("--a-package", type=Path, default=Path("A_scene_handoff_named"))
    ap.add_argument("--plans17", type=Path, default=Path("vlm_qa/results/1205/detect_rel/detect_rel_plans.csv"))
    ap.add_argument("--angle12", type=Path, default=Path("vlm_qa/results/1204/angle/angle_rows.csv"))
    ap.add_argument("--out", type=Path, default=Path("vlm_qa/results/1207/bullet"))
    args = ap.parse_args()
    {"jobs": cmd_jobs, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
