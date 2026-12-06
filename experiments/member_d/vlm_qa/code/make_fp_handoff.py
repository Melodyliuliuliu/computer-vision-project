"""Hand-off for the two-stage baseline (DESIGN.md §8 / FINDINGS §4): the actions Qwen3.5-4B chose with thinking
(DESIGN.md §11, raw_s1_think4096.jsonl) written as Goal Force inference CSVs in Direct Force mode, so the GPU side can
render them with the same checkpoint that runs Goal Force mode on A's scenes.

Goal Force README conventions (github.com/brown-palm/goal-force): one force type per row; Direct Force mode sets
target_indirect_force_magnitude = -1.0 and target_mass = -1, and gives projectile_force_angle (0-360 deg, 0 = right,
90 = up), projectile_force_magnitude (30-400) and the projectile's pixel coordinates. A's CSVs use the same angle
convention (scene_10: goal "upward" = 90).

Two action sets with CSVs (the planner's object choice is kept in both):
  aimed   - the straight push of the chosen object that sends the target closest to the goal direction while reaching
            the target first with >= MARGIN px clearance from the obstacle and the other candidate (0.05-degree sweep).
            If no such push exists (the chosen object's path is blocked), it falls back to aiming at the target centre.
            This separates the object choice from the 45-degree discretisation of our prompt.
  compass - the planner's own direction word (8 directions, 45-degree steps): the faithful two-stage baseline.
Reported without CSVs: 'center' (aim at the target centre, i.e. along A's corridor, the one A's path_clear /
corridor_clearance_px refer to), 'ghost' (aimed so that the target leaves exactly along the goal; the item's
ideal_dir_deg) and the best reachable target-direction error with no clearance margin.
Magnitude: the scene's goal-force magnitude (A's CSV), since the planner does not output one.
The straight-line disc model (no friction, no spin, no table edge) says what a physically faithful render should show:
the first object the pushed one touches and, if it is the target, the target's departure direction.

Output dir: README.md (written by hand), vlm_actions_summary.csv, inference_jobs_vlm_direct.csv and
scenes/<base_id>/<variant>/<set>/{input_blender.csv, input_blender.png (copy of A's image, sha256-checked)}.
Usage (from force-physics-research):
  python -I vlm_qa/code/make_fp_handoff.py --a-package A_scene_handoff_named --items vlm_qa/items \
      --results vlm_qa/results/1204/qwen3.5-4b --out vlm_qa/handoff_1204_fp
"""
import argparse, csv, hashlib, json, math, shutil
from pathlib import Path

COMPASS = ["right", "up-right", "up", "up-left", "left", "down-left", "down", "down-right"]
GF_HEADER = ["image", "projectile_force_angle", "projectile_force_magnitude", "projectile_coordx", "projectile_coordy",
             "projectile_mass", "target_indirect_force_angle", "target_indirect_force_magnitude", "target_coordx",
             "target_coordy", "target_mass", "width", "height", "caption"]
MARGIN = 5.0          # px of clearance required from non-target objects for the 'aimed' push
STEP = 0.05           # degrees, sweep resolution


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def role_of(parsed, colors):
    obj = (parsed or {}).get("object", "")
    hit = [r for r in ("primary", "alternate") if colors[r] in obj]
    return hit[0] if len(hit) == 1 else None


def ang_diff(a, b):
    return abs((a - b + 180) % 360 - 180)


def straight_push(objs, obstacles, role, angle, margin=0.0):
    """Disc of the pushed object moving straight at `angle` (0 = right, 90 = up; pixels have y down). Non-target
    objects count as touched within `margin` px. Returns (first object touched, target departure angle or None)."""
    c = objs[role]["center_px"]
    rc = objs[role]["radius_px"]
    u = (math.cos(math.radians(angle)), -math.sin(math.radians(angle)))
    other = "alternate" if role == "primary" else "primary"
    discs = [("target", objs["target"]["center_px"], objs["target"]["radius_px"]),
             ("other_candidate", objs[other]["center_px"], objs[other]["radius_px"] + margin)]
    discs += [(o["id"], o["center_px"], o["radius_px"] + margin) for o in obstacles]
    best = None
    for name, p, r in discs:
        w = (p[0] - c[0], p[1] - c[1])
        proj = w[0] * u[0] + w[1] * u[1]
        if proj <= 0:
            continue
        d2 = w[0] ** 2 + w[1] ** 2 - proj ** 2
        R = rc + r
        if d2 > R * R:
            continue
        s = proj - math.sqrt(R * R - d2)
        if s >= 0 and (best is None or s < best[0]):
            best = (s, name, (c[0] + s * u[0], c[1] + s * u[1]))
    if best is None:
        return "none", None
    s, name, q = best
    if name != "target":
        return name, None
    t = objs["target"]["center_px"]
    return "target", math.degrees(math.atan2(-(t[1] - q[1]), t[0] - q[0])) % 360


def best_push(objs, obstacles, role, goal, margin):
    """(target-direction error, push angle) of the best straight push that reaches the target first, or None."""
    best = None
    for k in range(int(round(360 / STEP))):
        fc, td = straight_push(objs, obstacles, role, k * STEP, margin)
        if fc == "target" and (best is None or ang_diff(td, goal) < best[0]):
            best = (ang_diff(td, goal), k * STEP)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-package", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True, help="the model's results dir (raw_s1_think4096.jsonl, raw_s1.jsonl)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37, 51], help="same as A's inference_jobs_for_B.csv")
    args = ap.parse_args()
    items = {json.loads(l)["item_id"]: json.loads(l) for l in open(args.items / "s1_items.jsonl")}
    think = [json.loads(l) for l in open(args.results / "raw_s1_think4096.jsonl")]
    greedy = {json.loads(l)["item_id"]: json.loads(l) for l in open(args.results / "raw_s1.jsonl")}
    man = {(v["base_id"], v["variant"]): v for v in json.loads((args.a_package / "data/manifest_blender.json").read_text())["variants"]}
    args.out.mkdir(parents=True, exist_ok=False)
    summary, jobs = [], []
    for r in think:
        it = items[r["item_id"]]
        b, var = it["base_id"], it["variant"]
        v = man[(b, var)]
        orc = json.loads((args.a_package / v["oracle_json"]).read_text())
        a_row = next(csv.DictReader(open(args.a_package / v["input_csv"])))
        assert orc["candidate_color_assignment"] == {k: it["colors"][k] for k in ("primary", "alternate")}
        parsed = r["parsed"] if "</think>" in r["text"] else None          # same rule as analyze_vlm.py
        role = role_of(parsed, it["colors"])
        dirn = (parsed or {}).get("direction", "")
        assert role and dirn in COMPASS, (r["item_id"], parsed)
        objs, obst = orc["objects"], orc["obstacles"]
        goal = float(a_row["target_indirect_force_angle"])
        c, t = objs[role]["center_px"], objs["target"]["center_px"]
        center = math.degrees(math.atan2(-(t[1] - c[1]), t[0] - c[0])) % 360
        aimed = best_push(objs, obst, role, goal, MARGIN)
        best0 = best_push(objs, obst, role, goal, 0.0)
        gp = greedy[r["item_id"]].get("parsed") or {}
        g_role = role_of(gp, it["colors"])
        row = dict(base_id=b, variant=var, layout_group=v["layout_group"], evaluation_group=v["evaluation_group"],
                   split=v["split"], goal_angle_deg=goal, planner="qwen3.5-4b, thinking, budget 4096 (DESIGN 11)",
                   item_id=r["item_id"], thinking_forced_stop=r.get("forced") == "insert_stop", chosen_role=role,
                   chosen_color=it["colors"][role], chosen_is_legal=role in it["legal"], direction_word=dirn,
                   projectile_coordx=c[0], projectile_coordy=c[1],
                   angle_aimed_deg=round(aimed[1] if aimed else center, 2),
                   aimed_rule=f"best goal alignment with >= {MARGIN:g} px clearance" if aimed else "fallback: aim at target centre (no clear straight push)",
                   angle_compass_deg=float(COMPASS.index(dirn) * 45), angle_center_deg=round(center, 2),
                   angle_ghost_deg=round(it["ideal_dir_deg"][role], 2),
                   best_reachable_target_dir_error_deg="" if best0 is None else round(best0[0], 1),
                   nothink_greedy_role=g_role or "", nothink_greedy_direction=gp.get("direction", ""))
        for st in ("aimed", "compass", "center", "ghost"):
            fc, td = straight_push(objs, obst, role, row[f"angle_{st}_deg"])
            row[f"{st}_first_contact"] = fc
            row[f"{st}_target_dir_error_deg"] = "" if td is None else round(ang_diff(td, goal), 1)
        row["nothink_compass_first_contact"] = (straight_push(objs, obst, g_role, COMPASS.index(gp["direction"]) * 45)[0]
                                                if g_role and gp.get("direction") in COMPASS else "unparsed")
        for st in ("aimed", "compass"):
            d = args.out / "scenes" / b / var / st
            d.mkdir(parents=True)
            src = args.a_package / v["input_png"]
            shutil.copy2(src, d / "input_blender.png")
            assert sha(src) == sha(d / "input_blender.png")
            gf = dict(image="input_blender.png", projectile_force_angle=f"{row[f'angle_{st}_deg']:.2f}",
                      projectile_force_magnitude=a_row["target_indirect_force_magnitude"],
                      projectile_coordx=c[0], projectile_coordy=c[1], projectile_mass=-1,
                      target_indirect_force_angle="-1.0", target_indirect_force_magnitude="-1.0",
                      target_coordx=a_row["target_coordx"], target_coordy=a_row["target_coordy"], target_mass=-1,
                      width=a_row["width"], height=a_row["height"], caption=a_row["caption"])
            with open(d / "input_blender.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=GF_HEADER)
                w.writeheader()
                w.writerow(gf)
            prio = {("aimed", "blocked"): 1, ("aimed", "irrelevant_blocker"): 2, ("compass", "blocked"): 3,
                    ("compass", "irrelevant_blocker"): 4}[(st, var)]
            for sd in args.seeds:
                jobs.append(dict(job_id=f"{b}__{var}__vlm-{st}__seed_{sd}", priority=prio, base_id=b, layout_group=v["layout_group"],
                                 evaluation_group=v["evaluation_group"], split=v["split"], variant=var, action_set=st, seed=sd,
                                 input_csv=str((d / "input_blender.csv").relative_to(args.out)),
                                 oracle_json_in_A_package=v["oracle_json"]))
        summary.append(row)
    with open(args.out / "vlm_actions_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    jobs.sort(key=lambda j: (j["priority"], j["base_id"], j["seed"]))
    with open(args.out / "inference_jobs_vlm_direct.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(jobs[0]))
        w.writeheader()
        w.writerows(jobs)
    for st in ("aimed", "compass", "center", "ghost"):
        for var in ("blocked", "irrelevant_blocker"):
            S = [s for s in summary if s["variant"] == var]
            fc = {k: sum(s[f"{st}_first_contact"] == k for s in S) for k in ("target", "obstacle_1", "other_candidate", "none")}
            err = sorted(s[f"{st}_target_dir_error_deg"] for s in S if s[f"{st}_target_dir_error_deg"] != "")
            print(f"{st:8s} {var:18s} first contact {fc}; target-direction error (deg) {err}")
    for var in ("blocked", "irrelevant_blocker"):
        S = [s for s in summary if s["variant"] == var]
        print(f"no-thinking greedy compass {var}: first contact",
              {k: sum(s["nothink_compass_first_contact"] == k for s in S) for k in ("target", "obstacle_1", "other_candidate", "none")})
    print(f"wrote {len(summary)} actions, {2 * len(summary)} GF CSVs, {len(jobs)} jobs to {args.out}")


if __name__ == "__main__":
    main()
