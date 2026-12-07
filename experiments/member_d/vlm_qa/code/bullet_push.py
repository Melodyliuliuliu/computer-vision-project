"""DESIGN §20 (D_DELIVERY_PLAN.md P1-2): one straight push per job in A's own .blend scenes, simulated by Blender's
rigid-body engine (Bullet) with A's physics settings. Runs inside the bpy environment (cwm_d/.venv_bpy).

Per job: open the .blend (embedded-script auto-run disabled), keep A's Bullet step (24 fps x 10 substeps = 1/240 s)
but read the state at every step (fps 240, 1 substep), lower the dynamic objects onto the tabletop (A's builder leaves
them 3 px above it; only z changes), give the pushed object a straight push at `angle_deg` (0 = right, 90 = up, the
disc model's convention; Blender +y = image up) and `speed` (Blender units per second; 1 unit = 100 px): it is moved
as an animated (kinematic) body for PUSH_FRAMES steps at that velocity, then released, and Bullet keeps the velocity.

Recorded per job (one JSON line):
  first        the first object the pushed one touches: an object counts as touched at the first step where its
               horizontal centre distance to the pushed object is <= the sum of the radii + CONTACT_TOL, or (dynamic
               objects) it has moved more than MOVE_TOL horizontally; obstacles are passive, so only the distance test
               applies to them. "none" if nothing is touched within max_s. Ties in one step are all listed.
  dir_020      direction (0 = right, 90 = up) of the target's horizontal displacement when it first reaches 0.20 units
               (20 px) from its start; dir_050 the same at 0.50 units; None if not reached
  push_dev_deg direction of the pushed object's displacement just before its first contact, minus angle_deg
  speed_at_contact  the pushed object's horizontal speed (units/s) over the last step before the contact

Usage (from force-physics-research):
  cwm_d/.venv_bpy/bin/python -I vlm_qa/code/bullet_push.py --jobs JOBS.jsonl --out OUT.jsonl
Resumable: jobs whose job_id is already in OUT are skipped.
"""
import argparse, json, math, sys, time
from pathlib import Path

import bpy

PUSH_FRAMES = 2            # steps of animated (kinematic) motion before release
CONTACT_TOL = 0.01         # units (1 px)
MOVE_TOL = 0.005           # units (0.5 px)
STEP_HZ = 240              # A's Bullet step: 24 fps x 10 substeps


def load(blend):
    bpy.context.preferences.filepaths.use_scripts_auto_execute = False
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False, use_scripts=False)
    return bpy.context.scene


def xy(o):
    t = o.matrix_world.translation
    return (t.x, t.y)


def heading(d):
    return math.degrees(math.atan2(d[1], d[0])) % 360


def ang_diff(a, b):
    return abs((a - b + 180) % 360 - 180)


def run_job(job):
    sc = load(job["blend"])
    rbw = sc.rigidbody_world
    assert (sc.render.fps, sc.render.fps_base, rbw.substeps_per_frame) == (24, 1.0, 10), "not A's settings"
    sc.render.fps, rbw.substeps_per_frame = STEP_HZ, 1          # same 1/240 s Bullet step, state read at every step
    n = int(round(job["max_s"] * STEP_HZ))
    sc.frame_start, sc.frame_end = 1, n + 1
    rbw.point_cache.frame_start, rbw.point_cache.frame_end = 1, n + 1
    table = sc.objects["tabletop"]
    top = table.location.z + table.dimensions.z / 2
    dyn = [o for o in sc.objects if o.rigid_body and o.rigid_body.type == "ACTIVE"]
    obst = [o for o in sc.objects if o.rigid_body and o.rigid_body.type == "PASSIVE" and o.name != "tabletop"]
    for o in dyn:
        o.location.z = top + o.dimensions.z / 2
    if job.get("friction") is not None:          # arm F0: every rigid body (so every contact) gets this friction
        for o in dyn + obst + [table]:
            o.rigid_body.friction = job["friction"]
    rad = {o.name: o.dimensions.x / 2 for o in dyn + obst}
    P = sc.objects[job["role"]]
    th = math.radians(job["angle_deg"])
    u = (math.cos(th), math.sin(th))
    step = job["speed"] / STEP_HZ
    x0, y0, z0 = P.location
    P.rigid_body.kinematic = True
    for k in range(PUSH_FRAMES + 1):
        P.location = (x0 + u[0] * step * k, y0 + u[1] * step * k, z0)
        P.keyframe_insert("location", frame=1 + k)
        P.rigid_body.keyframe_insert("kinematic", frame=1 + k)
    P.rigid_body.kinematic = False
    P.rigid_body.keyframe_insert("kinematic", frame=PUSH_FRAMES + 2)
    sc.frame_set(1)
    start = {o.name: xy(o) for o in dyn}
    others = [o for o in dyn + obst if o.name != P.name]
    T = sc.objects["target"]
    rec = dict(job_id=job["job_id"], first=None, t_first_s=None, dir_020=None, dir_050=None, push_dev_deg=None,
               speed_at_contact=None, n_steps=0)
    prev = xy(P)
    for f in range(2, n + 2):
        sc.frame_set(f)
        rec["n_steps"] = f - 1
        p = xy(P)
        if rec["first"] is None:
            hit = []
            for o in others:
                q = xy(o)
                if math.dist(p, q) <= rad[P.name] + rad[o.name] + CONTACT_TOL:
                    hit.append(o.name)
                elif o.name in start and math.dist(q, start[o.name]) > MOVE_TOL:
                    hit.append(o.name)
            if hit:
                rec["first"] = ";".join(sorted(hit))
                rec["t_first_s"] = round((f - 1) / STEP_HZ, 4)
                d = (prev[0] - x0, prev[1] - y0)
                rec["push_dev_deg"] = None if math.hypot(*d) < 1e-6 else round((heading(d) - job["angle_deg"] + 180) % 360 - 180, 3)
                rec["speed_at_contact"] = round(math.dist(p, prev) * STEP_HZ, 3)
                if rec["first"] != "target":
                    break
        dt = math.dist(xy(T), start["target"])
        if rec["dir_020"] is None and dt >= 0.20:
            rec["dir_020"] = round(heading((xy(T)[0] - start["target"][0], xy(T)[1] - start["target"][1])), 3)
        if rec["dir_050"] is None and dt >= 0.50:
            rec["dir_050"] = round(heading((xy(T)[0] - start["target"][0], xy(T)[1] - start["target"][1])), 3)
            break
        if rec["first"] == "target" and (f - 1) / STEP_HZ - rec["t_first_s"] > job.get("after_s", 1.0):
            break
        prev = p
    if rec["first"] is None:
        rec["first"] = "none"
    return rec


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    jobs = [json.loads(l) for l in open(args.jobs)]
    done = set()
    if args.out.exists():
        done = {json.loads(l)["job_id"] for l in open(args.out)}
    todo = [j for j in jobs if j["job_id"] not in done][: args.limit]
    t0 = time.time()
    with open(args.out, "a") as f:
        for i, job in enumerate(todo, 1):
            ts = time.time()
            rec = run_job(job)
            rec["sec"] = round(time.time() - ts, 3)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 100 == 0:
                print(f"{i}/{len(todo)} jobs, {(time.time() - t0) / i:.2f} s/job", flush=True)
    print(f"done: {len(todo)} new jobs in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
