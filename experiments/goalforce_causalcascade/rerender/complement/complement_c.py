"""
Complement to the straight_domino_line counterfactuals: action counterfactuals (group C).

CausalCascade's edits (delete / move / scale / mass) change the scene and keep the push.
These variants keep the scene and change only the push: same first frame as the factual
scene (copied, not re-rendered), so the force input is the only difference in Goal Force's
input.

    C1_push_middle          push Wood2 forward: only Wood2 and the two purple dominoes fall
    C2_push_first_backward  push Teal away from the line: only Teal falls
    C3_push_first_sideways  push Teal toward the camera: only Teal falls
    C4_push_last_backward   push the last purple domino back along the line: reverse chain

Every variant starts from ../blend/straight_domino_line__factual.blend (the rebuilt scene at
rest). Physics follows render_rollouts.py: kinematic tip of the pushed domino about its
leading bottom edge, Bullet at the scene's 24 fps / 20 substeps, "moved" = more than 5 cm or 5 deg.

Commands (Blender 5 as a Python module, Python 3.11; see ../README.md):
    python complement_c.py simulate             # physics checks -> stability.json
    python complement_c.py frames               # first frames (= factual) + objects_2d.json
    python complement_c.py inputs               # Goal Force CSVs -> inputs_P1/, inputs_P2/
    python complement_c.py rollout --no-render  # ground-truth trajectories only (seconds)
    python complement_c.py rollout --device OPTIX --samples 128   # 81-frame GT videos
    (every command takes --only <substring>)
"""
import argparse, json, math, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # rerender/complement
RR_DIR = HERE.parent                            # rerender
sys.path.insert(0, str(RR_DIR))
import rebuild_scenes as rb      # noqa: E402
import render_rollouts as rr     # noqa: E402

OUT = HERE
SCENE = "Domino_Series/straight_domino_line"
BASE_TAG = "straight_domino_line__factual"
BASE_BLEND = RR_DIR / "blend" / f"{BASE_TAG}.blend"
BASE_FRAME = RR_DIR / "frames" / f"{BASE_TAG}.png"
BASE_CSV = RR_DIR / "inputs_P1" / f"{BASE_TAG}__rr.csv"
FORCE = 30.0                     # same as ../inputs_P1 (Goal Force's minimum, 30..400)

T, W1, W2, P, P1 = "Domino_Teal", "Domino_Wood1", "Domino_Wood2", "Domino_Purple", "Domino_Purple.001"
LINE = [T, W1, W2, P, P1]
FWD = {"object": T, "dir": [1.0, 0.0], "deg": 7.0, "frames": 2}     # factual push (= ../stability.json)

# expect: dominoes that must move (the vases must stay still in every variant)
VARIANTS = {
    "C1_push_middle": {
        "push": {"object": W2, "dir": [1.0, 0.0], "deg": 7.0, "frames": 2},
        "expect": [W2, P, P1], "in_training_dist": True,
        "what": "Push Wood2 (middle) forward. Only Wood2 and the two purple dominoes fall; Teal "
                "and Wood1 stay up."},
    "C2_push_first_backward": {
        "push": {"object": T, "dir": [-1.0, 0.0], "deg": 7.0, "frames": 2},
        "expect": [T], "in_training_dist": False,
        "what": "Push Teal away from the line. Teal falls backward; nothing else moves."},
    "C3_push_first_sideways": {
        "push": {"object": T, "dir": [0.0, -1.0], "deg": 26.0, "frames": 4},
        "expect": [T], "in_training_dist": False,
        "what": "Push Teal sideways, toward the camera. Tipping over its 0.8 m wide side needs "
                "about 24 deg, so the push is a 26 deg tip over 4 frames. Teal falls toward the "
                "camera; nothing else moves."},
    "C4_push_last_backward": {
        "push": {"object": P1, "dir": [-1.0, 0.0], "deg": 7.0, "frames": 2},
        "expect": LINE, "in_training_dist": True,
        "what": "Push the last purple domino back along the line. The chain runs in reverse and "
                "all five fall, Teal last."},
}

CAPTIONS = {   # P1 = Goal Force training caption, P2 = scene description only (prompt_ablation.json)
    "P1": "A domino collides with another domino, causing a chain reaction.",
    "P2": "Teal, wooden and purple dominoes stand upright in a straight line on a tiled tabletop, "
          "with a few tall vases nearby.",
}


def tag_of(name):
    return f"straight_domino_line__{name}"


def todo(only):
    return [v for v in VARIANTS if not only or only in v]


def open_base():
    import bpy
    bpy.ops.wm.open_mainfile(filepath=str(BASE_BLEND), load_ui=False, use_scripts=False)
    sc = bpy.context.scene
    sc.frame_set(sc.frame_start)
    return sc


# --------------------------------------------------------------------------- physics
def simulate(sc, push, n_frames, record_out=False):
    """Push as specified and step Bullet. Returns (summary, poses, boxes, schedule)."""
    fps = sc.render.fps / sc.render.fps_base
    f0 = sc.frame_start
    sim_of = [f0 + round(k * fps / rr.FPS_OUT) for k in range(rr.N_OUT)]
    f_end = max(sim_of[-1], f0 + n_frames)
    rbw = sc.rigidbody_world
    rbw.point_cache.frame_start, rbw.point_cache.frame_end = f0, f_end + 1
    dyn = rr.dynamic_objects(sc)
    if push is not None:
        rr.apply_push(sc.objects[push["object"]], push["dir"], deg=push["deg"], n=push["frames"], f0=f0)
    poses = {o.name: {} for o in dyn}
    boxes = {o.name: {} for o in dyn}
    want = set(sim_of) if record_out else set()
    for f in range(f0, f_end + 1):
        sc.frame_set(f)
        for o in dyn:
            M = o.matrix_world
            poses[o.name][f] = (M.translation.copy(), M.to_quaternion())
            if f in want:
                boxes[o.name][f] = rr.project(sc, o)
    sched = [{"frame": k, "time_s": round(k / rr.FPS_OUT, 4), "sim_frame": s,
              "sim_time_s": round((s - f0) / fps, 4)} for k, s in enumerate(sim_of)]
    return rr.summarize(poses, fps, f0), poses, boxes, sched


def cmd_simulate(a):
    report, ok = {}, True
    for name in todo(a.only):
        v = VARIANTS[name]
        still, _, _, _ = simulate(open_base(), None, a.sim_frames)
        pushed, _, _, _ = simulate(open_base(), v["push"], a.sim_frames)
        moved_still = sorted(n for n, s in still.items() if s["moved"])
        moved = sorted(n for n, s in pushed.items() if s["moved"])
        last = max((s["onset_s"] for s in pushed.values() if s["moved"]), default=None)
        good = not moved_still and moved == sorted(v["expect"]) and (last or 0) < rr.N_OUT / rr.FPS_OUT
        ok &= good
        report[tag_of(name)] = {"rebuilt_no_force": still, "rebuilt_pushed": pushed,
                                "push": v["push"], "expected_moved": sorted(v["expect"]),
                                "last_onset_s": last, "check": "OK" if good else "MISMATCH"}
        print(f"{name:24s} still={moved_still} moved={moved} last_onset={last}s -> {'OK' if good else 'MISMATCH'}")
    p = OUT / "stability.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(report)
    p.write_text(json.dumps(old, indent=1))
    if not ok:
        sys.exit("some variants do not match their expected outcome")


# --------------------------------------------------------------------------- first frames
def image_angle(sc, name, d):
    """Image-space angle (deg, 0 = right, 90 = up) of a horizontal push direction d applied
    at the object's centre: projection of the centre and of centre + 0.5 m * d."""
    import mathutils
    from bpy_extras.object_utils import world_to_camera_view
    o = sc.objects[name]
    c = sum((o.matrix_world @ mathutils.Vector(b) for b in o.bound_box), mathutils.Vector()) / 8
    p0 = world_to_camera_view(sc, sc.camera, c)
    p1 = world_to_camera_view(sc, sc.camera, c + 0.5 * mathutils.Vector((d[0], d[1], 0.0)))
    return math.degrees(math.atan2((p1.y - p0.y) * rb.H, (p1.x - p0.x) * rb.W)) % 360


def cmd_frames(a):
    """The scene is the factual one, so the first frame is copied; only the push geometry
    (object centres, image-space push angle) is recorded."""
    (OUT / "frames").mkdir(exist_ok=True)
    gp = OUT / "objects_2d.json"
    geo = json.loads(gp.read_text()) if gp.exists() else {}
    for name in todo(a.only):
        push, tag = VARIANTS[name]["push"], tag_of(name)
        sc = open_base()
        geo[tag] = {"scene_id": SCENE, "image": f"{tag}.png", "width": rb.W, "height": rb.H,
                    "coords": "x right, y from BOTTOM (Goal Force CSV convention)",
                    "first_frame": f"copy of ../frames/{BASE_TAG}.png",
                    "push": {**push, "image_angle_deg": round(image_angle(sc, push["object"], push["dir"]), 1)},
                    "objects": rb.project_all()}
        shutil.copyfile(BASE_FRAME, OUT / "frames" / f"{tag}.png")
        print(f"{name}: factual frame copied, push angle {geo[tag]['push']['image_angle_deg']} deg")
    gp.write_text(json.dumps(geo, indent=1))


# --------------------------------------------------------------------------- Goal Force CSVs
def cmd_inputs(a):
    import pandas as pd
    geo = json.loads((OUT / "objects_2d.json").read_text())
    base = pd.read_csv(BASE_CSV).iloc[0].to_dict()
    for setting in ("P1", "P2"):
        out = OUT / f"inputs_{setting}"
        shutil.rmtree(out, ignore_errors=True)
        (out / "images").mkdir(parents=True)
        rows, csvs = [], []
        # the factual reference, rewritten in this setting so every pair has both sides here
        entries = [("factual", BASE_TAG, None)] + [(n, tag_of(n), VARIANTS[n]) for n in todo(a.only)]
        for name, tag, v in entries:
            if v is None:
                pobj, angle = T, base["projectile_force_angle"]
                px, py = base["projectile_coordx"], base["projectile_coordy"]
            else:
                g = geo[tag]
                pobj, angle = v["push"]["object"], g["push"]["image_angle_deg"]
                px, py = g["objects"][pobj]["center_xy"]
            fname = f"{tag}__{setting}"
            shutil.copyfile(BASE_FRAME, out / "images" / f"{fname}.png")
            r = dict(base, image=f"{fname}.png", projectile_force_angle=round(float(angle), 1),
                     projectile_force_magnitude=FORCE, projectile_coordx=int(round(px)),
                     projectile_coordy=int(round(py)), caption=CAPTIONS[setting])
            pd.DataFrame([r]).to_csv(out / f"{fname}.csv", index=False)
            csvs.append(f"{fname}.csv")
            expect = v["expect"] if v else LINE
            rows.append({"variant": name, "csv": f"{fname}.csv", "pair_with": "" if v is None else "factual",
                         "pushed_object": pobj, "force_angle": round(float(angle), 1),
                         "force_magnitude": FORCE, "prompt_setting": setting,
                         "in_training_dist": True if v is None else v["in_training_dist"],
                         "expected_moved": ";".join(sorted(expect)),
                         "expected_still": ";".join(sorted(set(LINE) - set(expect))),
                         "what": v["what"] if v else "factual: push Teal forward, all five fall"})
        pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False)
        rel = f"../experiments/goalforce_causalcascade/rerender/complement/{out.name}"
        (out / "all_csvs.txt").write_text("".join(f"{rel}/{c}\n" for c in csvs))
        print(f"{setting}: {len(csvs)} CSVs -> {out}")


# --------------------------------------------------------------------------- ground truth
def cmd_rollout(a):
    import bpy, time
    only_frames = sorted({int(x) for x in a.frames.split(",")}) if a.frames else None
    for name in todo(a.only):
        v, tag, t0 = VARIANTS[name], tag_of(name), time.time()
        sc = open_base()
        summary, poses, boxes, sched = simulate(sc, v["push"], 0, record_out=True)
        moved = sorted(n for n, s in summary.items() if s["moved"])
        out = OUT / "rollouts" / tag
        out.mkdir(parents=True, exist_ok=True)
        traj = {
            "tag": tag, "scene_id": SCENE,
            "built_from": f"blend/{BASE_TAG}.blend + complement_c.VARIANTS['{name}']",
            "fps": rr.FPS_OUT, "n_frames": rr.N_OUT, "width": rb.W, "height": rb.H,
            "coords_2d": "x right, y from BOTTOM (Goal Force CSV convention)",
            "push": {**v["push"], "starts_at_s": 0.0},
            "expected_moved": sorted(v["expect"]), "check": "OK" if moved == sorted(v["expect"]) else "MISMATCH",
            "summary": summary,
            "frames": [{**s, "objects": {
                n: {"location": [round(x, 5) for x in poses[n][s["sim_frame"]][0]],
                    "quaternion_wxyz": [round(x, 6) for x in poses[n][s["sim_frame"]][1]],
                    "center_xy": boxes[n][s["sim_frame"]][0],
                    "bbox_xyxy": boxes[n][s["sim_frame"]][1]} for n in poses}} for s in sched]}
        (out / "trajectory.json").write_text(json.dumps(traj, indent=1))
        print(f"{name}: moved {moved} ({traj['check']})")
        if a.no_render:
            continue
        rr.freeze_physics(sc)
        rb.add_bevels()
        sc.cycles.samples = a.samples
        dev = rr.setup_device(a.device)
        dyn = [sc.objects[n] for n in poses]
        fdir = out / "frames"
        fdir.mkdir(exist_ok=True)
        for k in (only_frames if only_frames is not None else range(rr.N_OUT)):
            png = fdir / f"{k:03d}.png"
            if png.exists() and not a.no_resume:
                continue
            rr.pose_objects(dyn, poses, sched[k]["sim_frame"])
            bpy.context.view_layer.update()
            rb.render(png)
        if only_frames is None and all((fdir / f"{k:03d}.png").exists() for k in range(rr.N_OUT)):
            rr.encode(fdir, out / "video.mp4")
        print(f"  rendered on {dev}, {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["simulate", "frames", "inputs", "rollout"])
    ap.add_argument("--only", default="")
    ap.add_argument("--sim-frames", type=int, default=130)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--device", default="CPU", choices=["CPU", "CUDA", "OPTIX", "HIP", "METAL"])
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--frames", default=None, help="rollout: only these output frames, e.g. 0,40,80")
    ap.add_argument("--no-resume", action="store_true")
    a = ap.parse_args()
    {"simulate": cmd_simulate, "frames": cmd_frames, "inputs": cmd_inputs, "rollout": cmd_rollout}[a.cmd](a)


if __name__ == "__main__":
    main()
