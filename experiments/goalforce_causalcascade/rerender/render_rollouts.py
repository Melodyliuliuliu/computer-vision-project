"""
Ground-truth rollouts of the rebuilt domino scenes, in Goal Force's format:
81 frames, 15 fps, 832x480, starting from the exact first frame Goal Force was given.

For every blend/<tag>.blend (see save_scenes.py):
  1. Push the starter exactly as rebuild_scenes.simulate() does for stability.json
     (tipped 7 deg about its leading bottom edge over 2 frames, then released).
  2. Step Bullet at the scene's own rate (24 fps, 20 substeps; changing the fps would
     change the physics) and record every dynamic object's pose at every sim frame.
  3. Pick the sim frames closest to t = k/15 s, k = 0..80 (|error| <= 0.3 sim frame).
  4. Turn the physics off, add the render-only bevels (rebuild_scenes.add_bevels()), and
     place every object at its recorded pose. Bevels must come after the simulation:
     they bake object scale into the mesh, which changes Bullet's result (save_scenes.py).
  5. Render each picked frame with Cycles and encode video.mp4 at 15 fps.

Outputs, per tag, in rollouts/<tag>/:
  video.mp4          81 frames, 15 fps
  trajectory.json    per output frame: time, sim frame, and per dynamic object its 3D
                     location, rotation (quaternion wxyz) and 2D centre / box in Goal Force
                     CSV coordinates (x right, y from the BOTTOM, 832x480). Also a per-object
                     summary from the full 24 fps trajectory: moved, onset_s, max_disp_m,
                     final_rot_deg, using stability.json's rule (> 5 cm or > 5 deg).
  frames/000.png..   rendered frames (gitignored; reused by --resume)

    python render_rollouts.py --no-render                 # physics + trajectory only (seconds)
    python render_rollouts.py --samples 64                # all 8, CPU
    python render_rollouts.py --device OPTIX --samples 128   # NVIDIA GPU (or CUDA)
    python render_rollouts.py --only straight --frames 0,40,80 --samples 16   # quick look

Needs Blender 5.x as a Python module (pip install bpy==5.0.1, Python 3.11) and
imageio-ffmpeg (or ffmpeg on PATH). Does not need CausalCascade/.
"""
import argparse, json, math, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rebuild_scenes as rb  # noqa: E402

FPS_OUT = 15
N_OUT = 81
PUSH_DEG, PUSH_FRAMES = 7.0, 2          # same as rebuild_scenes.simulate() / stability.json
MOVE_DISP_M, MOVE_TILT_DEG = 0.05, 5.0  # same "moved" rule as stability.json


def scene_id(tag):
    return "Domino_Series/" + tag.split("__")[0]


def dynamic_objects(sc):
    return [o for o in sc.objects if o.rigid_body and o.rigid_body.type == "ACTIVE" and o.rigid_body.enabled]


def apply_push(o, dirxy, deg=PUSH_DEG, n=PUSH_FRAMES, f0=1):
    """Kinematic tip of the starter, copied from rebuild_scenes.simulate() so the push is
    identical to the one stability.json was computed with."""
    import bpy, mathutils
    dx, dy = dirxy
    yaw = math.atan2(dy, dx)
    axis = mathutils.Vector((-math.sin(yaw), math.cos(yaw), 0.0))
    half_t = o.dimensions.x / 2 if abs(dx) >= abs(dy) else o.dimensions.y / 2
    loc0 = o.location.copy()
    pivot = loc0 + mathutils.Vector((dx, dy, 0)).normalized() * half_t
    pivot.z = rb.world_verts_min_z(o)
    rot0 = o.rotation_euler.to_matrix()
    o.rigid_body.kinematic = True
    for k in range(n + 1):
        R = mathutils.Matrix.Rotation(math.radians(deg) * k / n, 3, axis)
        o.location = pivot + R @ (loc0 - pivot)
        o.rotation_euler = (R @ rot0).to_euler()
        o.keyframe_insert("location", frame=f0 + k)
        o.keyframe_insert("rotation_euler", frame=f0 + k)
        o.rigid_body.keyframe_insert("kinematic", frame=f0 + k)
    o.rigid_body.kinematic = False
    o.rigid_body.keyframe_insert("kinematic", frame=f0 + n + 1)
    bpy.context.scene.frame_set(f0)


def project(sc, o):
    """2D centre and box of one object at its current pose (Goal Force CSV convention)."""
    import mathutils
    from bpy_extras.object_utils import world_to_camera_view
    M = o.matrix_world
    ctr = sum((M @ mathutils.Vector(v) for v in o.bound_box), mathutils.Vector()) / 8
    p = world_to_camera_view(sc, sc.camera, ctr)
    pts = [world_to_camera_view(sc, sc.camera, M @ v.co) for v in o.data.vertices]
    xs, ys = [q.x * rb.W for q in pts], [q.y * rb.H for q in pts]
    return [round(p.x * rb.W, 2), round(p.y * rb.H, 2)], \
        [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)]


def simulate_and_record(sc, push, push_deg):
    """Push, step the rigid-body world frame by frame, return per-sim-frame poses + the
    output-frame schedule."""
    fps = sc.render.fps / sc.render.fps_base
    f0 = sc.frame_start
    sim_of = [f0 + round(k * fps / FPS_OUT) for k in range(N_OUT)]
    f_end = sim_of[-1]
    rbw = sc.rigidbody_world
    rbw.point_cache.frame_start, rbw.point_cache.frame_end = f0, f_end + 1
    dyn = dynamic_objects(sc)
    apply_push(sc.objects[push["object"]], push["dir"], deg=push_deg, f0=f0)

    poses = {o.name: {} for o in dyn}            # name -> sim frame -> (loc, quat)
    boxes = {o.name: {} for o in dyn}            # name -> sim frame -> (center, bbox), output frames only
    want = set(sim_of)
    for f in range(f0, f_end + 1):               # sequential stepping, like simulate()
        sc.frame_set(f)
        for o in dyn:
            M = o.matrix_world
            poses[o.name][f] = (M.translation.copy(), M.to_quaternion())
            if f in want:
                boxes[o.name][f] = project(sc, o)
    sched = [{"frame": k, "time_s": round(k / FPS_OUT, 4), "sim_frame": s,
              "sim_time_s": round((s - f0) / fps, 4)} for k, s in enumerate(sim_of)]
    return dyn, poses, boxes, sched, fps, f0


def summarize(poses, fps, f0):
    out = {}
    for name, seq in poses.items():
        frames = sorted(seq)
        p0, q0 = seq[frames[0]]
        disp = [(seq[f][0] - p0).length for f in frames]
        tilt = [math.degrees(q0.rotation_difference(seq[f][1]).angle) for f in frames]
        hit = [f for f, d, t in zip(frames, disp, tilt) if d > MOVE_DISP_M or t > MOVE_TILT_DEG]
        out[name] = {"moved": bool(hit),
                     "onset_s": round((hit[0] - f0) / fps, 4) if hit else None,
                     "max_disp_m": round(max(disp), 4), "final_rot_deg": round(tilt[-1], 2)}
    return out


def freeze_physics(sc):
    """Physics off, animation off: from here on, objects stay where we put them."""
    sc.rigidbody_world.enabled = False
    for o in sc.objects:
        if o.animation_data:
            o.animation_data_clear()


def pose_objects(dyn, poses, sim_frame):
    import mathutils
    for o in dyn:
        loc, quat = poses[o.name][sim_frame]
        scale = o.matrix_world.to_scale()        # 1 for boxes whose scale add_bevels() baked
        o.matrix_world = mathutils.Matrix.LocRotScale(loc, quat, scale)


def setup_device(device):
    import bpy
    sc = bpy.context.scene
    if device == "CPU":
        sc.cycles.device = "CPU"
        return "CPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = device
    prefs.get_devices()
    gpus = [d for d in prefs.devices if d.type == device]
    if not gpus:
        raise SystemExit(f"no {device} device found; try --device CUDA, OPTIX or CPU")
    for d in prefs.devices:
        d.use = d.type == device
    sc.cycles.device = "GPU"
    return f"{device}: " + ", ".join(d.name for d in gpus)


def encode(frames_dir, mp4):
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
    if exe is None:
        print("  no ffmpeg (pip install imageio-ffmpeg): frames kept, video skipped")
        return False
    subprocess.run([exe, "-y", "-loglevel", "error", "-framerate", str(FPS_OUT),
                    "-i", str(frames_dir / "%03d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "16", "-r", str(FPS_OUT), str(mp4)], check=True)
    return True


def check_vs_stability(tag, summary):
    p = HERE / "stability.json"
    if not p.exists() or tag not in json.loads(p.read_text()):
        return None
    ref = json.loads(p.read_text())[tag]["rebuilt_pushed"]
    got = sorted(n for n, v in summary.items() if v["moved"])
    exp = sorted(n for n, v in ref.items() if v["moved"])
    return {"match": got == exp, "moved": got, "expected": exp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="substring filter on tag")
    ap.add_argument("--blend-dir", default=str(HERE / "blend"))
    ap.add_argument("--out", default=str(HERE / "rollouts"))
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--device", default="CPU", choices=["CPU", "CUDA", "OPTIX", "HIP", "METAL"])
    ap.add_argument("--push-deg", type=float, default=PUSH_DEG)
    ap.add_argument("--no-render", action="store_true", help="trajectory.json only")
    ap.add_argument("--frames", default=None, help="render only these output frames, e.g. 0,40,80")
    ap.add_argument("--no-resume", action="store_true", help="re-render frames that already exist")
    a = ap.parse_args()
    import bpy

    blends = sorted(p for p in Path(a.blend_dir).glob("*.blend") if a.only in p.stem)
    if not blends:
        raise SystemExit(f"no .blend matching '{a.only}' in {a.blend_dir}")
    only_frames = sorted({int(x) for x in a.frames.split(",")}) if a.frames else None
    checks = {}
    for path in blends:
        tag, t0 = path.stem, time.time()
        bpy.ops.wm.open_mainfile(filepath=str(path.resolve()), load_ui=False, use_scripts=False)
        sc = bpy.context.scene
        push = rb.SCENE_FIXES[scene_id(tag)]["push"]
        dyn, poses, boxes, sched, fps, f0 = simulate_and_record(sc, push, a.push_deg)
        summary = summarize(poses, fps, f0)
        chk = check_vs_stability(tag, summary) if a.push_deg == PUSH_DEG else None
        checks[tag] = chk

        out = Path(a.out) / tag
        out.mkdir(parents=True, exist_ok=True)
        traj = {
            "tag": tag, "scene_id": scene_id(tag), "source_blend": f"blend/{path.name}",
            "fps": FPS_OUT, "n_frames": N_OUT, "width": rb.W, "height": rb.H,
            "coords_2d": "x right, y from BOTTOM (Goal Force CSV convention)",
            "sim": {"fps": fps, "substeps_per_frame": sc.rigidbody_world.substeps_per_frame,
                    "solver_iterations": sc.rigidbody_world.solver_iterations,
                    "first_sim_frame": f0, "note": "output frame k = sim frame closest to k/15 s"},
            "push": {"object": push["object"], "dir_xy": list(push["dir"]), "tilt_deg": a.push_deg,
                     "over_sim_frames": PUSH_FRAMES, "starts_at_s": 0.0},
            "check_vs_stability_json": chk,
            "summary": summary,
            "frames": [{**s, "objects": {
                n: {"location": [round(v, 5) for v in poses[n][s["sim_frame"]][0]],
                    "quaternion_wxyz": [round(v, 6) for v in poses[n][s["sim_frame"]][1]],
                    "center_xy": boxes[n][s["sim_frame"]][0],
                    "bbox_xyxy": boxes[n][s["sim_frame"]][1]} for n in poses}} for s in sched],
        }
        (out / "trajectory.json").write_text(json.dumps(traj, indent=1))
        moved = [n for n, v in summary.items() if v["moved"]]
        print(f"{tag}: {len(moved)}/{len(summary)} objects move"
              + ("" if chk is None else f", stability.json {'OK' if chk['match'] else 'MISMATCH ' + str(chk)}"))
        if a.no_render:
            continue

        freeze_physics(sc)
        if sc.get("gt_bevels_pending", False):
            rb.add_bevels()
        sc.cycles.samples = a.samples
        dev = setup_device(a.device)
        fdir = out / "frames"
        fdir.mkdir(exist_ok=True)
        todo = only_frames if only_frames is not None else range(N_OUT)
        for k in todo:
            png = fdir / f"{k:03d}.png"
            if png.exists() and not a.no_resume:
                continue
            pose_objects(dyn, poses, sched[k]["sim_frame"])
            bpy.context.view_layer.update()
            rb.render(png)
        if only_frames is None and all((fdir / f"{k:03d}.png").exists() for k in range(N_OUT)):
            encode(fdir, out / "video.mp4")
        print(f"  rendered on {dev}, {time.time() - t0:.0f}s")

    bad = [t for t, c in checks.items() if c is not None and not c["match"]]
    if bad:
        print("WARNING: moved objects differ from stability.json for", bad)


if __name__ == "__main__":
    main()
