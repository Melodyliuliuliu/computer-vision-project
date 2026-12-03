"""
Re-render the initial frames of the 4 CausalCascade scenes (and their RQ2 counterfactual
variants) in Goal Force's setting: a scene at rest that only moves when a force
perturbs it, rendered at Goal Force's native 832x480 with path-traced lighting.

The scene itself is taken from CausalCascade's own .blend (camera, HDRI world, lights,
materials, objects, rigid-body settings). CausalCascade/ is only read, never modified.

What changes, per scene (see SCENE_FIXES and fix_scene()):
  * Domino scenes: the starter domino, which CausalCascade places already leaning, is
    stood upright at the start of the line, on the floor, with the same spacing as the
    rest of its line. The scene is then in static equilibrium (verified by --simulate).
  * All scenes: objects resting on the floor are snapped onto it. Several CausalCascade
    objects float 2-10 cm above the floor (e.g. dominoes at z=0.95 with half-height 0.9),
    which breaks contact shadows. Objects meant to be airborne (the dropped ball) or
    resting on other objects are left alone.
  * Instability scenes keep their geometry: the ball held in the air and the overhanging
    plank are t=0 snapshots of a scene that is about to move, as decided for this project.
  * Box-shaped dynamic objects get a small render-only bevel (rounded edges catch light
    like real wood/plastic blocks). Collision shapes are unchanged.

Rendering (see setup_render()): Cycles path tracing instead of CausalCascade's EEVEE,
so the HDRI's sun and the scene lights cast physically correct, soft-edged shadows,
including contact shadows. AgX view transform, camera and HDRI kept as in the source.

Usage (needs Blender 5.x as a Python module: `pip install bpy==5.0.1`, Python 3.11):
    python rebuild_scenes.py                      # render all frames -> frames/
    python rebuild_scenes.py --samples 64 --only straight_domino_line   # quick preview
    python rebuild_scenes.py --simulate           # physics checks only -> stability.json
    python rebuild_scenes.py --save-blend         # also write the rebuilt .blend files
"""
import argparse, json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CC = REPO / "CausalCascade"

W, H = 832, 480                       # Goal Force input resolution (no stretching needed)

SCENES = [
    "Domino_Series/l_turn_domino_obstacle_course",
    "Domino_Series/straight_domino_line",
    "Instability_Series/ball_drop_stack_collapse",
    "Instability_Series/simple_platform_collapse",
]

# upright:  starter domino stood upright. x gives it the same spacing to the next domino
#           as the rest of its line (1.0 in l_turn, 1.5 in straight); z comes from snapping.
# shift:    l_turn only. In CausalCascade the falling corner domino only grazes Domino_5
#           (its own leaning start happens to hit that graze every time). Started from
#           rest and nudged, the corner reaches Domino_5 in only 5/16 push settings, so the
#           factual outcome would be a coin flip. Moving the second leg 10 cm toward the
#           corner makes it 30/32 over a push sweep, while the counterfactual edits still
#           break the chain (3, 4, 0, 0 of 32). Sweep in push_sweep_l_turn.json / README.md.
# sphere:   colliders that were convex hulls of UV spheres (a pole vertex at the bottom,
#           so the ball rolls away on its own) become true spheres.
# push:     direction the chain runs, used only by --simulate.
SCENE_FIXES = {
    "Domino_Series/l_turn_domino_obstacle_course": {
        "upright": {"Domino_1": {"x": -3.0}},
        "shift": {"objects": ["Domino_5", "Domino_6", "Domino_7", "Final_Target_Sphere"],
                  "delta": (0.0, -0.10, 0.0)},
        "sphere": ["Final_Target_Sphere"],
        "push": {"object": "Domino_1", "dir": (1.0, 0.0)},
    },
    "Domino_Series/straight_domino_line": {
        "upright": {"Domino_Teal": {"x": -3.0}},
        "push": {"object": "Domino_Teal", "dir": (1.0, 0.0)},
    },
    "Instability_Series/ball_drop_stack_collapse": {"airborne": ["Ball"]},
    "Instability_Series/simple_platform_collapse": {},
}
GROUND_NAMES = {"Floor", "Ground", "平面"}       # support surfaces (walls are never snapped)
SNAP_MAX_GAP = 0.15                               # only snap objects this close to the floor


# --------------------------------------------------------------------------- scene I/O
def load(scene_id):
    import bpy
    bpy.ops.wm.open_mainfile(filepath=str(CC / "source_scenes/blender" / f"{scene_id}.blend"),
                             load_ui=False, use_scripts=False)
    sc = bpy.context.scene
    sc.frame_set(sc.frame_start)
    return sc


def apply_edit(edit):
    """Same intervention semantics as make_goalforce_csvs.py (CausalCascade diff.json)."""
    import bpy
    if edit is None:
        return
    if isinstance(edit, list):                          # JSON-patch: delete / mass
        for op in edit:
            parts = op["path"].strip("/").split("/")
            if op["op"] == "remove" and len(parts) == 2:
                bpy.data.objects.remove(bpy.data.objects[parts[1]], do_unlink=True)
            elif op["op"] == "replace" and parts[-1] == "mass":
                bpy.data.objects[parts[1]].rigid_body.mass = float(op["value"])
    else:
        o = bpy.data.objects[edit["object_key"]]
        if "new_scale" in edit:
            o.scale = edit["new_scale"]
        if "new_location" in edit:
            o.location = edit["new_location"]
    bpy.context.view_layer.update()


def world_verts_min_z(o):
    import bpy
    deps = bpy.context.evaluated_depsgraph_get()
    me = o.evaluated_get(deps).to_mesh()
    z = min((o.matrix_world @ v.co).z for v in me.vertices)
    o.evaluated_get(deps).to_mesh_clear()
    return z


def ground_top():
    import bpy
    zs = []
    for o in bpy.context.scene.objects:
        if o.type == "MESH" and o.name in GROUND_NAMES:
            zs.append(max((o.matrix_world @ v.co).z for v in o.data.vertices))
    return max(zs)


def fix_scene(scene_id):
    """Upright starter + floor snapping. Returns a log of every change made."""
    import bpy
    cfg = SCENE_FIXES[scene_id]
    log = []
    for name, spec in cfg.get("upright", {}).items():
        o = bpy.data.objects.get(name)
        if o is None:
            continue
        before = (tuple(round(v, 4) for v in o.location), tuple(round(v, 4) for v in o.rotation_euler))
        o.rotation_euler = (0.0, 0.0, o.rotation_euler.z)
        o.location.x = spec["x"]
        bpy.context.view_layer.update()
        log.append({"object": name, "change": "stood upright", "before_loc_rot": before})
    sh = cfg.get("shift")
    for name in (sh["objects"] if sh else []):
        o = bpy.data.objects.get(name)
        if o is not None:
            o.location += __import__("mathutils").Vector(sh["delta"])
            log.append({"object": name, "change": "moved", "delta_m": list(sh["delta"])})
    for name in cfg.get("sphere", []):
        o = bpy.data.objects.get(name)
        if o is not None and o.rigid_body:
            o.rigid_body.collision_shape = "SPHERE"
            log.append({"object": name, "change": "sphere collider"})

    # Contact physics. CausalCascade's floor is a triangle-MESH collider with Bullet's
    # default 4 cm margin, which is why its objects were placed ~5 cm in the air (they
    # drop onto the margin). An object resting exactly on the visible floor would start
    # inside that margin and get kicked. Use a box collider for the floor and a 1 mm margin
    # everywhere, so "resting on the visible floor" is also resting in the simulator.
    for o in bpy.context.scene.objects:
        rb = o.rigid_body
        if rb is None:
            continue
        if o.name in GROUND_NAMES and rb.collision_shape == "MESH" and len(o.data.vertices) == 8:
            rb.collision_shape = "BOX"
        rb.use_margin, rb.collision_margin = True, 0.001

    gz = ground_top()
    airborne = set(cfg.get("airborne", []))
    for o in bpy.context.scene.objects:
        if o.type != "MESH" or o.name in GROUND_NAMES or o.name in airborne or o.rigid_body is None:
            continue
        if "Wall" in o.name:
            continue
        gap = world_verts_min_z(o) - gz
        if abs(gap) > 1e-4 and -0.05 < gap < SNAP_MAX_GAP:
            o.location.z -= gap
            log.append({"object": o.name, "change": "snapped to floor", "gap_m": round(gap, 4)})
    bpy.context.view_layer.update()
    return log


def add_bevels():
    """Small rounded edges on box-like dynamic objects (render only)."""
    import bpy
    for o in bpy.context.scene.objects:
        rb = o.rigid_body
        if o.type != "MESH" or rb is None or rb.type != "ACTIVE" or rb.collision_shape != "BOX":
            continue
        if len(o.data.vertices) != 8 or any(m.type == "BEVEL" for m in o.modifiers):
            continue
        # bake object scale into the mesh so the bevel is uniform in world units
        if any(abs(s - 1.0) > 1e-6 for s in o.scale):
            o.data = o.data.copy()
            S = o.scale.copy()
            for v in o.data.vertices:
                v.co = (v.co.x * S.x, v.co.y * S.y, v.co.z * S.z)
            o.scale = (1.0, 1.0, 1.0)
        width = 0.06 * min(o.dimensions)          # 1.2 cm on a 0.2 m thick domino
        m = o.modifiers.new("render_bevel", "BEVEL")
        m.width, m.segments, m.limit_method = width, 3, "ANGLE"
        m.harden_normals = False
        m.show_viewport = False
        for p in o.data.polygons:
            p.use_smooth = False
    # spheres: smooth shading (low-poly UV spheres otherwise show facets in Cycles)
    for o in bpy.context.scene.objects:
        rb = o.rigid_body
        if o.type == "MESH" and rb is not None and rb.collision_shape == "SPHERE":
            o.data = o.data.copy()
            for p in o.data.polygons:
                p.use_smooth = True
    bpy.context.view_layer.update()


# --------------------------------------------------------------------------- render
def setup_render(samples):
    import bpy
    sc = bpy.context.scene
    r = sc.render
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
    r.use_motion_blur = False
    r.film_transparent = False
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.color_depth = "8"
    cy = sc.cycles
    cy.device = "CPU"
    cy.samples = samples
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.01
    cy.use_denoising = True
    cy.denoiser = "OPENIMAGEDENOISE"
    cy.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces = 8, 4, 4
    cy.transmission_bounces, cy.transparent_max_bounces = 8, 8
    cy.caustics_reflective = cy.caustics_refractive = False
    cy.blur_glossy = 1.0
    cy.sample_clamp_indirect = 10.0              # kills fireflies from the HDRI sun
    cy.seed = 0
    if sc.world is not None:
        sc.world.cycles.sampling_method = "AUTOMATIC"   # importance-sample the HDRI sun
    cam = sc.camera.data
    cam.sensor_fit = "HORIZONTAL"                 # same horizontal FOV as the source
    cam.dof.use_dof = False
    for o in sc.objects:                         # CausalCascade lights are point-sized
        if o.type == "LIGHT" and o.data.type in {"POINT", "SPOT"} and o.data.shadow_soft_size < 0.05:
            o.data.shadow_soft_size = 0.25            # 25 cm bulb -> soft, realistic penumbra
        if o.type == "LIGHT" and o.data.type == "AREA" and o.data.size < 0.5:
            o.data.size = 1.0


def hdri_key_direction():
    """Pick the key light among the HDRI's bright sources (windows, lamps, sun).

    Candidates are cells of a 64x32 downsampled map whose energy is at least 30% of the
    brightest cell. Among them we take the one most behind/beside the scene as seen from
    the camera, so cast shadows fall toward the camera or sideways and stay visible
    (a light from behind the camera hides every shadow behind its object). Elevation is
    clamped to 30-60 deg. Returns (unit direction toward the light, info dict)."""
    import bpy, numpy as np, mathutils
    sc = bpy.context.scene
    w = sc.world
    env = next(n for n in w.node_tree.nodes if n.type == "TEX_ENVIRONMENT")
    rot_z = 0.0
    for n in w.node_tree.nodes:
        if n.type == "MAPPING":
            rot_z = n.inputs["Rotation"].default_value[2]
    im = env.image
    wd, ht = im.size
    px = np.array(im.pixels[:], dtype=np.float32).reshape(ht, wd, 4)[..., :3]
    lum = px @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    elev_px = ((np.arange(ht) + 0.5) / ht - 0.5) * np.pi           # row 0 = bottom
    e = lum * np.cos(elev_px)[:, None]                                # per-pixel energy
    GW, GH = 64, 32
    cells = e[: ht // GH * GH, : wd // GW * GW].reshape(GH, ht // GH, GW, wd // GW).sum((1, 3))
    vv, uu = np.nonzero(cells >= 0.3 * cells.max())
    fwd = sc.camera.matrix_world.to_quaternion() @ mathutils.Vector((0, 0, -1))
    fwd = mathutils.Vector((fwd.x, fwd.y, 0)).normalized()
    best = None
    for v, u in zip(vv, uu):
        el = ((v + 0.5) / GH - 0.5) * np.pi
        ph = ((u + 0.5) / GW - 0.5) * 2 * np.pi
        d = mathutils.Matrix.Rotation(rot_z, 3, "Z") @ mathutils.Vector(
            (-np.cos(ph) * np.cos(el), np.sin(ph) * np.cos(el), np.sin(el)))
        if d.z < 0:
            continue
        score = mathutils.Vector((d.x, d.y, 0)).normalized().dot(fwd)
        if best is None or score > best[0]:
            best = (score, d, float(cells[v, u] / cells.max()))
    score, d, rel = best
    el = min(max(math.asin(max(-1, min(1, d.z))), math.radians(30)), math.radians(60))
    h = mathutils.Vector((d.x, d.y, 0)).normalized()
    d = mathutils.Vector((h.x * math.cos(el), h.y * math.cos(el), math.sin(el)))
    share = float(np.sort(e.ravel())[::-1][: max(1, e.size // 1000)].sum() / e.sum())
    return d, {"backlight_score": round(score, 2), "relative_energy": round(rel, 2),
               "hdri_top0.1pct_energy_share": round(share, 3)}


def add_key_light(strength, angle_deg):
    """Interior HDRIs (window / ceiling lamp) give only faint shadows in a path tracer.
    Add a sun lamp pointing FROM the HDRI's brightest light, so cast and contact shadows
    have the direction the background implies. Skipped when the scene already has its
    own lamps or the HDRI already contains a strong sun."""
    import bpy, mathutils
    sc = bpy.context.scene
    if any(o.type == "LIGHT" for o in sc.objects):
        return {"key_light": "skipped (scene has its own lights)"}
    dirv, info = hdri_key_direction()
    share = info["hdri_top0.1pct_energy_share"]
    if share > 0.3:
        return {"key_light": f"skipped (HDRI sun carries {share:.0%} of its energy)"}
    lamp = bpy.data.lights.new("HDRI_Key", "SUN")
    lamp.energy, lamp.angle = strength, math.radians(angle_deg)
    lamp.color = (1.0, 0.97, 0.92)
    ob = bpy.data.objects.new("HDRI_Key", lamp)
    sc.collection.objects.link(ob)
    ob.rotation_euler = (-dirv).to_track_quat("-Z", "Y").to_euler()
    return {"key_light": {"dir_to_light": [round(c, 3) for c in dirv], "strength": strength,
                          "angle_deg": angle_deg, **info}}


def render(path):
    import bpy
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


# --------------------------------------------------------------------------- geometry out
def project_all():
    """2D centre / box of every mesh object, Goal Force convention (832x480, y from bottom)."""
    import bpy, mathutils
    from bpy_extras.object_utils import world_to_camera_view
    sc = bpy.context.scene
    out = {}
    for o in sc.objects:
        if o.type != "MESH" or o.name in GROUND_NAMES or "Wall" in o.name:
            continue
        bb = [o.matrix_world @ mathutils.Vector(v) for v in o.bound_box]
        ctr = sum(bb, mathutils.Vector()) / 8
        p = world_to_camera_view(sc, sc.camera, ctr)
        pts = [world_to_camera_view(sc, sc.camera, o.matrix_world @ v.co) for v in o.data.vertices]
        xs, ys = [q.x * W for q in pts], [q.y * H for q in pts]
        rb = o.rigid_body
        out[o.name] = {
            "center_xy": [round(p.x * W, 1), round(p.y * H, 1)],
            "bbox_xyxy": [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)],
            "dynamic": bool(rb and rb.type == "ACTIVE"),
            "mass_kg": round(rb.mass, 4) if rb else None,
            "location": [round(v, 4) for v in o.location],
        }
    return out


# --------------------------------------------------------------------------- physics check
def simulate(n_frames, push=None, push_deg=7.0, push_frames=2):
    """Step the rigid-body world from frame 1 and report how much each dynamic object moved.

    push: {"object": name, "dir": (dx, dy)}. The object is tipped by push_deg about its
    leading bottom edge over push_frames frames as an animated body, then released; Bullet
    keeps the velocity it had. This is a small nudge: just past the tipping angle.
    """
    import bpy, mathutils
    sc = bpy.context.scene
    rbw = sc.rigidbody_world
    rbw.point_cache.frame_start = sc.frame_start
    rbw.point_cache.frame_end = sc.frame_start + n_frames
    dyn = [o for o in sc.objects if o.rigid_body and o.rigid_body.type == "ACTIVE" and o.rigid_body.enabled]
    f0 = sc.frame_start

    if push is not None:
        o = bpy.data.objects[push["object"]]
        dx, dy = push["dir"]
        yaw = math.atan2(dy, dx)
        axis = mathutils.Vector((-math.sin(yaw), math.cos(yaw), 0.0))   # tip toward dir
        half_t = o.dimensions.x / 2 if abs(dx) >= abs(dy) else o.dimensions.y / 2
        loc0 = o.location.copy()
        pivot = loc0 + mathutils.Vector((dx, dy, 0)).normalized() * half_t
        pivot.z = world_verts_min_z(o)
        rot0 = o.rotation_euler.to_matrix()
        o.rigid_body.kinematic = True
        for k in range(push_frames + 1):
            R = mathutils.Matrix.Rotation(math.radians(push_deg) * k / push_frames, 3, axis)
            o.location = pivot + R @ (loc0 - pivot)
            o.rotation_euler = (R @ rot0).to_euler()
            o.keyframe_insert("location", frame=f0 + k)
            o.keyframe_insert("rotation_euler", frame=f0 + k)
            o.rigid_body.keyframe_insert("kinematic", frame=f0 + k)
        o.rigid_body.kinematic = False
        o.rigid_body.keyframe_insert("kinematic", frame=f0 + push_frames + 1)
        sc.frame_set(f0)

    start = {o.name: (o.matrix_world.translation.copy(), o.matrix_world.to_quaternion()) for o in dyn}
    max_disp = {o.name: 0.0 for o in dyn}
    for f in range(f0, f0 + n_frames + 1):
        sc.frame_set(f)
        for o in dyn:
            max_disp[o.name] = max(max_disp[o.name], (o.matrix_world.translation - start[o.name][0]).length)
    res = {}
    for o in dyn:
        q0, q1 = start[o.name][1], o.matrix_world.to_quaternion()
        tilt = math.degrees(q0.rotation_difference(q1).angle)
        res[o.name] = {"max_disp_m": round(max_disp[o.name], 4), "final_rot_deg": round(tilt, 2),
                       "moved": max_disp[o.name] > 0.05 or tilt > 5.0}
    return res


# --------------------------------------------------------------------------- variants
def variants():
    """(scene_id, tag, edit-or-None) for the factual scene and every geometric RQ2 edit.
    Mass edits do not change the image, so they reuse the factual frame."""
    import pandas as pd
    pairs = pd.read_parquet(CC / "tables/rq2_pairs.parquet",
                            columns=["scene_id", "variant_id", "edit_type", "delta_json_path"])
    out = []
    for s in SCENES:
        name = s.split("/")[1]
        out.append((s, f"{name}__factual", None, None))
        for _, r in pairs[pairs.scene_id == s].sort_values("variant_id").iterrows():
            if r.edit_type == "mass":
                continue
            eid = r.variant_id.split("/")[-1]
            out.append((s, f"{name}__{r.edit_type}__{eid}__cf",
                        json.load(open(CC / r.delta_json_path)), r.edit_type))
    return out


def build(scene_id, edit):
    sc = load(scene_id)
    apply_edit(edit)
    log = fix_scene(scene_id)
    return sc, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--only", default=None, help="substring filter on variant tag")
    ap.add_argument("--out", default=str(HERE / "frames"))
    ap.add_argument("--simulate", action="store_true", help="physics checks instead of rendering")
    ap.add_argument("--sim-frames", type=int, default=120)
    ap.add_argument("--save-blend", action="store_true")
    ap.add_argument("--key-strength", type=float, default=3.0, help="sun lamp W/m^2 (0 = none)")
    ap.add_argument("--key-angle", type=float, default=6.0, help="sun angular size (deg)")
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    import bpy

    todo = [v for v in variants() if a.only is None or a.only in v[1]]

    if a.simulate:
        report = {}
        for scene_id, tag, edit, etype in todo:
            cfg = SCENE_FIXES[scene_id]
            entry = {}
            # original CausalCascade scene, untouched, no push (its own built-in start)
            load(scene_id); apply_edit(edit)
            entry["original_scene"] = simulate(a.sim_frames)
            # rebuilt scene with no force: must stay still if it is in equilibrium
            build(scene_id, edit)
            entry["rebuilt_no_force"] = simulate(a.sim_frames)
            if "push" in cfg:
                build(scene_id, edit)
                entry["rebuilt_pushed"] = simulate(a.sim_frames, push=cfg["push"])
            report[tag] = entry
            summ = {k: sorted(n for n, v in d.items() if v["moved"]) for k, d in entry.items()}
            print(tag, json.dumps(summ, ensure_ascii=False))
        p = HERE / "stability.json"
        old = json.loads(p.read_text()) if p.exists() and a.only else {}
        old.update(report)
        p.write_text(json.dumps(old, indent=1, ensure_ascii=False))
        return

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    geo_path, fix_path = HERE / "objects_2d.json", HERE / "scene_fixes.json"
    geo = json.loads(geo_path.read_text()) if geo_path.exists() else {}
    fixes = json.loads(fix_path.read_text()) if fix_path.exists() else {}
    for scene_id, tag, edit, etype in todo:
        sc, log = build(scene_id, edit)
        geo[tag] = {"scene_id": scene_id, "image": f"{tag}.png", "width": W, "height": H,
                    "coords": "x right, y from BOTTOM (Goal Force CSV convention)",
                    "objects": project_all()}
        add_bevels()
        setup_render(a.samples)
        if a.key_strength > 0:
            log.append(add_key_light(a.key_strength, a.key_angle))
        fixes[tag] = log
        if a.save_blend:
            (HERE / "blend").mkdir(exist_ok=True)
            bpy.ops.wm.save_as_mainfile(filepath=str(HERE / "blend" / f"{tag}.blend"), compress=True)
        render(out / f"{tag}.png")
        print("rendered", tag)
    geo_path.write_text(json.dumps(geo, indent=1, ensure_ascii=False))
    fix_path.write_text(json.dumps(fixes, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
