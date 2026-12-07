"""Render the depth2d layouts (make_layouts.py) in CausalCascade's straight_domino_line room, with instance
masks, depth, Goal Force input CSVs and Bullet physics truth.

Scene construction and rendering follow B's rebuild_scenes.py (branch goalforce-rerender @ b6a5e22) so the
frames look like the re-rendered CausalCascade frames: same .blend (camera, HDRI world, walls, floor, materials),
floor collider as a box and 1 mm collision margins, render-only bevels on the dominoes, Cycles on the CPU with
256 adaptive samples and OpenImageDenoise, AgX, plus the sun "key light" pointing from the HDRI's brightest
source. The functions marked "verbatim" are copied from that file unchanged.

Differences from rebuild_scenes.py:
  * all dynamic objects are removed except Domino_Teal (A, pushed) and either Domino_Purple (B = domino) or
    Vase_Back1 (B = vase, given Domino_Purple's material so the two B types differ in shape only);
    A and B are placed upright on the floor at the layout's positions (layouts.json);
  * three extra 1-sample Cycles passes with an emission-only material override: visible instance mask
    (A red, B green, A and B both present), amodal masks (each object alone) and depth along the camera axis;
  * physics truth: the push of rebuild_scenes.simulate() (A tipped 7 deg about its leading bottom edge over
    2 frames, then released), with per-frame trajectories of A and B, plus a no-push run (equilibrium check);
  * Goal Force CSVs in make_inputs.py's format, with two captions: P1 (Goal Force's training caption for domino
    scenes, as used for the re-rendered CausalCascade frames) and P2 (scene description only).

The .blend is untrusted data: it is opened with embedded-script auto-run disabled.

Usage (from cwm_d):
  .venv_bpy/bin/python -I depth2d/code/render_layouts.py --blend $PWD/depth2d/data/causalcascade_blend/straight_domino_line.blend \
      --layouts $PWD/depth2d/results/1203/layouts_v2/layouts.json --out $PWD/depth2d/results/1203/renders [--only a-3_domino_S0]
"""
import argparse, json, math, shutil, sys, time
from pathlib import Path

import bpy
import mathutils
import numpy as np

W, H = 832, 480
FPS_TRUTH_T = 0.15                                  # CWM predicts 150 ms ahead
GROUND_NAMES = {"Floor", "Ground", "\u5e73\u9762"}  # the .blend names one floor object "Plane" in Chinese, kept as escapes
A_NAME = "Domino_Teal"
B_NAMES = {"domino": "Domino_Purple", "vase": "Vase_Back1"}
B_MATERIAL = "Mat_Purple"
FORCE = 30.0
CAPTIONS = {
    "P1": {"domino": "A domino collides with another domino, causing a chain reaction.",
           "vase": "A domino collides with another domino, causing a chain reaction."},
    "P2": {"domino": "A teal domino and a purple domino stand upright on a tiled tabletop.",
           "vase": "A teal domino and a purple vase stand upright on a tiled tabletop."},
}


def layout_id(l):
    return f"a{l['a_x']:+.0f}_{l['B']}_{l['cell']}"


# --------------------------------------------------------------------------- scene
def load(blend):
    bpy.context.preferences.filepaths.use_scripts_auto_execute = False
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False, use_scripts=False)
    sc = bpy.context.scene
    sc.frame_set(sc.frame_start)
    return sc


def build(blend, lay):
    """Room of straight_domino_line with only A and B, placed upright on the floor (floor top is z = 0)."""
    sc = load(blend)
    b_name = B_NAMES[lay["B"]]
    removed = []
    for o in list(sc.objects):
        if o.type == "MESH" and o.rigid_body is not None and o.rigid_body.type == "ACTIVE" and o.name not in (A_NAME, b_name):
            removed.append(o.name)
            bpy.data.objects.remove(o, do_unlink=True)
    A, B = bpy.data.objects[A_NAME], bpy.data.objects[b_name]
    if lay["B"] == "vase":
        for slot in B.material_slots:
            slot.material = bpy.data.materials[B_MATERIAL]
        # the vase mesh is a frustum (radius 0.25 m at the bottom, 0.10 m at the top) but CausalCascade gives it a
        # CYLINDER collider (radius 0.25 m all the way up); the truth should follow the geometry the models see
        B.rigid_body.collision_shape = "CONVEX_HULL"
    # contact physics as in rebuild_scenes.fix_scene(): box collider for the floor, 1 mm margins everywhere
    for o in sc.objects:
        rb = o.rigid_body
        if rb is None:
            continue
        if o.name in GROUND_NAMES and rb.collision_shape == "MESH" and len(o.data.vertices) == 8:
            rb.collision_shape = "BOX"
        rb.use_margin, rb.collision_margin = True, 0.001
    for o, spec in ((A, lay["A"]), (B, lay["B_obj"])):
        lo = np.array([tuple(v.co) for v in o.data.vertices])
        assert np.allclose(lo.max(0) + lo.min(0), 0, atol=1e-4), f"{o.name}: mesh not centred on its origin"
        o.rotation_euler = (0.0, 0.0, 0.0)
        o.location = spec["loc"]
    bpy.context.view_layer.update()
    for o in (A, B):
        z0 = min((o.matrix_world @ v.co).z for v in o.data.vertices)
        assert abs(z0) < 1e-4, f"{o.name} bottom at z={z0}"
    return sc, A, B, removed


def add_bevels():                                    # verbatim from rebuild_scenes.py
    """Small rounded edges on box-like dynamic objects (render only)."""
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
def setup_render(samples, device):               # verbatim from rebuild_scenes.py, plus the device choice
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
    if device == "METAL":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == "METAL"
        cy.device = "GPU"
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


def hdri_key_direction():                        # verbatim from rebuild_scenes.py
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


def add_key_light(strength, angle_deg):          # verbatim from rebuild_scenes.py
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
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def flat_material(kind):
    """Emission-only override: 'id' emits the object's colour, 'depth' emits the view-z depth (m)."""
    mat = bpy.data.materials.new(f"depth2d_{kind}")
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    if kind == "id":
        src = nt.nodes.new("ShaderNodeObjectInfo").outputs["Color"]
    else:
        src = nt.nodes.new("ShaderNodeCameraData").outputs["View Z Depth"]
    nt.links.new(src, em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def setup_flat(sc):
    """1 sample, no pixel filter, no denoise, no dither, Standard view, black world: exact per-pixel values."""
    for n in sc.world.node_tree.nodes:
        if n.type == "BACKGROUND":
            n.inputs["Strength"].default_value = 0.0
    cy = sc.cycles
    cy.samples, cy.use_adaptive_sampling, cy.use_denoising = 1, False, False
    cy.pixel_filter_type, cy.filter_width = "BOX", 0.01
    cy.max_bounces = 0
    sc.render.dither_intensity = 0.0
    vs = sc.view_settings
    vs.view_transform, vs.look, vs.exposure, vs.gamma = "Standard", "None", 0.0, 1.0
    sc.render.image_settings.color_management = "FOLLOW_SCENE"


def read_image(path):
    im = bpy.data.images.load(str(path), check_existing=False)
    a = np.array(im.pixels[:], dtype=np.float32).reshape(im.size[1], im.size[0], im.channels)[::-1]
    bpy.data.images.remove(im)
    return a


def mask_passes(sc, A, B, out, lid):
    """Visible masks (both present) and amodal masks (each object alone), A in red, B in green."""
    setup_flat(sc)
    sc.view_layers[0].material_override = flat_material("id")
    for o in sc.objects:
        if o.type == "MESH":
            o.color = (0.0, 0.0, 0.0, 1.0)
    A.color, B.color = (1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0)
    r = sc.render.image_settings
    r.file_format, r.color_mode, r.color_depth = "PNG", "RGB", "8"
    paths = {}
    for tag, hide in (("visible", None), ("A_alone", B), ("B_alone", A)):
        if hide is not None:
            hide.hide_render = True
        p = out / "masks" / f"{lid}__{tag}.png"
        render(p)
        paths[tag] = p
        if hide is not None:
            hide.hide_render = False
    vis, a_al, b_al = (read_image(paths[t]) for t in ("visible", "A_alone", "B_alone"))
    m = dict(A_visible=(vis[..., 0] > 0.5) & (vis[..., 1] < 0.5), B_visible=(vis[..., 1] > 0.5) & (vis[..., 0] < 0.5),
             A_amodal=a_al[..., 0] > 0.5, B_amodal=b_al[..., 1] > 0.5)
    np.savez_compressed(out / "masks" / f"{lid}.npz", **m)
    for p in (paths["A_alone"], paths["B_alone"]):
        p.unlink()                                   # kept in the npz; the visible PNG stays for viewing
    # depth
    sc.view_layers[0].material_override = flat_material("depth")
    r.file_format, r.color_mode, r.color_depth, r.exr_codec = "OPEN_EXR", "RGB", "32", "ZIP"
    p = out / "depth" / f"{lid}.exr"
    render(p)
    depth = read_image(p)[..., 0]
    p.unlink()
    np.savez_compressed(out / "depth" / f"{lid}.npz", depth_m=depth.astype(np.float32))
    return m, depth


# --------------------------------------------------------------------------- geometry out
def project(sc, X):
    from bpy_extras.object_utils import world_to_camera_view
    p = world_to_camera_view(sc, sc.camera, mathutils.Vector(X))
    return p.x * W, p.y * H                           # y from the BOTTOM (Goal Force CSV convention)


def object_entry(sc, o, role):
    """Same fields as rebuild_scenes.project_all() (Goal Force convention: 832x480, y from bottom)."""
    from bpy_extras.object_utils import world_to_camera_view
    bb = [o.matrix_world @ mathutils.Vector(v) for v in o.bound_box]
    ctr = sum(bb, mathutils.Vector()) / 8
    p = world_to_camera_view(sc, sc.camera, ctr)
    pts = [world_to_camera_view(sc, sc.camera, o.matrix_world @ v.co) for v in o.data.vertices]
    xs, ys = [q.x * W for q in pts], [q.y * H for q in pts]
    rb = o.rigid_body
    return {"role": role, "name": o.name, "center_xy": [round(p.x * W, 1), round(p.y * H, 1)],
            "bbox_xyxy": [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)],
            "dynamic": bool(rb and rb.type == "ACTIVE"), "mass_kg": round(rb.mass, 4) if rb else None,
            "location": [round(v, 4) for v in o.location], "dimensions": [round(v, 4) for v in o.dimensions],
            "material": o.material_slots[0].material.name if o.material_slots else None}


def mask_stats(m, depth, u, poke_xy_down):
    """2D relation measured on the rendered masks (y down), push direction u (y down)."""
    def proj(mask, v):
        ys, xs = np.nonzero(mask)
        return xs * v[0] + ys * v[1]
    pa, pb = proj(m["A_amodal"], u), proj(m["B_amodal"], u)
    s = {k: int(v.sum()) for k, v in m.items()}
    s["A_occluded_frac"] = round(1 - s["A_visible"] / max(s["A_amodal"], 1), 3)
    s["B_occluded_frac"] = round(1 - s["B_visible"] / max(s["B_amodal"], 1), 3)
    s["amodal_overlap_frac_of_B"] = round(float((m["A_amodal"] & m["B_amodal"]).sum() / max(s["B_amodal"], 1)), 3)
    # gap between the silhouettes along the push direction, pixel-centre convention (1 px coarser than the layout's)
    s["gap_px_along_push"] = round(float(pb.min() - pa.max()), 1) if len(pa) and len(pb) else None
    s["B_in_front_of_A"] = None
    both = m["A_amodal"] & m["B_amodal"]
    if both.any():                                   # who wins where the silhouettes overlap
        s["B_in_front_of_A"] = bool((m["B_visible"] & both).sum() > (m["A_visible"] & both).sum())
    s["A_depth_median_m"] = round(float(np.median(depth[m["A_visible"]])), 3) if m["A_visible"].any() else None
    s["B_depth_median_m"] = round(float(np.median(depth[m["B_visible"]])), 3) if m["B_visible"].any() else None
    x, y = poke_xy_down
    half = 480 / 224 * 4                             # one CWM patch (8 px at 224) around the poke point
    win = m["A_visible"][int(round(y - half)):int(round(y + half)), int(round(x - half)):int(round(x + half))]
    s["poke_patch_on_A_visible_frac"] = round(float(win.mean()), 3) if win.size else None
    return s


# --------------------------------------------------------------------------- physics truth
def world_verts_min_z(o):                        # verbatim from rebuild_scenes.py
    deps = bpy.context.evaluated_depsgraph_get()
    me = o.evaluated_get(deps).to_mesh()
    z = min((o.matrix_world @ v.co).z for v in me.vertices)
    o.evaluated_get(deps).to_mesh_clear()
    return z


def simulate(sc, A, B, n_frames, push, push_deg=7.0, push_frames=2):
    """rebuild_scenes.simulate() with per-frame trajectories. push: tip A by push_deg about its leading bottom
    edge (toward +x) over push_frames frames as an animated body, then release; Bullet keeps its velocity."""
    rbw = sc.rigidbody_world
    rbw.point_cache.frame_start = sc.frame_start
    rbw.point_cache.frame_end = sc.frame_start + n_frames
    f0 = sc.frame_start
    if push:
        o, (dx, dy) = A, (1.0, 0.0)
        yaw = math.atan2(dy, dx)
        axis = mathutils.Vector((-math.sin(yaw), math.cos(yaw), 0.0))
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
    start = {o.name: (o.matrix_world.translation.copy(), o.matrix_world.to_quaternion()) for o in (A, B)}
    traj = {"A": [], "B": []}
    for f in range(f0, f0 + n_frames + 1):
        sc.frame_set(f)
        for role, o in (("A", A), ("B", B)):
            t0, q0 = start[o.name]
            disp = (o.matrix_world.translation - t0).length
            tilt = math.degrees(q0.rotation_difference(o.matrix_world.to_quaternion()).angle)
            traj[role].append((round(disp, 4), round(tilt, 2)))
    fps = sc.render.fps / sc.render.fps_base
    res = {"fps": fps, "n_frames": n_frames}
    for role in ("A", "B"):
        d = np.array(traj[role])
        moved = bool(d[:, 0].max() > 0.05 or d[-1, 1] > 5.0)       # rebuild_scenes.simulate()'s criterion
        first = next((i for i, (dd, tt) in enumerate(traj[role]) if dd > 0.005 or tt > 0.5), None)
        k015 = int(math.ceil(FPS_TRUTH_T * fps))
        res[role] = {"moved": moved, "max_disp_m": float(d[:, 0].max()), "final_tilt_deg": float(d[-1, 1]),
                     "first_motion_s": None if first is None else round(first / fps, 3),
                     f"disp_m_at_{k015}f": float(d[k015, 0]), f"tilt_deg_at_{k015}f": float(d[k015, 1]),
                     "trajectory_disp_tilt": traj[role]}
    return res


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", type=Path, required=True)
    ap.add_argument("--layouts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default=None, help="substring filter on the layout id, e.g. a-3_domino_S0")
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--device", choices=["CPU", "METAL"], default="CPU")
    ap.add_argument("--sim-frames", type=int, default=120, help="5 s at the scene's 24 fps")
    ap.add_argument("--key-strength", type=float, default=3.0)
    ap.add_argument("--key-angle", type=float, default=6.0)
    a = ap.parse_args()
    L = json.loads(a.layouts.read_text())
    for sub in ("rgb", "masks", "depth", "meta", "physics"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    todo = [l for l in L["layouts"] if l["feasible"] and (a.only is None or a.only in layout_id(l))]
    t_all = time.perf_counter()
    for i, lay in enumerate(todo, 1):
        lid = layout_id(lay)
        if (a.out / "meta" / f"{lid}.json").exists():
            print(f"[{i}/{len(todo)}] skip (exists) {lid}", flush=True)
            continue
        t0 = time.perf_counter()
        sc, A, B, removed = build(a.blend, lay)
        objs = {"A": object_entry(sc, A, "A"), "B": object_entry(sc, B, "B")}
        b_collider = B.rigid_body.collision_shape
        p0, p1 = project(sc, A.location), project(sc, A.location + mathutils.Vector((0.1, 0, 0)))
        ang = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0])) % 360         # y up, as in the CSVs
        u_down = (math.cos(math.radians(ang)), -math.sin(math.radians(ang)))
        add_bevels()
        setup_render(a.samples, a.device)
        key = add_key_light(a.key_strength, a.key_angle) if a.key_strength > 0 else {"key_light": "none"}
        t1 = time.perf_counter()
        render(a.out / "rgb" / f"{lid}.png")
        t_rgb = time.perf_counter() - t1
        poke = objs["A"]["center_xy"]
        m, depth = mask_passes(sc, A, B, a.out, lid)
        ms = mask_stats(m, depth, u_down, (poke[0], H - poke[1]))
        # physics: fresh scene each time (rendering changed materials, world and keyframes)
        phys = {}
        for tag, push in (("no_push", False), ("push", True)):
            sc2, A2, B2, _ = build(a.blend, lay)
            phys[tag] = simulate(sc2, A2, B2, a.sim_frames, push)
        (a.out / "physics" / f"{lid}.json").write_text(json.dumps(phys))
        csv_rows = {}
        for pset, caps in CAPTIONS.items():
            csv_rows[pset] = {"image": f"{lid}__{pset}.png", "projectile_force_angle": round(ang, 1),
                              "projectile_force_magnitude": FORCE,
                              "projectile_coordx": int(round(poke[0])), "projectile_coordy": int(round(poke[1])),
                              "projectile_mass": -1, "target_indirect_force_angle": -1.0,
                              "target_indirect_force_magnitude": -1.0, "target_coordx": 0, "target_coordy": 0,
                              "target_mass": -1, "width": W, "height": H, "caption": caps[lay["B"]]}
        meta ={"id": lid, "layout": lay, "image": f"rgb/{lid}.png", "width": W, "height": H,
                "coords": "objects: x right, y from BOTTOM (Goal Force CSV convention); masks/depth arrays: row 0 = top",
                "objects": objs, "force_angle_deg_yup": round(ang, 2), "push_dir_img_ydown": [round(v, 4) for v in u_down],
                "masks": ms, "removed_objects": removed, "key_light": key["key_light"],
                "physics_setup": {"B_collider": b_collider, "push": "A tipped 7 deg about its leading bottom edge over 2 frames, then released (rebuild_scenes.simulate)"},
                "physics_summary": {tag: {r: {kk: phys[tag][r][kk] for kk in ("moved", "max_disp_m", "final_tilt_deg", "first_motion_s")}
                                          for r in ("A", "B")} for tag in phys},
                "gf_csv_rows": csv_rows,
                "render": {"engine": "CYCLES", "device": a.device, "samples": a.samples, "rgb_seconds": round(t_rgb, 1),
                           "bpy": bpy.app.version_string}, "seconds": round(time.perf_counter() - t0, 1)}
        (a.out / "meta" / f"{lid}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        pb = meta["physics_summary"]["push"]["B"]
        print(f"[{i}/{len(todo)}] {lid}  rgb {t_rgb:.0f}s total {meta['seconds']:.0f}s | 2D gap {ms['gap_px_along_push']} px, "
              f"B occl {ms['B_occluded_frac']}, poke on A {ms['poke_patch_on_A_visible_frac']} | push: B moved {pb['moved']} "
              f"(first {pb['first_motion_s']} s, max {pb['max_disp_m']:.3f} m) | no push: A {meta['physics_summary']['no_push']['A']['moved']} "
              f"B {meta['physics_summary']['no_push']['B']['moved']}", flush=True)
    print(f"done in {time.perf_counter() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
