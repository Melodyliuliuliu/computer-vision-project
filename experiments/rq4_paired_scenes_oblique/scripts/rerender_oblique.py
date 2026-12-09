"""RE-RENDER of Member A's RQ4 paired scenes from an oblique (45 deg) perspective camera.

Why: the original first frames (experiments/rq4_paired_scenes) use an orthographic top-down
camera, where the gray cylinder obstacle looks like a flat disc, i.e. like another ball.

What changes (and nothing else):
  * camera: orthographic top-down  ->  perspective, pitched 45 deg below horizontal, looking
    at the table centre from the image-bottom side (image "up" is still world +y, away from
    the camera);
  * tabletop is scaled 4x in x and y so its edge is not in view (visual only; its top surface
    and height are unchanged);
  * oracle pixel fields (center_px, center_norm, radius_px), the Goal Force target coordinates
    and the goal-force angle are re-projected through the new camera.
Object positions, sizes, colours, materials, light, rigid bodies, relations (path_clear /
blocked_by), expected_initiator, force magnitude and captions are copied unchanged.

The original .blend files are only read, never written. Outputs go to this package
(experiments/rq4_paired_scenes_oblique/data/...).

Usage (repo root; needs the `bpy` module, tested with bpy 5.3.1, or `blender -b -P ... --`):
    python experiments/rq4_paired_scenes_oblique/scripts/rerender_oblique.py            # render all 52
    python experiments/rq4_paired_scenes_oblique/scripts/rerender_oblique.py --dry-run  # projection only
"""
import argparse
import copy
import csv
import json
import math
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

PKG = Path(__file__).resolve().parents[1]                     # .../rq4_paired_scenes_oblique
SRC = PKG.parent / "rq4_paired_scenes"                        # Member A's package (read only)

ELEVATION_DEG = 45.0      # camera pitch below horizontal
DISTANCE = 9.0            # Blender units from the table centre (1 unit = 100 original px)
LENS_MM = 38.0
FLOOR_SCALE = 4.0


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="project only, no render or writes")
    ap.add_argument("--only", default=None, help="e.g. scene_01 or scene_01/blocked")
    return ap.parse_args(argv)


def set_camera(scene):
    cam = scene.camera
    cam.name = "oblique_camera"
    cam.data.type = "PERSP"
    cam.data.lens = LENS_MM
    cam.data.sensor_width = 36.0
    cam.data.sensor_fit = "HORIZONTAL"
    e = math.radians(ELEVATION_DEG)
    cam.location = Vector((0.0, -DISTANCE * math.cos(e), DISTANCE * math.sin(e)))
    cam.rotation_euler = (math.pi / 2 - e, 0.0, 0.0)          # looks at (0, 0, 0)
    bpy.context.view_layer.update()
    return cam


def project(scene, cam, p):
    """World point -> image pixels, origin top left, y down (oracle convention)."""
    W, H = scene.render.resolution_x, scene.render.resolution_y
    v = world_to_camera_view(scene, cam, Vector(p))
    return v.x * W, (1.0 - v.y) * H


def apparent_radius(scene, cam, centre, r):
    """Half the projected width of a horizontal segment of length 2r through the centre."""
    a = project(scene, cam, (centre[0] - r, centre[1], centre[2]))
    b = project(scene, cam, (centre[0] + r, centre[1], centre[2]))
    return math.dist(a, b) / 2


def image_angle(scene, cam, centre, world_angle_deg):
    """Goal-force direction (world xy plane) -> image angle, 0 = right, 90 = up."""
    t = math.radians(world_angle_deg)
    step = 0.5
    p0 = project(scene, cam, centre)
    p1 = project(scene, cam, (centre[0] + step * math.cos(t), centre[1] + step * math.sin(t), centre[2]))
    return math.degrees(math.atan2(-(p1[1] - p0[1]), p1[0] - p0[0])) % 360


def obj_record(scene, cam, ob, r_world, W, H, old):
    c = tuple(ob.location)
    x, y = project(scene, cam, c)
    gx, gy = project(scene, cam, (c[0], c[1], 0.0))
    rec = copy.deepcopy(old)
    rec["center_px"] = [round(x), round(y)]
    rec["center_norm"] = [round(x / W, 6), round(y / H, 6)]
    rec["radius_px"] = round(apparent_radius(scene, cam, c, r_world))
    rec["ground_contact_px"] = [round(gx), round(gy)]
    rec["topdown_center_px"] = old["center_px"]
    rec["topdown_radius_px"] = old["radius_px"]
    return rec


def process(entry, dry):
    base, variant = entry["base_id"], entry["variant"]
    oracle = json.loads((SRC / entry["oracle_json"]).read_text())
    bpy.ops.wm.open_mainfile(filepath=str(SRC / entry["blend"]))
    scene = bpy.context.scene
    W, H = scene.render.resolution_x, scene.render.resolution_y
    floor = bpy.data.objects["tabletop"]
    floor.scale = (floor.scale[0] * FLOOR_SCALE, floor.scale[1] * FLOOR_SCALE, floor.scale[2])
    cam = set_camera(scene)

    new = copy.deepcopy(oracle)
    for name, old in oracle["objects"].items():
        new["objects"][name] = obj_record(scene, cam, bpy.data.objects[name], old["radius_px"] / 100, W, H, old)
    new["obstacles"] = [obj_record(scene, cam, bpy.data.objects[ob["id"]], ob["radius_px"] / 100, W, H, ob)
                        for ob in oracle["obstacles"]]
    tgt = tuple(bpy.data.objects["target"].location)
    world_angle = oracle["goal_force"]["angle_deg"]
    new["goal_force"]["angle_deg"] = round(image_angle(scene, cam, tgt, world_angle), 1)
    new["goal_force"]["world_angle_deg"] = world_angle
    new["coordinate_system"] = ("image pixels; origin top left; x right; y down. RE-RENDERED: oblique "
                                "perspective camera; center_px is the projected 3D object centre")
    new["camera"] = {"type": "perspective", "elevation_deg": ELEVATION_DEG, "distance": DISTANCE,
                     "lens_mm": LENS_MM, "sensor_width_mm": 36.0, "location": list(cam.location),
                     "rotation_euler": list(cam.rotation_euler), "look_at": [0, 0, 0]}
    new["rerender"] = {"source_oracle": entry["oracle_json"], "source_blend": entry["blend"],
                       "note": "re-rendered from rq4_paired_scenes with an oblique camera; scene contents unchanged"}

    if dry:
        return new
    out_dir = PKG / "data" / "scenes" / base / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    blend_out = PKG / "data" / "blender" / base / f"{variant}.blend"
    blend_out.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_dir / "input_blender.png")
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    bpy.ops.render.render(write_still=True)
    (out_dir / "oracle.json").write_text(json.dumps(new, indent=2) + "\n")

    # Goal Force handoff CSV, same schema as Member A's input_blender.csv (oracle y-down coords;
    # make_goalforce_inputs.py flips y for Goal Force)
    with open(SRC / entry["input_csv"], newline="") as f:
        reader = csv.DictReader(f)
        fields, (row,) = reader.fieldnames, list(reader)
    row["image"] = "input_blender.png"
    row["target_coordx"], row["target_coordy"] = map(str, new["objects"]["target"]["center_px"])
    row["target_indirect_force_angle"] = str(new["goal_force"]["angle_deg"])
    with open(out_dir / "input_blender.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerow(row)
    return new


def main():
    a = args()
    manifest = json.loads((SRC / "data" / "manifest_blender.json").read_text())
    out_entries, worst = [], []
    for entry in manifest["variants"]:
        key = f"{entry['base_id']}/{entry['variant']}"
        if a.only and not (key == a.only or entry["base_id"] == a.only):
            continue
        o = process(entry, a.dry_run)
        W, H = o["image_size_px"]
        for name, rec in list(o["objects"].items()) + [(ob["id"], ob) for ob in o["obstacles"]]:
            (x, y), r = rec["center_px"], rec["radius_px"]
            worst.append((min(x - r, W - x - r, y - r, H - y - r), key, name))
        print(f"{key}: force {o['goal_force']['world_angle_deg']} -> {o['goal_force']['angle_deg']} deg, "
              f"target {o['objects']['target']['center_px']}", flush=True)
        out_entries.append({**entry,
                            "input_png": f"data/scenes/{entry['base_id']}/{entry['variant']}/input_blender.png",
                            "input_csv": f"data/scenes/{entry['base_id']}/{entry['variant']}/input_blender.csv",
                            "oracle_json": f"data/scenes/{entry['base_id']}/{entry['variant']}/oracle.json",
                            "blend": f"data/blender/{entry['base_id']}/{entry['variant']}.blend"})
    print("min margin to the image border (px):", min(worst))
    if not a.dry_run and not a.only:
        (PKG / "data" / "manifest_blender.json").write_text(json.dumps(
            {"schema_version": 1, "renderer": f"Blender (bpy) {bpy.app.version_string}",
             "rerender": "oblique perspective camera, see README.md", "variants": out_entries}, indent=2) + "\n")


if __name__ == "__main__":
    main()
