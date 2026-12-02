"""Run inside Blender to verify saved scene geometry against oracle metadata.

Usage:
    blender -b --factory-startup -P scripts/validate_blender_files.py -- data/manifest_blender.json
"""

import json
import math
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    if "--" not in sys.argv:
        raise SystemExit("Expected -- MANIFEST_JSON")
    manifest_path = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    manifest = json.loads(manifest_path.read_text())
    root = manifest_path.parent.parent
    for entry in manifest["variants"]:
        label = f'{entry["base_id"]}/{entry["variant"]}'
        blend = root / entry["blend"]
        oracle = json.loads((root / entry["oracle_json"]).read_text())
        bpy.ops.wm.open_mainfile(filepath=str(blend))
        scene = bpy.context.scene
        camera = scene.camera
        check(camera is not None and camera.data.type == "ORTHO", f"Bad camera: {label}")
        check((scene.render.resolution_x, scene.render.resolution_y) == (832, 480), f"Bad resolution: {label}")
        for name, spec in oracle["objects"].items():
            obj = bpy.data.objects.get(name)
            check(obj is not None and obj.rigid_body is not None, f"Missing ball: {label}/{name}")
            expected_shape = "SPHERE" if spec["shape"] == "ball" else "CYLINDER"
            check(obj.rigid_body.type == "ACTIVE" and obj.rigid_body.collision_shape == expected_shape, f"Bad object physics: {label}/{name}")
            projected = world_to_camera_view(scene, camera, obj.location)
            x, y = projected.x * 832, (1 - projected.y) * 480
            ox, oy = spec["center_px"]
            check(math.hypot(x - ox, y - oy) < 1.0, f"Ball projection mismatch: {label}/{name}: {(x,y)} vs {(ox,oy)}")
        obstacle_count = 0
        for spec in oracle["obstacles"]:
            obj = bpy.data.objects.get(spec["id"])
            check(obj is not None and obj.rigid_body is not None, f"Missing obstacle: {label}")
            check(obj.rigid_body.type == "PASSIVE" and obj.rigid_body.collision_shape == "CYLINDER", f"Bad obstacle physics: {label}")
            projected = world_to_camera_view(scene, camera, obj.location)
            x, y = projected.x * 832, (1 - projected.y) * 480
            ox, oy = spec["center_px"]
            check(math.hypot(x - ox, y - oy) < 1.0, f"Obstacle projection mismatch: {label}")
            obstacle_count += 1
        check(int("obstacle_1" in bpy.data.objects) == obstacle_count, f"Unexpected obstacle: {label}")
        floor = bpy.data.objects.get("tabletop")
        check(floor is not None and floor.rigid_body.type == "PASSIVE", f"Bad tabletop: {label}")
        # Check the saved 3D meshes, independently of the 2D oracle formula.
        depsgraph = bpy.context.evaluated_depsgraph_get()
        target = bpy.data.objects["target"]
        for name in ("primary", "alternate"):
            candidate = bpy.data.objects[name]
            direction = target.location - candidate.location
            distance = direction.length
            unit = direction.normalized()
            origin = candidate.location + unit * (oracle["objects"][name]["radius_px"] / 100 + 0.03)
            hit, _, _, _, hit_obj, _ = scene.ray_cast(depsgraph, origin, unit, distance=distance)
            expected_first = "target" if oracle["relations"][name]["path_clear"] else "obstacle_1"
            check(hit and hit_obj.name == expected_first, f"3D corridor mismatch: {label}/{name}; hit={getattr(hit_obj, 'name', None)}, expected={expected_first}")
    print(f"PASS: {len(manifest['variants'])} Blender scenes, object projections, rigid bodies, camera, 3D corridor ray casts")


if __name__ == "__main__":
    main()
