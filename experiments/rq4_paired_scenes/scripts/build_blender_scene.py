"""Build a Blender scene from Member A's benchmark oracle.

Usage (inside Blender):
    blender -b -P scripts/build_blender_scene.py -- data/scenes/scene_01/blocked/oracle.json /tmp/scene_01_blocked

Writes /tmp/scene_01_blocked.blend and /tmp/scene_01_blocked.png. This is a
3D rendering bridge, not a verified physics rollout. It must be run and
inspected on a machine with Blender before its images replace schematic inputs.
"""

import json
import sys
from pathlib import Path

import bpy


def args_after_double_dash():
    if "--" not in sys.argv:
        raise SystemExit("Expected: -- ORACLE_JSON OUTPUT_STEM")
    args = sys.argv[sys.argv.index("--") + 1:]
    if len(args) != 2:
        raise SystemExit("Expected: -- ORACLE_JSON OUTPUT_STEM or -- MANIFEST_JSON OUTPUT_DIR")
    return Path(args[0]).resolve(), Path(args[1]).resolve()


def material(name, rgba, roughness=0.45):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgba, 1.0)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*rgba, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
    return mat


def world_xy(pixel, width, height):
    # 100 pixels = one Blender unit. Camera's orthographic scale matches width.
    return ((pixel[0] - width / 2) / 100, (height / 2 - pixel[1]) / 100)


def add_object(name, pixel, radius_px, shape, mat, width, height):
    x, y = world_xy(pixel, width, height)
    radius = radius_px / 100
    if shape == "ball":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=radius, location=(x, y, radius + 0.02))
    elif shape == "puck":
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=radius, depth=0.16, location=(x, y, 0.10))
    else:
        raise ValueError(f"Unsupported object shape: {shape}")
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(mat)
    if shape == "ball":
        bpy.ops.object.shade_smooth()
    else:
        bevel = obj.modifiers.new("rounded_puck_edge", "BEVEL")
        bevel.width = 0.025
        bevel.segments = 2
    bpy.ops.rigidbody.object_add()
    obj.rigid_body.type = "ACTIVE"
    obj.rigid_body.collision_shape = "SPHERE" if shape == "ball" else "CYLINDER"
    obj.rigid_body.mass = 1.0
    obj.rigid_body.friction = 0.55
    obj.rigid_body.restitution = 0.65
    return obj


def add_obstacle(obstacle, mat, width, height):
    x, y = world_xy(obstacle["center_px"], width, height)
    radius = obstacle["radius_px"] / 100
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=radius, depth=0.48, location=(x, y, 0.25))
    obj = bpy.context.object
    obj.name = obstacle["id"]
    obj.data.materials.append(mat)
    bpy.ops.rigidbody.object_add()
    obj.rigid_body.type = "PASSIVE"
    obj.rigid_body.collision_shape = "CYLINDER"
    return obj


def build_one(oracle_path, output_stem):
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
    width, height = oracle["image_size_px"]
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    visual = oracle["variant"] == "visual_change"
    colors = {
        "target": (0.66, 0.12, 0.11) if not visual else (0.57, 0.16, 0.30),
        "cyan": (0.02, 0.49, 0.52) if not visual else (0.29, 0.23, 0.60),
        "orange": (0.79, 0.38, 0.08) if not visual else (0.62, 0.28, 0.05),
        "ground": (0.69, 0.68, 0.62) if not visual else (0.61, 0.74, 0.66),
    }
    mats = {key: material(key, rgb) for key, rgb in colors.items()}
    mats["obstacle"] = material("obstacle", (0.19, 0.23, 0.25), roughness=0.8)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -0.11))
    floor = bpy.context.object
    floor.name = "tabletop"
    floor.scale = (width / 100, height / 100, 0.2)
    floor.data.materials.append(mats["ground"])
    bpy.ops.rigidbody.object_add()
    floor.rigid_body.type = "PASSIVE"
    floor.rigid_body.collision_shape = "BOX"
    floor.rigid_body.friction = 0.8

    for name, obj in oracle["objects"].items():
        color_key = "target" if name == "target" else oracle["candidate_color_assignment"][name]
        add_object(name, obj["center_px"], obj["radius_px"], obj["shape"], mats[color_key], width, height)
    for obstacle in oracle["obstacles"]:
        add_obstacle(obstacle, mats["obstacle"], width, height)

    bpy.ops.object.camera_add(location=(0, 0, 10))
    camera = bpy.context.object
    camera.name = "top_down_camera"
    camera.rotation_euler = (0, 0, 0)  # Camera looks along local -Z.
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = width / 100
    bpy.context.scene.camera = camera

    bpy.ops.object.light_add(type="AREA", location=(-2.5, 1.8, 5.0))
    bpy.context.object.data.energy = 700
    bpy.context.object.data.shape = "RECTANGLE"
    bpy.context.object.data.size = 5.0
    bpy.context.object.data.size_y = 3.5

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.world.color = (0.70, 0.70, 0.70)
    scene.frame_set(1)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(output_stem) + ".png"
    bpy.ops.wm.save_as_mainfile(filepath=str(output_stem) + ".blend")
    bpy.ops.render.render(write_still=True)
    print(f"Saved {output_stem}.blend and {output_stem}.png")


def main():
    input_path, output_path = args_after_double_dash()
    data = json.loads(input_path.read_text(encoding="utf-8"))
    if "variants" in data:
        manifest = data
        root = input_path.parent.parent
        for entry in manifest["variants"]:
            oracle_path = root / entry["oracle_json"]
            output_stem = output_path / entry["base_id"] / entry["variant"]
            build_one(oracle_path, output_stem)
    else:
        build_one(input_path, output_path)


if __name__ == "__main__":
    main()
