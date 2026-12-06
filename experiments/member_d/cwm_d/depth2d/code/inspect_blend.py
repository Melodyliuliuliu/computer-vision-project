"""Read-only inventory of a CausalCascade .blend (opened with embedded-script auto-run disabled).

Usage (from cwm_d):
  .venv_bpy/bin/python -I depth2d/code/inspect_blend.py depth2d/data/causalcascade_blend/straight_domino_line.blend
"""
import sys
from pathlib import Path

import bpy


def main():
    path = Path(sys.argv[1]).resolve()
    bpy.context.preferences.filepaths.use_scripts_auto_execute = False
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    sc = bpy.context.scene
    print("scene", sc.name, "fps", sc.render.fps, sc.render.fps_base, "frames", sc.frame_start, sc.frame_end,
          "engine", sc.render.engine, "res", sc.render.resolution_x, sc.render.resolution_y)
    print("view transform", sc.view_settings.view_transform, sc.view_settings.look, "exposure", sc.view_settings.exposure)
    rbw = sc.rigidbody_world
    if rbw:
        print("rigidbody world: steps/s", rbw.substeps_per_frame, "solver iters", rbw.solver_iterations,
              "gravity", tuple(sc.gravity), "cache", rbw.point_cache.frame_start, rbw.point_cache.frame_end,
              "collection", rbw.collection.name if rbw.collection else None)
    print("texts (embedded scripts):", [t.name for t in bpy.data.texts])
    print("drivers:", sum(len(o.animation_data.drivers) for o in bpy.data.objects if o.animation_data))
    for im in bpy.data.images:
        print("image", im.name, "packed" if im.packed_file else "NOT packed", im.filepath, im.size[:], im.source)
    w = sc.world
    if w:
        print("world", w.name, "nodes", [n.type for n in w.node_tree.nodes] if w.node_tree else None)
    cam = sc.camera
    print("camera", cam.name, tuple(round(v, 3) for v in cam.location), tuple(round(v, 4) for v in cam.rotation_euler),
          "lens", cam.data.lens, "sensor", cam.data.sensor_width, cam.data.sensor_fit, "type", cam.data.type)
    for o in sc.objects:
        rb = o.rigid_body
        mats = [s.material.name for s in o.material_slots if s.material] if o.type == "MESH" else []
        extra = ""
        if o.type == "MESH":
            extra = f" verts {len(o.data.vertices)} dims {tuple(round(v, 3) for v in o.dimensions)}"
        if o.type == "LIGHT":
            extra = f" light {o.data.type} energy {o.data.energy}"
        print(f"obj {o.name!r:28} {o.type:6} loc {tuple(round(v, 3) for v in o.location)} "
              f"rot {tuple(round(v, 3) for v in o.rotation_euler)} scale {tuple(round(v, 3) for v in o.scale)}"
              f"{extra} rb {(rb.type, rb.collision_shape, round(rb.mass, 3), round(rb.friction, 3), round(rb.restitution, 3)) if rb else None}"
              f" mats {mats} hide_render {o.hide_render}")
    for m in bpy.data.materials:
        if m.node_tree:
            bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            col = tuple(round(v, 3) for v in bsdf.inputs["Base Color"].default_value) if bsdf else None
            tex = [n.image.name for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
            print("material", m.name, "base", col, "textures", tex, "users", m.users)


if __name__ == "__main__":
    main()
