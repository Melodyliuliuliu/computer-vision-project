"""Exact camera and object meshes of CausalCascade's straight_domino_line, for make_layouts.py --camera-exact.

The first layouts (results/1203/layouts.json) used a pinhole camera and object sizes fitted to the
re-rendered frames' 2D/3D correspondences, because the .blend was not available locally. The fit
reprojected the object centres to 0.03 px but traded camera height against object size (camera
z 3.736 vs 3.679 m, domino height 1.848 vs 1.8 m), so silhouettes elsewhere in the room can be off
by a few px. Here the camera is read from the .blend (same render settings as B's
rebuild_scenes.py: 832x480, sensor fit HORIZONTAL) and checked against Blender's own projection.

Writes JSON with: C (camera centre), R (rows: right, down, forward; world -> camera), f_px,
the local mesh vertices of a domino and a vase (scale applied), and the floor top z.

Usage (from cwm_d):
  .venv_bpy/bin/python -I depth2d/code/dump_camera.py <straight_domino_line.blend> <out.json>
"""
import json, math, sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view

W, H = 832, 480


def main():
    blend, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    bpy.context.preferences.filepaths.use_scripts_auto_execute = False
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False, use_scripts=False)
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
    cam = sc.camera
    cam.data.sensor_fit = "HORIZONTAL"
    bpy.context.view_layer.update()
    assert cam.data.type == "PERSP" and abs(cam.data.shift_x) < 1e-9 and abs(cam.data.shift_y) < 1e-9
    M = np.array(cam.matrix_world.to_3x3().normalized())
    C = np.array(cam.matrix_world.translation)
    R = np.stack([M[:, 0], -M[:, 1], -M[:, 2]])          # right, down (= -up), forward (= -local z)
    f = cam.data.lens / cam.data.sensor_width * W

    def project(X):
        Xc = (np.atleast_2d(X) - C) @ R.T
        return np.stack([W / 2 + f * Xc[:, 0] / Xc[:, 2], H / 2 + f * Xc[:, 1] / Xc[:, 2]], 1)

    # check against Blender's projection on every vertex of every object
    err = []
    for o in sc.objects:
        if o.type != "MESH":
            continue
        X = np.array([tuple(o.matrix_world @ v.co) for v in o.data.vertices])
        X = X[(X - C) @ R[2] > 0.1]
        if not len(X):
            continue
        ours = project(X)
        ref = np.array([tuple(world_to_camera_view(sc, cam, __import__("mathutils").Vector(x)))[:2] for x in X])
        ref = np.stack([ref[:, 0] * W, (1 - ref[:, 1]) * H], 1)
        err.append(np.abs(ours - ref).max())

    def local_verts(name):
        o = bpy.data.objects[name]
        S = np.array(o.scale)
        return (np.array([tuple(v.co) for v in o.data.vertices]) * S).round(6).tolist(), [round(v, 6) for v in o.dimensions]

    dv, dd = local_verts("Domino_Teal")
    vv, vd = local_verts("Vase_Back1")
    floor = bpy.data.objects["Floor"]
    floor_top = max((floor.matrix_world @ v.co).z for v in floor.data.vertices)
    fwd = R[2]
    info = dict(source=str(blend.name), C=C.round(6).tolist(), R=R.round(9).tolist(), f_px=round(f, 4),
                lens_mm=cam.data.lens, sensor_width_mm=cam.data.sensor_width,
                yaw_deg=round(math.degrees(math.atan2(fwd[0], fwd[1])), 3),
                pitch_deg=round(math.degrees(math.asin(-fwd[2])), 3),
                roll_deg=round(math.degrees(math.atan2(-R[0][2], -R[1][2])) if abs(R[0][2]) > 1e-9 else 0.0, 3),
                hfov_deg=round(math.degrees(2 * math.atan(W / 2 / f)), 3),
                check_vs_blender_max_px=float(max(err)), floor_top_z=round(floor_top, 6),
                domino=dict(shape="box", size=dd, verts=dv, mass=bpy.data.objects["Domino_Teal"].rigid_body.mass),
                vase=dict(shape="cyl", size=vd, verts=vv, mass=bpy.data.objects["Vase_Back1"].rigid_body.mass))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=1))
    print({k: v for k, v in info.items() if k not in ("domino", "vase", "R")})
    print("domino", dd, "vase", vd, "vase verts", len(vv))


if __name__ == "__main__":
    main()
