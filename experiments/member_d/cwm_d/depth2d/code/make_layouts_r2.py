"""Round-2 layouts for the depth2d experiment (DESIGN.md §15).

Round 1 matched the 2D relation on the gap along the push direction, which is tilted ~2.8 deg upwards in the image,
so the silhouettes themselves were 2-18 px apart and further apart when B stood in front. Here B's x (at a fixed
depth) is solved so that the closest distance between the projected silhouettes (convex hulls of the exact mesh
vertices, 832x480 px) equals a target, with B always on the push side of A.

Cells (3 A positions x 2 B types each):
  d0_3 B15_3 B40_3 F15_3 F25_3          same depth / 1.5 m behind / 4 m behind / 1.5 m in front / 2.5 m in front, 3 px
  d0_55 B15_55 B40_55 F15_55 F25_55     the same depths, 55 px (round 1's CH was 50-77 px)
  B15_9 B15_17 B15_34                   1.5 m behind at 9, 17, 34 px (with B15_3 and B15_55: a distance sweep)
  O40p                                  4 m behind, A's silhouette covers 30% of B, B on the push side

Usage (from cwm_d):
  python -I depth2d/code/make_layouts_r2.py \
      --camera-exact depth2d/results/1203/layouts_v2/camera_exact.json --out depth2d/results/1203/r2/layouts
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_layouts as ml  # noqa: E402

W, H = ml.W, ml.H
CROP = 480
DEPTHS = {"d0": 0.0, "B15": 1.5, "B40": 4.0, "F15": -1.5, "F25": -2.5}


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def contour_dist(P, Q):
    """Closest distance between two convex polygons (px); 0 if they touch or overlap."""
    area, _ = cv2.intersectConvexConvex(P.astype(np.float32), Q.astype(np.float32))
    if area > 0:
        return 0.0
    d = min(seg_dist(p, Q[i], Q[(i + 1) % len(Q)]) for p in P for i in range(len(Q)))
    return min(d, min(seg_dist(q, P[i], P[(i + 1) % len(P)]) for q in Q for i in range(len(P))))


def crop_x0(cam, a):
    p, _ = ml.project(cam, np.array(a["loc"]))
    return int(round(min(max(p[0, 0] - CROP / 2, 0), W - CROP)))


def b_at(bt, x, y):
    return dict(bt, loc=[float(x), float(y), bt["size"][2] / 2])


def feasible(cam, a, b, u):
    """B fully inside the image and the CWM crop, and on the push side of A."""
    uv, _ = ml.project(cam, ml.pts(b))
    x0 = crop_x0(cam, a)
    inside = (uv[:, 0] >= x0).all() and (uv[:, 0] < x0 + CROP).all() and (uv[:, 1] >= 0).all() and (uv[:, 1] < H).all()
    side = (ml.silhouette(cam, b) @ u).mean() > (ml.silhouette(cam, a) @ u).mean()
    return bool(inside and side)


def solve(cam, a, bt, y, u, f, lo, hi, pick="first"):
    """Root of f(B at x) in [lo, hi] among feasible positions, by scan + bisection."""
    xs = np.linspace(lo, hi, 401)
    vals = []
    for x in xs:
        b = b_at(bt, x, y)
        vals.append(f(b) if feasible(cam, a, b, u) else None)
    idx = [j for j in range(len(xs) - 1) if vals[j] is not None and vals[j + 1] is not None and np.sign(vals[j]) != np.sign(vals[j + 1])]
    if not idx:
        return None
    j = idx[0] if pick == "first" else idx[-1]
    x0, x1, f0 = xs[j], xs[j + 1], vals[j]
    for _ in range(40):
        xm = (x0 + x1) / 2
        fm = f(b_at(bt, xm, y))
        if np.sign(fm) == np.sign(f0):
            x0, f0 = xm, fm
        else:
            x1 = xm
    return (x0 + x1) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera-exact", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--a-x", type=float, nargs="+", default=[-3.0, -1.0, 1.0])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ex = json.loads(args.camera_exact.read_text())
    cam = dict(C=np.array(ex["C"]), R=np.array(ex["R"]), f=ex["f_px"])
    for kind in ("domino", "vase"):
        ml.SHAPE_VERTS[ex[kind]["shape"]] = np.array(ex[kind]["verts"])
    dom = dict(shape="box", size=ex["domino"]["size"])
    vase = dict(shape="cyl", size=ex["vase"]["size"])

    cells = [(f"{dn}_{d}", dn, d) for d in (3, 55) for dn in DEPTHS] + [(f"B15_{d}", "B15", d) for d in (9, 17, 34)] + [("O40p", "B40", None)]
    layouts = []
    for ax in args.a_x:
        a = dict(dom, loc=[ax, 0.0, dom["size"][2] / 2])
        u = ml.push_dir_2d(cam, a)
        sa = ml.silhouette(cam, a)
        for bname, bt in (("domino", dom), ("vase", vase)):
            for cell, dn, target in cells:
                y = DEPTHS[dn]
                if target is not None:
                    x = solve(cam, a, bt, y, u, lambda b: contour_dist(sa, ml.silhouette(cam, b)) - target, ax - 4, ax + 6)
                else:   # O40p: first root of overlap = 0.30 coming in from the push side
                    def f(b):
                        r = ml.relation_2d(cam, a, b, u)
                        return 0.30 - r["overlap_frac_of_B"]
                    x = solve(cam, a, bt, y, u, f, ax - 4, ax + 6, pick="last")
                if x is None:
                    layouts.append(dict(a_x=ax, B=bname, cell=cell, feasible=False))
                    continue
                b = b_at(bt, round(x, 4), y)
                rel = ml.relation_2d(cam, a, b, u)
                x_gap = round(b["loc"][0] - b["size"][0] / 2 - (a["loc"][0] + a["size"][0] / 2), 3) if y == 0 else None
                uvb, zb = ml.project(cam, ml.pts(b))
                layouts.append(dict(a_x=ax, B=bname, cell=cell, feasible=True, A=a, B_obj=b, push_world=[1, 0, 0],
                                    push_dir_2d=[round(v, 3) for v in u], in_image=True, gap_3d_m=ml.gap_3d(a, b),
                                    same_depth_gap_m=x_gap, k2_reach_m=round(ml.poke_reach_m(cam, a), 3),
                                    B_depth_vs_A_m=round(float(np.mean(zb) - np.mean(ml.project(cam, ml.pts(a))[1])), 2),
                                    contour_dist_px=round(contour_dist(sa, ml.silhouette(cam, b)), 2), target_contour_px=target,
                                    **rel))
    cam_info = dict(source=f"exact, from {ex['source']}", C=[round(v, 3) for v in ex["C"]], yaw_deg=ex["yaw_deg"],
                    pitch_deg=ex["pitch_deg"], f_px=round(ex["f_px"], 2))
    sizes = {k: dict(shape=ex[k]["shape"], size=ex[k]["size"]) for k in ("domino", "vase")}
    (args.out / "layouts.json").write_text(json.dumps(dict(scene=ml.SCENE, round=2, camera=cam_info, sizes=sizes,
                                                           k2_poke_px_832=round(ml.K2_PX, 1), layouts=layouts), indent=1))
    L = ["| A x | B | cell | feasible | B x | B depth m | contour distance px | gap along push px | B covered by A | same-depth gap m (2-cell push m) | 3D distance to A's path m |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for l in layouts:
        if not l["feasible"]:
            L.append(f"| {l['a_x']} | {l['B']} | {l['cell']} | no | | | | | | | |")
            continue
        sd = "—" if l["same_depth_gap_m"] is None else f"{l['same_depth_gap_m']} ({l['k2_reach_m']})"
        L.append(f"| {l['a_x']} | {l['B']} | {l['cell']} | yes | {l['B_obj']['loc'][0]} | {l['B_obj']['loc'][1]} | {l['contour_dist_px']} | "
                 f"{l['gap_px']} | {l['overlap_frac_of_B']} | {sd} | {l['gap_3d_m']} |")
    (args.out / "layouts_table.md").write_text("\n".join(L) + "\n")
    n_ok = sum(l["feasible"] for l in layouts)
    print(f"{n_ok}/{len(layouts)} feasible")
    print("\n".join(L))


if __name__ == "__main__":
    main()
