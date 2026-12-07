"""Layouts for the 2D-adjacency vs 3D-contact experiment, in CausalCascade's straight_domino_line room.

Object A (pushed): an upright domino on the floor, pushed along +x (the direction the straight
chain falls). Object B (probe): a domino (same category as A) or a vase (different category).
Cells hold B's 2D relation to A (in the 832x480 image) as fixed as possible while changing the
3D relation, or the reverse:

  Main cells, 2D gap along the push direction matched at 0 px (silhouettes just touch):
    S0  same depth as A, a few cm ahead (inside the reach of a k=2 poke) -> physics: B is hit at once
    B15 / B40  B 1.5 / 4.0 m behind A                                    -> physics: B never moves
    F15 / F25  B 1.5 / 2.5 m in front of A                               -> physics: B never moves
  Secondary cells:
    T0   same depth, touching A in 3D (positive control; 2D overlap varies with the view)
    O40  B 4.0 m behind, A's silhouette covers 30% of B (the overlap seen in CausalCascade)
    CH   same depth, 1.2 m ahead (A falls onto it later; the long-horizon test for Goal Force)
    FAR  B 4.0 m behind, 100 px on the other side of A (outside A's 2D path)

Camera: pinhole fitted to the rerendered frames' 2D/3D correspondences (fit_camera()).
Object sizes: fitted to the projected boxes in objects_2d.json (fit_sizes()).
With --camera-exact (JSON from dump_camera.py), the camera and the object meshes are instead read from the
.blend itself (v2; the fitted camera traded camera height against object size). --compare re-measures an
earlier layouts.json under this camera.
Everything here is geometry only; rendering is done by depth2d/code/render_layouts.py (bpy).

Usage (from cwm_d):
  python -I depth2d/code/make_layouts.py --out depth2d/results/MMDD                 # v1, fitted camera
  python -I depth2d/code/make_layouts.py --camera-exact depth2d/results/1203/layouts_v2/camera_exact.json \
      --compare depth2d/results/1203/layouts.json --out depth2d/results/1203/layouts_v2               # v2, exact camera
"""
import argparse, json, math
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
W, H = 832, 480
SCENE = "straight_domino_line"
K2_PX = 16 * 480 / 224          # CWM poke of 2 patches (16 px at 224) in 832x480 pixels
SHAPE_VERTS = {}                # shape -> exact local mesh vertices (filled by --camera-exact)


# ---------------------------------------------------------------- camera
def rot(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    fwd = np.array([sy * cp, cy * cp, -sp])
    right = np.array([cy, -sy, 0.0])
    down = -np.cross(right, fwd)
    return np.stack([cr * right + sr * down, -sr * right + cr * down, fwd])


def project(cam, X):
    Xc = (np.atleast_2d(X) - cam["C"]) @ cam["R"].T
    return np.stack([W / 2 + cam["f"] * Xc[:, 0] / Xc[:, 2], H / 2 + cam["f"] * Xc[:, 1] / Xc[:, 2]], 1), Xc[:, 2]


def fit_camera(frames):
    X, U = [], []
    for fr in frames:
        for n, o in fr["objects"].items():
            if n.startswith(("Domino", "Vase")) or "Sphere" in n:
                X.append(o["location"]); U.append([o["center_xy"][0], H - o["center_xy"][1]])
    X, idx = np.unique(np.array(X, float), axis=0, return_index=True)
    U = np.array(U, float)[idx]

    def res(p):
        cam = dict(C=p[:3], R=rot(*p[3:6]), f=p[6])
        return (project(cam, X)[0] - U).ravel()
    r = least_squares(res, np.array([0, -12, 6, 0, 0.3, 0, 800.0]))
    p = r.x
    cam = dict(C=p[:3], R=rot(*p[3:6]), f=p[6])
    e = np.abs(project(cam, X)[0] - U)
    return cam, dict(C=p[:3].round(3).tolist(), yaw_deg=round(math.degrees(p[3]), 2), pitch_deg=round(math.degrees(p[4]), 2),
                     roll_deg=round(math.degrees(p[5]), 2), f_px=round(p[6], 1),
                     hfov_deg=round(math.degrees(2 * math.atan(W / 2 / p[6])), 2),
                     n_points=len(X), resid_mean_px=round(float(e.mean()), 3), resid_max_px=round(float(e.max()), 3))


# ---------------------------------------------------------------- shapes
def box_pts(c, size):
    sx, sy, sz = np.asarray(size) / 2
    return np.array([[c[0] + a * sx, c[1] + b * sy, c[2] + d * sz] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)])


def cyl_pts(c, size, n=48):
    r, h = size[0] / 2, size[2]
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)], 1)
    return np.concatenate([np.c_[ring, np.full(n, c[2] - h / 2)], np.c_[ring, np.full(n, c[2] + h / 2)]])


def pts(obj):
    if obj["shape"] in SHAPE_VERTS:
        return SHAPE_VERTS[obj["shape"]] + np.asarray(obj["loc"])
    return box_pts(obj["loc"], obj["size"]) if obj["shape"] == "box" else cyl_pts(obj["loc"], obj["size"])


def silhouette(cam, obj):
    uv, _ = project(cam, pts(obj))
    return cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)


def bbox_bottom_origin(cam, obj):
    uv, _ = project(cam, pts(obj))
    return [uv[:, 0].min(), H - uv[:, 1].max(), uv[:, 0].max(), H - uv[:, 1].min()]


def fit_sizes(cam, frame):
    """Fit domino (box) and vase (cylinder) sizes to the projected boxes of one rerendered frame."""
    out = {}
    for kind, shape, prefix, x0 in (("domino", "box", "Domino", [0.2, 0.9, 1.8]), ("vase", "cyl", "Vase", [0.6, 0.6, 1.5])):
        objs = [o for n, o in frame["objects"].items() if n.startswith(prefix)]

        def res(s):
            r = []
            for o in objs:
                size = s if shape == "box" else [s[0], s[0], s[2]]
                b = bbox_bottom_origin(cam, dict(shape=shape, loc=o["location"], size=size))
                r += list(np.array(b) - np.array(o["bbox_xyxy"]))
            return r
        s = least_squares(res, np.array(x0), bounds=([0.02, 0.02, 0.2], [3, 3, 4])).x
        size = s.tolist() if shape == "box" else [s[0], s[0], s[2]]
        err = np.abs(np.array(res(s))).mean()
        out[kind] = dict(shape=shape, size=[round(v, 3) for v in size], bbox_resid_mean_px=round(float(err), 2), n=len(objs))
    return out


# ---------------------------------------------------------------- 2D relations
def mask(poly):
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, np.round(poly).astype(np.int32), 1)
    return m.astype(bool)


def push_dir_2d(cam, a):
    p0, _ = project(cam, np.array(a["loc"]))
    p1, _ = project(cam, np.array(a["loc"]) + np.array([0.1, 0, 0]))
    u = (p1 - p0)[0]
    return u / np.linalg.norm(u)


def relation_2d(cam, a, b, u):
    """2D gap along the push direction u (negative = overlap), band overlap and how much of B a
    k=2 CWM poke of A would sweep over."""
    sa, sb = silhouette(cam, a), silhouette(cam, b)
    ma, mb = mask(sa), mask(sb)
    if mb.sum() == 0:
        return None
    perp = np.array([-u[1], u[0]])
    pa, pb = sa @ u, sb @ u
    gap = float(pb.min() - pa.max())
    qa, qb = sa @ perp, sb @ perp
    band = max(0.0, min(qa.max(), qb.max()) - max(qa.min(), qb.min())) / (qb.max() - qb.min())
    shift = np.round(K2_PX * u).astype(int)
    swept = ma.copy()
    for t in np.linspace(0, 1, 9):
        swept |= np.roll(np.roll(ma, int(round(t * shift[1])), 0), int(round(t * shift[0])), 1)
    hit = float((swept & mb).sum() / mb.sum())
    overlap = float((ma & mb).sum() / mb.sum())
    width_b = float(pb.max() - pb.min())
    return dict(gap_px=round(gap, 1), band_overlap=round(band, 2), overlap_frac_of_B=round(overlap, 2),
                k2_sweep_frac_of_B=round(hit, 2), B_width_px=round(width_b, 1))


def gap_3d(a, b):
    """Closest distance between A's 3D path (A swept 2 m along +x, the reach of a falling domino) and B, in the floor plane."""
    ax0, ax1 = a["loc"][0] - a["size"][0] / 2, a["loc"][0] + a["size"][0] / 2 + 2.0
    ay0, ay1 = a["loc"][1] - a["size"][1] / 2, a["loc"][1] + a["size"][1] / 2
    bx0, bx1 = b["loc"][0] - b["size"][0] / 2, b["loc"][0] + b["size"][0] / 2
    by0, by1 = b["loc"][1] - b["size"][1] / 2, b["loc"][1] + b["size"][1] / 2
    dx = max(0.0, max(ax0, bx0) - min(ax1, bx1))
    dy = max(0.0, max(ay0, by0) - min(ay1, by1))
    return round(math.hypot(dx, dy), 3)


def poke_reach_m(cam, a):
    """How far (m, along +x at A's depth) a k=2 CWM poke moves A."""
    p0, _ = project(cam, np.array(a["loc"]))
    p1, _ = project(cam, np.array(a["loc"]) + np.array([1.0, 0, 0]))
    return K2_PX / float(np.linalg.norm(p1 - p0))


def back_gap(cam, a, b, u):
    """2D gap on the side opposite the push (A's trailing edge minus B's leading edge), px."""
    sa, sb = silhouette(cam, a), silhouette(cam, b)
    return float((sa @ u).min() - (sb @ u).max())


def solve_x(cam, a, b_template, y, u, target_gap=None, target_overlap=None, target_back_gap=None, lo=None, hi=None):
    """Find B's x (at depth y, B fully in the image) giving the requested 2D gap (px), overlap fraction of B,
    or gap on the far side of A. Scans [lo, hi] and bisects the first sign change."""
    def f(x):
        b = dict(b_template, loc=[x, y, b_template["size"][2] / 2])
        uv, _ = project(cam, pts(b))
        if not ((uv[:, 0] >= 0).all() and (uv[:, 0] < W).all() and (uv[:, 1] >= 0).all() and (uv[:, 1] < H).all()):
            return None
        if target_back_gap is not None:
            return back_gap(cam, a, b, u) - target_back_gap
        r = relation_2d(cam, a, b, u)
        if r is None:
            return None
        if target_gap is not None:
            return r["gap_px"] - target_gap
        return target_overlap - r["overlap_frac_of_B"]
    lo = a["loc"][0] - 6 if lo is None else lo
    hi = a["loc"][0] + 6 if hi is None else hi
    xs = np.linspace(lo, hi, 241)
    vals = [f(x) for x in xs]
    i = [j for j in range(len(xs) - 1) if vals[j] is not None and vals[j + 1] is not None and np.sign(vals[j]) != np.sign(vals[j + 1])]
    if not i:
        return None
    i = [i[0]]
    x0, x1 = xs[i[0]], xs[i[0] + 1]
    for _ in range(30):
        xm = (x0 + x1) / 2
        fm = f(xm)
        if fm is None:
            break
        if np.sign(fm) == np.sign(f(x0)):
            x0 = xm
        else:
            x1 = xm
    return (x0 + x1) / 2


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects2d", type=Path, default=ROOT / "data" / "objects_2d_rerender.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--a-x", type=float, nargs="+", default=[-3.0, -1.0, 1.0])
    ap.add_argument("--camera-exact", type=Path, default=None, help="JSON from dump_camera.py (camera + meshes from the .blend)")
    ap.add_argument("--compare", type=Path, default=None, help="earlier layouts.json to re-measure under this camera")
    a_args = ap.parse_args()
    a_args.out.mkdir(parents=True, exist_ok=True)
    if a_args.camera_exact is None:
        d = json.loads(a_args.objects2d.read_text())
        frames = [v for k, v in d.items() if k.startswith(SCENE)]
        cam, cam_info = fit_camera(frames)
        sizes = fit_sizes(cam, d[f"{SCENE}__factual"])
    else:
        ex = json.loads(a_args.camera_exact.read_text())
        cam = dict(C=np.array(ex["C"]), R=np.array(ex["R"]), f=ex["f_px"])
        cam_info = dict(source=f"exact, from {ex['source']}", C=[round(v, 3) for v in ex["C"]], yaw_deg=ex["yaw_deg"],
                        pitch_deg=ex["pitch_deg"], roll_deg=ex["roll_deg"], f_px=round(ex["f_px"], 2), hfov_deg=ex["hfov_deg"],
                        check_vs_blender_max_px=round(ex["check_vs_blender_max_px"], 4))
        sizes = {}
        for kind in ("domino", "vase"):
            SHAPE_VERTS[ex[kind]["shape"]] = np.array(ex[kind]["verts"])
            sizes[kind] = dict(shape=ex[kind]["shape"], size=ex[kind]["size"], source="mesh vertices from the .blend",
                               n_verts=len(ex[kind]["verts"]))
    dom = dict(shape="box", size=sizes["domino"]["size"])
    vase = dict(shape="cyl", size=sizes["vase"]["size"])
    layouts = []
    for ax in a_args.a_x:
        a = dict(dom, loc=[ax, 0.0, dom["size"][2] / 2])
        u = push_dir_2d(cam, a)
        for bname, bt in (("domino", dom), ("vase", vase)):
            half_a, half_b = a["size"][0] / 2, bt["size"][0] / 2
            near = ax + half_a + half_b                       # B's x when touching A in 3D
            cells = [("S0", 0.0, dict(gap=0.0, lo=near, hi=near + 1.0)),
                     ("B15", 1.5, dict(gap=0.0)), ("B40", 4.0, dict(gap=0.0)),
                     ("F15", -1.5, dict(gap=0.0)), ("F25", -2.5, dict(gap=0.0)),
                     ("T0", 0.0, dict(x=near + 0.01)),
                     ("O40", 4.0, dict(overlap=0.30)),
                     ("CH", 0.0, dict(x=ax + 1.2)),
                     ("FAR", 4.0, dict(back=100.0))]
            for cell, dy, spec in cells:
                if "x" in spec:
                    x = spec["x"]
                elif "back" in spec:
                    x = solve_x(cam, a, bt, dy, u, target_back_gap=spec["back"], lo=ax - 8, hi=ax)
                elif "overlap" in spec:
                    xt = solve_x(cam, a, bt, dy, u, target_gap=0.0)
                    x = None if xt is None else solve_x(cam, a, bt, dy, u, target_overlap=spec["overlap"], lo=xt - 2.0, hi=xt)
                else:
                    x = solve_x(cam, a, bt, dy, u, target_gap=spec["gap"], lo=spec.get("lo"), hi=spec.get("hi"))
                if x is None:
                    layouts.append(dict(a_x=ax, B=bname, cell=cell, feasible=False))
                    continue
                b = dict(bt, loc=[round(x, 3), dy, bt["size"][2] / 2])
                uvb, zb = project(cam, pts(b))
                in_img = bool((uvb[:, 0] >= 0).all() and (uvb[:, 0] < W).all() and (uvb[:, 1] >= 0).all() and (uvb[:, 1] < H).all())
                rel = relation_2d(cam, a, b, u)
                x_gap = round(b["loc"][0] - b["size"][0] / 2 - (a["loc"][0] + a["size"][0] / 2), 3) if dy == 0 else None
                layouts.append(dict(a_x=ax, B=bname, cell=cell, feasible=True, A=a, B_obj=b, push_world=[1, 0, 0],
                                    push_dir_2d=[round(v, 3) for v in u], in_image=in_img, gap_3d_m=gap_3d(a, b),
                                    same_depth_gap_m=x_gap, k2_reach_m=round(poke_reach_m(cam, a), 3),
                                    B_depth_vs_A_m=round(float(np.mean(zb) - np.mean(project(cam, pts(a))[1])), 2), **rel))
    if a_args.compare is not None:                      # earlier B positions, re-measured under this camera and these meshes
        old = {(l["a_x"], l["B"], l["cell"]): l for l in json.loads(a_args.compare.read_text())["layouts"] if l["feasible"]}
        for l in layouts:
            o = old.get((l["a_x"], l["B"], l["cell"]))
            if not l["feasible"] or o is None:
                continue
            bt = dom if l["B"] == "domino" else vase
            a_old = dict(dom, loc=[l["a_x"], 0.0, dom["size"][2] / 2])
            b_old = dict(bt, loc=[o["B_obj"]["loc"][0], o["B_obj"]["loc"][1], bt["size"][2] / 2])
            r = relation_2d(cam, a_old, b_old, push_dir_2d(cam, a_old))
            l["earlier_B_x"] = o["B_obj"]["loc"][0]
            l["earlier_gap_px_here"] = None if r is None else r["gap_px"]
            l["earlier_overlap_here"] = None if r is None else r["overlap_frac_of_B"]
    out = dict(scene=SCENE, camera=cam_info, sizes=sizes, k2_poke_px_832=round(K2_PX, 1), layouts=layouts)
    (a_args.out / "layouts.json").write_text(json.dumps(out, indent=1))

    # table
    cmp = a_args.compare is not None
    L = ["| A x | B | Condition | Feasible | B x | 3D distance to A's path m | Gap at same depth m (2-cell push displacement m) | 2D gap px | Vertical overlap | B covered by A | 2-cell push sweeps B | B width px | In frame |"
         + (" Old layout B x | Old layout 2D gap px under this camera (B covered by A) |" if cmp else ""),
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|" + ("---|---|" if cmp else "")]
    for l in layouts:
        if not l["feasible"]:
            L.append(f"| {l['a_x']} | {l['B']} | {l['cell']} | no | | | | | | | | | |" + (" | |" if cmp else ""))
            continue
        sd = "—" if l["same_depth_gap_m"] is None else f"{l['same_depth_gap_m']} ({l['k2_reach_m']})"
        L.append(f"| {l['a_x']} | {l['B']} | {l['cell']} | yes | {l['B_obj']['loc'][0]} | {l['gap_3d_m']} | {sd} | {l['gap_px']} | {l['band_overlap']} | "
                 f"{l['overlap_frac_of_B']} | {l['k2_sweep_frac_of_B']} | {l['B_width_px']} | {l['in_image']} |"
                 + (f" {l.get('earlier_B_x')} | {l.get('earlier_gap_px_here')} ({l.get('earlier_overlap_here')}) |" if cmp else ""))
    (a_args.out / "layouts_table.md").write_text(
        f"Camera: {json.dumps(cam_info, ensure_ascii=False)}\n\nSizes: {json.dumps(sizes, ensure_ascii=False)}\n\n" + "\n".join(L) + "\n")
    print("\n".join(L[:2] + L[2:]))
    print(cam_info); print(sizes)

    # preview: painter's algorithm, far to near, one panel per cell for the first A position
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    first = [l for l in layouts if l["a_x"] == a_args.a_x[0] and l["feasible"]]
    fig, axs = plt.subplots(3, 6, figsize=(21, 7.4))
    for axp, l in zip(axs.ravel(), first):
        axp.set_xlim(0, W); axp.set_ylim(H, 0); axp.set_aspect("equal"); axp.set_xticks([]); axp.set_yticks([])
        for gx in np.arange(-10, 11, 1.0):                       # floor grid, 1 m
            p, z = project(cam, np.array([[gx, -6, 0], [gx, 12, 0]]))
            axp.plot(p[:, 0], p[:, 1], color="0.85", lw=0.5)
        for gy in np.arange(-6, 13, 1.0):
            p, z = project(cam, np.array([[-10, gy, 0], [10, gy, 0]]))
            axp.plot(p[:, 0], p[:, 1], color="0.85", lw=0.5)
        objs = [("A", l["A"], "#d1495b"), ("B", l["B_obj"], "#30638e" if l["B"] == "domino" else "#edae49")]
        objs.sort(key=lambda t: -np.mean(project(cam, pts(t[1]))[1]))
        for name, o, col in objs:
            s = silhouette(cam, o)
            axp.fill(s[:, 0], s[:, 1], color=col, ec="k", lw=0.6)
        pa, _ = project(cam, np.array(l["A"]["loc"]))
        u = np.array(l["push_dir_2d"])
        axp.annotate("", xy=pa[0] + 60 * u, xytext=pa[0], arrowprops=dict(arrowstyle="->", color="k", lw=1.2))
        axp.set_title(f"{l['B']} | {l['cell']}\n3D gap {l['gap_3d_m']} m, 2D gap {l['gap_px']} px, sweep {l['k2_sweep_frac_of_B']}", fontsize=8)
    for axp in axs.ravel()[len(first):]:
        axp.axis("off")
    cam_txt = f"fitted, resid {cam_info['resid_mean_px']} px" if "resid_mean_px" in cam_info else "exact, from the .blend"
    fig.suptitle(f"{SCENE} camera ({cam_txt}). A = red domino pushed along +x; "
                 f"B = blue domino or yellow vase. Silhouettes only, drawn far-to-near.", fontsize=10)
    fig.tight_layout()
    fig.savefig(a_args.out / "layouts_preview.png", dpi=90)


if __name__ == "__main__":
    main()
