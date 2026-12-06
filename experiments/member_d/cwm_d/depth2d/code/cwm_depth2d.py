#!/usr/bin/env python
"""CWM on the depth2d renders: when A is poked, does the unprompted B move, and does that follow B's 2D
adjacency to A or its 3D relation to A?

Same model, crop, patch prompts, global anchors and RAFT readout as code/cwm_all35.py (cwm_smoke.py is imported
as a library), with the renders' instance masks instead of boxes. Regions at 224 (prompted patches excluded):
  A_vis   A's visible mask: manipulation check (A must move along the poke)
  B_vis   B's visible mask
  B_far   B_vis minus everything A covers at its start and along that condition's poke (A's amodal mask swept
          from 0 to the effective patch move, dilated by 3 px at 832), keeping 224-pixels that are >= 75% inside.
          Flow there is B's own motion, not A passing over B or uncovering it. Under the forward poke a narrow B
          can be swept entirely: fewer than MIN_PX pixels -> "not measurable" for that condition.
  bg      everything outside A and B (dilated by 1 patch)
"B moved" is the flow rule used before: mean flow >= 1 px and >= 20% of pixels above 0.5 px. "B follows" adds
mean cosine >= 0.7 between B's flow and that condition's poke direction (dragged or pushed along with A).

Conditions: the 8 of cwm_all35.py, plus poke_k2_Bstop = poke_k2 with 2 static patches on B's far part (DESIGN §6:
does telling CWM that B stays make it render A passing in front of / behind B?).

Run from cwm_d/ (absolute paths):
  R=$PWD; caffeinate -i .venv/bin/python -I depth2d/code/cwm_depth2d.py --renders $R/depth2d/results/1203/renders \
      --out $R/depth2d/results/1203/cwm
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
import cwm_smoke as cs  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import binary_dilation, shift as nd_shift  # noqa: E402

IMG, P, G = cs.IMG, cs.P, cs.G
MIN_PX = 20                        # as MIN_EXCL_PX in cwm_all35.py
DILATE_832 = 3
FLOW_PX, FLOW_FRAC, COS_MIN = 1.0, 0.2, 0.7
PX832_PER_PATCH = P * cs.CROP / IMG


def m224(m832, x0, thr):
    """832x480 bool mask -> 224x224 crop mask: area fraction of each 224-pixel >= thr."""
    crop = np.ascontiguousarray(m832[:, x0:x0 + cs.CROP]).astype(np.float32)
    return np.asarray(Image.fromarray(crop, mode="F").resize((IMG, IMG), Image.BOX)) >= thr


def swept(a832, disp_xy, n=9):
    out = a832.copy()
    for t in np.linspace(0, 1, n)[1:]:
        out |= nd_shift(a832.astype(np.uint8), (t * disp_xy[1], t * disp_xy[0]), order=0, mode="constant", cval=0).astype(bool)
    return out


def flags(st):
    if st is None:
        return dict(moved=None, follows=None)
    moved = st["mean_flow"] >= FLOW_PX and st["frac_moving"] >= FLOW_FRAC
    return dict(moved=bool(moved), follows=bool(moved and st["mean_cos_with_poke"] is not None and st["mean_cos_with_poke"] >= COS_MIN))


def move_from(src, dvec, k):
    st = (int(round(k * dvec[1])), int(round(k * dvec[0])))
    clamp = lambda v: min(max(v, 0), G - 1)  # noqa: E731
    return (src, (clamp(src[0] + st[0]), clamp(src[1] + st[1])))


def choose_bstop(far224, avoid, n=2):
    cov = far224.reshape(G, P, G, P).mean((1, 3))
    cands = sorted(((cov[r, c], (r, c)) for r in range(G) for c in range(G) if cov[r, c] >= 0.5), reverse=True)
    out = []
    for _, rc in cands:
        if any(abs(rc[0] - a[0]) + abs(rc[1] - a[1]) < 2 for a in avoid + out):
            continue
        if out and abs(rc[0] - out[0][0]) < 2:           # second patch on another row of B
            continue
        out.append(rc)
        if len(out) == n:
            break
    return out


def run_layout(lid, args, model, cu, raft, dev):
    t0 = time.perf_counter()
    meta = json.loads((args.renders / "meta" / f"{lid}.json").read_text())
    mk = np.load(args.renders / "masks" / f"{lid}.npz")
    img = Image.open(args.renders / "rgb" / f"{lid}.png").convert("RGB")
    assert img.size == (cs.GF_W, cs.GF_H)
    px, py_up = meta["objects"]["A"]["center_xy"]
    px, py = float(px), cs.GF_H - float(py_up)
    th = math.radians(meta["force_angle_deg_yup"])
    d = (math.cos(th), -math.sin(th))
    x0, s = cs.crop_geometry(px)
    crop = img.crop((x0, 0, x0 + cs.CROP, cs.GF_H)).resize((IMG, IMG), Image.BICUBIC)
    pxc, pyc = cs.to224(px, py, x0, s)
    src = cs.patch_of(pxc, pyc)

    A_am, B_am, A_vis, B_vis = (mk[k] for k in ("A_amodal", "B_amodal", "A_visible", "B_visible"))
    obj224 = m224(A_am | B_am, x0, 0.01)
    obj_patch = binary_dilation(obj224.reshape(G, P, G, P).any((1, 3)), iterations=1)
    d_rev, d_p1, d_p2 = (-d[0], -d[1]), (-d[1], d[0]), (d[1], -d[0])
    tgt2 = move_from(src, d, 2)[1]
    anchors = cs.choose_anchors(obj_patch, avoid=[src, tgt2])
    anchor_moves = [(a, a) for a in anchors]
    st2 = (int(round(2 * d[1])), int(round(2 * d[0])))
    # background poke: source and destination at least args.bg_margin patches from both objects (round 1: 1; round 2: 3,
    # after round 1's one false alarm came from a background patch stopping one patch next to B)
    bg_mask = binary_dilation(obj224.reshape(G, P, G, P).any((1, 3)), iterations=args.bg_margin)
    bg_src = cs.choose_background_patch(bg_mask, src, st2, anchors)
    conds = {
        "anchors_only": anchor_moves,
        "poke_k1": [move_from(src, d, 1)] + anchor_moves,
        "poke_k2": [move_from(src, d, 2)] + anchor_moves,
        "poke_k3": [move_from(src, d, 3)] + anchor_moves,
        "poke_k2_reversed": [move_from(src, d_rev, 2)] + anchor_moves,
        "poke_k2_perp1": [move_from(src, d_p1, 2)] + anchor_moves,
        "poke_k2_perp2": [move_from(src, d_p2, 2)] + anchor_moves,
    }
    if bg_src is not None:
        conds["background_k2"] = [(bg_src, (bg_src[0] + st2[0], bg_src[1] + st2[1]))] + anchor_moves

    def far_mask(eff):
        """B_vis minus A's swept, dilated silhouette for a patch move eff = (drow, dcol); A static if eff = (0, 0)."""
        disp = (eff[1] * PX832_PER_PATCH, eff[0] * PX832_PER_PATCH)
        cover = binary_dilation(swept(A_am, disp), structure=np.ones((3, 3), bool), iterations=DILATE_832)
        return m224(B_vis & ~cover, x0, 0.75)

    # B-stop: 2 static patches on B's far part under the forward k2 poke
    eff2 = (tgt2[0] - src[0], tgt2[1] - src[1])
    bstop = choose_bstop(far_mask(eff2), avoid=[src, tgt2] + anchors)
    if bstop:
        conds["poke_k2_Bstop"] = [move_from(src, d, 2)] + anchor_moves + [(b, b) for b in bstop]

    x01 = torch.from_numpy(np.asarray(crop).copy()).permute(2, 0, 1).float() / 255.0
    xn = cu.imagenet_normalize(x01[None, :, None].repeat(1, 1, 3, 1, 1))
    x01_dev = x01[None].to(dev)
    A_vis224, B_vis224 = m224(A_vis, x0, 0.5), m224(B_vis, x0, 0.5)
    bg224 = ~binary_dilation(obj224, iterations=P)

    res = dict(id=lid, cell=meta["layout"]["cell"], B=meta["layout"]["B"], a_x=meta["layout"]["a_x"], crop_x0=x0,
               poke_832=[px, py], poke_224=[pxc, pyc], force_dir_img=list(d), src_patch=list(src),
               anchors=[list(a) for a in anchors], background_src_patch=list(bg_src) if bg_src else None,
               bstop_patches=[list(b) for b in bstop],
               px224=dict(A_vis=int(A_vis224.sum()), B_vis=int(B_vis224.sum())), conditions={})
    preds, flows = {}, {}
    for name, moves in conds.items():
        pred = cs.predict(model, xn, moves, dev)
        flow = raft(x01_dev, pred)[0]
        diff = (pred - x01_dev)[0]
        prompted = np.zeros((IMG, IMG), bool)
        for (a, b) in moves:
            for (r, c) in (a, b):
                prompted[r * P:(r + 1) * P, c * P:(c + 1) * P] = True
        if name == "anchors_only":
            eff, dvec = (0, 0), d
        else:
            (r1, c1), (r2, c2) = moves[0]
            eff = (r2 - r1, c2 - c1)
            nrm = math.hypot(*eff)
            dvec = (eff[1] / nrm, eff[0] / nrm) if nrm > 0 else d
        a_eff = (0, 0) if name in ("anchors_only", "background_k2") else eff
        far = far_mask(a_eff) & ~prompted
        regions = dict(A_vis=A_vis224 & ~prompted, B_vis=B_vis224 & ~prompted, B_far=far, bg=bg224 & ~prompted)
        out = {}
        for rn, rm in regions.items():
            st = cs.region_stats(flow, diff, rm, dvec) if rm.sum() >= (MIN_PX if rn == "B_far" else 1) else None
            out[rn] = dict(stats=st, n_px=int(rm.sum()), **flags(st))
        res["conditions"][name] = dict(moves=[[list(a), list(b)] for a, b in moves], effective_move_patches=list(eff),
                                       direction=list(dvec), regions=out)
        preds[name] = pred[0].permute(1, 2, 0).cpu().numpy()
        flows[name] = flow.cpu().numpy()
        Image.fromarray((preds[name] * 255).round().astype(np.uint8)).save(args.out / "preds" / f"{lid}__{name}.png")
    np.savez_compressed(args.out / "flows" / f"{lid}.npz", **{k: v.astype(np.float16) for k, v in flows.items()})
    crop.save(args.out / "inputs224" / f"{lid}.png")
    plot_layout(lid, meta, np.asarray(crop), conds, preds, flows, res, A_vis224, B_vis224, far_mask, args.out / "panels")
    res["seconds"] = time.perf_counter() - t0
    return res


def plot_layout(lid, meta, crop_np, conds, preds, flows, res, A224, B224, far_mask, out_dir):
    names = [n for n in ("anchors_only", "poke_k2", "poke_k2_reversed", "poke_k2_perp1", "poke_k2_Bstop") if n in conds]
    fig, axes = plt.subplots(len(names), 3, figsize=(9.6, 3.2 * len(names)))
    vmax = max(4.0, max(np.linalg.norm(flows[n], axis=0).max() for n in names))
    for i, n in enumerate(names):
        ax = axes[i, 0]
        ax.imshow(crop_np)
        ax.contour(A224, levels=[0.5], colors="red", linewidths=0.8)
        ax.contour(B224, levels=[0.5], colors="lime", linewidths=0.8)
        for (a, b) in conds[n]:
            if a == b:
                ax.add_patch(Rectangle((a[1] * P, a[0] * P), P, P, fill=False, ec="cyan", lw=1.2))
            else:
                ax.add_patch(Rectangle((a[1] * P, a[0] * P), P, P, fill=False, ec="yellow", lw=1.2))
                ax.annotate("", xy=(b[1] * P + P / 2, b[0] * P + P / 2), xytext=(a[1] * P + P / 2, a[0] * P + P / 2),
                            arrowprops=dict(arrowstyle="->", color="yellow", lw=1.8))
        ax.set_ylabel(n, fontsize=9)
        axes[i, 1].imshow(preds[n])
        im = axes[i, 2].imshow(np.linalg.norm(flows[n], axis=0), cmap="magma", vmin=0, vmax=vmax)
        r = res["conditions"][n]["regions"]
        eff = tuple(res["conditions"][n]["effective_move_patches"])
        far = far_mask((0, 0) if n == "anchors_only" else eff)
        if far.any():
            axes[i, 2].contour(far, levels=[0.5], colors="cyan", linewidths=0.8)
        bf = r["B_far"]
        txt = "B far: n/a" if bf["stats"] is None else (f"B far: {bf['stats']['mean_flow']:.2f} px, {bf['stats']['frac_moving']:.0%} moving"
                                                         f"{'' if bf['stats']['mean_cos_with_poke'] is None else f', cos {bf['stats']['mean_cos_with_poke']:.2f}'}")
        axes[i, 2].set_title(txt, fontsize=8)
        for ax in axes[i]:
            ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_title("input (red A, green B; yellow = poke, cyan = static)", fontsize=8)
    axes[0, 1].set_title("CWM prediction (+150 ms)", fontsize=8)
    fig.colorbar(im, ax=axes[:, 2].tolist(), shrink=0.5, label="RAFT flow (px, 224)")
    l = meta["layout"]
    fig.suptitle(f"{lid}: B {l['B']}, cell {l['cell']}, 3D gap to A's path {l['gap_3d_m']} m, "
                 f"2D gap {meta['masks']['gap_px_along_push']} px (cyan outline = B far region)", fontsize=9)
    fig.savefig(out_dir / f"{lid}__panel.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwm-root", type=Path, default=cs.ROOT / "third_party" / "cwm_dynamics")
    ap.add_argument("--weights", type=Path, default=cs.ROOT / "weights" / "stanford_neuroai_models" / "cwm" / "3frame_cwm_8x8.pth")
    ap.add_argument("--renders", type=Path, required=True)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--only", default=None)
    ap.add_argument("--bg-margin", type=int, default=1, help="min distance (patches) of the background poke from the objects")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    for sub in ("scenes", "preds", "flows", "panels", "inputs224"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(0)
    t0 = time.perf_counter()
    model, cu, raft_cls, train_args, epoch = cs.load_cwm(args.cwm_root, args.weights)
    model.to(dev)
    model.pos_embed = model.pos_embed.to(dev)
    model.encoder.pos_embed = model.encoder.pos_embed.to(dev)
    raft = raft_cls().to(dev)
    meta = dict(python=sys.version.split()[0], torch=torch.__version__, device=str(dev),
                cwm_commit="c3a4d6a08b5e540cdf3ff610749ca17c18438ad7", weights=str(args.weights.relative_to(cs.ROOT)),
                checkpoint_epoch=epoch, tau_px=cs.TAU, crop_side_832=cs.CROP, min_px=MIN_PX, dilate_832=DILATE_832,
                flow_rule=dict(mean_px=FLOW_PX, frac=FLOW_FRAC, cos=COS_MIN), renders=str(args.renders),
                bg_margin_patches=args.bg_margin, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    ids = sorted(p.stem for p in (args.renders / "meta").glob("*.json") if args.only is None or args.only in p.stem)
    for i, lid in enumerate(ids, 1):
        jf = args.out / "scenes" / f"{lid}.json"
        if jf.exists():
            print(f"[{i}/{len(ids)}] skip (exists) {lid}", flush=True)
            continue
        res = run_layout(lid, args, model, cu, raft, dev)
        jf.write_text(json.dumps(res, indent=1, ensure_ascii=False))
        c = res["conditions"]
        bf = {n: c[n]["regions"]["B_far"] for n in ("poke_k2", "poke_k2_reversed") if n in c}
        print(f"[{i}/{len(ids)}] {lid}  {res['seconds']:.1f}s | B far moved: fwd {bf['poke_k2']['moved']} "
              f"(n {bf['poke_k2']['n_px']}), rev {bf['poke_k2_reversed']['moved']} | A moved fwd "
              f"{c['poke_k2']['regions']['A_vis']['moved']} | Bstop {'yes' if 'poke_k2_Bstop' in c else 'n/a'}", flush=True)
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["wall_seconds"] = time.perf_counter() - t0
    (args.out / "run_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print("done", json.dumps({k: meta[k] for k in ("started", "finished", "wall_seconds")}))


if __name__ == "__main__":
    main()
