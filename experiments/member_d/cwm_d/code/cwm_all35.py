#!/usr/bin/env python
"""
Full pass of the CWM displacement-prompt protocol over all 35 CausalCascade inputs in B's repo
(10/29 plan, D task: "build displacement prompts, evaluate motion in unprompted regions; run small-scale control experiments").

Same model, prompt construction and RAFT readout as code/cwm_smoke.py (imported as a library;
that file is left unchanged because it produced results/1203/smoke). Additions:
  * exclusive object regions: each object's box minus every other object's box, so overlapping
    axis-aligned boxes do not leak motion between objects (full-box stats are kept as well);
  * perpendicular pokes (both sides) next to forward / reversed ones, to separate direction-specific
    "push" propagation from direction-agnostic grouping;
  * cosine is measured against the *effective* patch move of each condition;
  * one JSON per scene (resumable) + run metadata; positional embeddings are moved to the device.

Run from cwm_d/:
  caffeinate -i .venv/bin/python -I code/cwm_all35.py --out results/1203/all35
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cwm_smoke as cs  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

IMG, P, G = cs.IMG, cs.P, cs.G
MIN_EXCL_PX = 20


def clampg(v):
    return min(max(v, 0), G - 1)


def move_from(src, dvec, k):
    st = (int(round(k * dvec[1])), int(round(k * dvec[0])))  # (drow, dcol)
    return (src, (clampg(src[0] + st[0]), clampg(src[1] + st[1])))


def run_scene(scene, args, model, cu, raft, dev, out_dir):
    t_scene = time.perf_counter()
    img832, (px, py), d, row = cs.load_scene(args.data, scene)
    file_md5 = hashlib.md5((args.data / "images" / f"{scene}.png").read_bytes()).hexdigest()
    boxes = cs.load_boxes(args.labels, scene)
    x0, s = cs.crop_geometry(px)
    crop = img832.crop((x0, 0, x0 + cs.CROP, cs.GF_H)).resize((IMG, IMG), Image.BICUBIC)
    pxc, pyc = cs.to224(px, py, x0, s)
    src = cs.patch_of(pxc, pyc)

    obj_px = np.zeros((IMG, IMG), bool)
    obj_patch = np.zeros((G, G), bool)
    own, seen = {}, {}
    for b in boxes:
        k = b["object"]
        seen[k] = seen.get(k, 0) + 1
        b["key"] = k if seen[k] == 1 else f"{k}#{seen[k]}"
        bx0, by0 = cs.to224(b["box832"][0], b["box832"][1], x0, s)
        bx1, by1 = cs.to224(b["box832"][2], b["box832"][3], x0, s)
        full = max((bx1 - bx0) * (by1 - by0), 1e-6)
        cx0, cy0, cx1, cy1 = max(bx0, 0), max(by0, 0), min(bx1, IMG), min(by1, IMG)
        b["box224"] = [bx0, by0, bx1, by1]
        b["frac_in_crop"] = max(cx1 - cx0, 0) * max(cy1 - cy0, 0) / full
        b["dist_to_poke_px224"] = float(math.hypot((bx0 + bx1) / 2 - pxc, (by0 + by1) / 2 - pyc))
        m = np.zeros((IMG, IMG), bool)
        if b["frac_in_crop"] > 0:
            m[int(cy0):int(math.ceil(cy1)), int(cx0):int(math.ceil(cx1))] = True
            obj_px |= m
            obj_patch |= cs.box_to_patch_mask([cx0, cy0, cx1, cy1], dilate=1)
        own[b["key"]] = m
    excl = {}
    for key, m in own.items():
        others = np.zeros_like(m)
        for k2, m2 in own.items():
            if k2 != key:
                others |= m2
        excl[key] = m & ~others
        next(b for b in boxes if b["key"] == key)["excl_px"] = int(excl[key].sum())

    d_rev, d_p1, d_p2 = (-d[0], -d[1]), (-d[1], d[0]), (d[1], -d[0])
    tgt2 = move_from(src, d, 2)[1]
    anchors = cs.choose_anchors(obj_patch, avoid=[src, tgt2])
    anchor_moves = [(a, a) for a in anchors]
    st2 = (int(round(2 * d[1])), int(round(2 * d[0])))
    bg_src = cs.choose_background_patch(obj_patch, src, st2, anchors)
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

    x01 = torch.from_numpy(np.asarray(crop).copy()).permute(2, 0, 1).float() / 255.0
    xn = cu.imagenet_normalize(x01[None, :, None].repeat(1, 1, 3, 1, 1))
    x01_dev = x01[None].to(dev)

    res = dict(scene=scene, file_md5=file_md5, poke_832=[px, py], force_angle_deg=float(row["projectile_force_angle"]),
               force_dir_img=list(d), crop_x0=x0, poke_224=[pxc, pyc], src_patch=list(src),
               anchors=[list(a) for a in anchors], background_src_patch=list(bg_src) if bg_src else None,
               objects=[{k: v for k, v in b.items()} for b in boxes], conditions={})
    preds = {}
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
            n = math.hypot(*eff)
            dvec = (eff[1] / n, eff[0] / n) if n > 0 else d
        per_obj = {}
        for b in boxes:
            if b["frac_in_crop"] < 0.5:
                continue
            k = b["key"]
            ex = excl[k] & ~prompted
            per_obj[k] = dict(box=cs.region_stats(flow, diff, own[k] & ~prompted, dvec),
                              excl=cs.region_stats(flow, diff, ex, dvec) if ex.sum() >= MIN_EXCL_PX else None)
        res["conditions"][name] = dict(moves=[[list(a), list(b)] for a, b in moves], effective_move_patches=list(eff),
                                       background=cs.region_stats(flow, diff, ~obj_px & ~prompted, dvec),
                                       objects=per_obj)
        preds[name] = (pred[0].permute(1, 2, 0).cpu().numpy(), flow.cpu().numpy(), diff.cpu().numpy())
        Image.fromarray((preds[name][0] * 255).round().astype(np.uint8)).save(out_dir / "preds" / f"{scene}__{name}.png")
    crop.save(out_dir / "inputs224" / f"{scene}.png")
    cs.plot_scene(scene, np.asarray(crop), boxes, conds, preds, out_dir / "panels")
    res["seconds"] = time.perf_counter() - t_scene
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwm-root", type=Path, default=cs.ROOT / "third_party" / "cwm_dynamics")
    ap.add_argument("--weights", type=Path, default=cs.ROOT / "weights" / "stanford_neuroai_models" / "cwm" / "3frame_cwm_8x8.pth")
    ap.add_argument("--data", type=Path, default=cs.ROOT / "data" / "causalcascade_inputs_main")
    ap.add_argument("--labels", type=Path, default=cs.ROOT / "data" / "causalcascade_inputs_main" / "object_frames_c.csv")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    for sub in ("scenes", "preds", "panels", "inputs224"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(0)

    t0 = time.perf_counter()
    model, cu, raft_cls, train_args, epoch = cs.load_cwm(args.cwm_root, args.weights)
    model.to(dev)
    model.pos_embed = model.pos_embed.to(dev)  # plain tensors, not buffers: .to() skips them
    model.encoder.pos_embed = model.encoder.pos_embed.to(dev)
    raft = raft_cls().to(dev)
    meta = dict(python=sys.version.split()[0], torch=torch.__version__, device=str(dev),
                cwm_commit="c3a4d6a08b5e540cdf3ff610749ca17c18438ad7", weights=str(args.weights.relative_to(cs.ROOT)),
                checkpoint_epoch=epoch, train_args=train_args, load_seconds=time.perf_counter() - t0,
                tau_px=cs.TAU, crop_side_832=cs.CROP, min_excl_px=MIN_EXCL_PX,
                data=str(args.data.relative_to(cs.ROOT)), labels=str(args.labels.relative_to(cs.ROOT)),
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    scenes = sorted(p.stem for p in (args.data / "images").glob("*.png"))
    for i, scene in enumerate(scenes, 1):
        jf = args.out / "scenes" / f"{scene}.json"
        if jf.exists():
            print(f"[{i}/{len(scenes)}] skip (exists) {scene}", flush=True)
            continue
        res = run_scene(scene, args, model, cu, raft, dev, args.out)
        jf.write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(f"[{i}/{len(scenes)}] {scene}  {res['seconds']:.1f}s", flush=True)
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["wall_seconds"] = time.perf_counter() - t0
    (args.out / "run_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print("done", json.dumps({k: meta[k] for k in ("started", "finished", "wall_seconds")}))


if __name__ == "__main__":
    main()
