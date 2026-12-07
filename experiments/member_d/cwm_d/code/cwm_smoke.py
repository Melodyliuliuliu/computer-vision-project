#!/usr/bin/env python
"""
CWM smoke test for the D task of the 10/29 plan
("get CWM running, build displacement prompts, evaluate motion in unprompted regions; run small-scale control experiments").

Pipeline
  1. Load the official cwm_dynamics ViT-B/8x8 3-frame CWM (neuroailab/cwm_dynamics @ c3a4d6a)
     from a local checkpoint, with torch.load(weights_only=True) + a numpy/argparse-only allowlist.
  2. Turn the Goal Force poke of a CausalCascade input (B's CSV: projectile_coordx/y,
     projectile_force_angle; y is measured from the bottom, angle CCW from +x) into a CWM
     displacement prompt: move the 8x8 patch under the poke k patches along the force direction.
     Zero-length moves on background patches act as static anchors.
  3. Predict the next frame (~150 ms later; the model was trained with a 150 ms gap),
     measure motion with torchvision RAFT, and summarise motion in *unprompted* regions per
     object (boxes from C's object_frames.csv at k=0) and on the background.

Controls: anchors only (no move), reversed direction, the same move on a background patch,
displacement sweep k = 1, 2, 3.

Run from cwm_d/:
  .venv/bin/python -I code/cwm_smoke.py --out results/1203/smoke
"""
import argparse
import csv
import json
import math
import os
import platform
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # cwm_d/
os.environ.setdefault("TORCH_HOME", str(ROOT / "weights" / "torch"))  # torchvision RAFT weights go here

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

GF_W, GF_H = 832, 480  # Goal Force frame size; B's 854x480 PNGs are resized (not cropped) to this
IMG = 224  # CWM input size
P = 8  # patch size
G = IMG // P  # 28x28 patch grid
CROP = 480  # square crop side in 832x480 space, centred on the poke (clamped to the frame)
TAU = 0.5  # px at 224 res: a pixel "moves" if RAFT flow magnitude exceeds this

SAFE_GLOBALS = [
    np.core.multiarray.scalar, np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType,
    np.dtypes.Int64DType, argparse.Namespace,
]


# --------------------------------------------------------------------------------------------
# Loading CWM without its import-time auto-installers
# --------------------------------------------------------------------------------------------
def install_external_stub(cwm_root: Path):
    """cwm_dynamics/external/__init__.py git-clones RAFT and CutLER, pip-installs pydensecrf and
    downloads DINO weights at import time. Replace the `external` package before anything imports
    it: RAFTInterface -> torchvision RAFT-large (same call signature as upstream);
    FlowSampleFilter -> the upstream class, compiled from upstream source without the RAFT imports."""
    import cwm.utils as cu

    class TorchvisionRAFT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
            self.model = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).eval()
            for p in self.model.parameters():
                p.requires_grad = False

        @staticmethod
        def prepare_inputs(x):
            if x.min() < 0:  # ImageNet-normalised input
                x = cu.imagenet_unnormalize(x)
            return x.clamp(0, 1) * 2 - 1  # torchvision RAFT expects [-1, 1]

        @torch.no_grad()
        def forward(self, x0, x1, return_magnitude=False):
            self.model.to(x0.device)
            flow = self.model(self.prepare_inputs(x0), self.prepare_inputs(x1), num_flow_updates=20)[-1]
            return (flow, flow.norm(dim=1)) if return_magnitude else flow

    src_path = cwm_root / "external" / "raft_interface.py"
    src = src_path.read_text()
    ns = {"torch": torch, "nn": torch.nn, "sample_embedding": cu.sample_embedding,
          "imagenet_unnormalize": cu.imagenet_unnormalize}
    exec(compile(src[src.index("class FlowSampleFilter"):], str(src_path), "exec"), ns)
    ext = types.ModuleType("external")
    ext.__path__ = []
    ri = types.ModuleType("external.raft_interface")
    ri.RAFTInterface, ri.FlowSampleFilter = TorchvisionRAFT, ns["FlowSampleFilter"]
    ext.raft_interface = ri
    sys.modules["external"], sys.modules["external.raft_interface"] = ext, ri
    return TorchvisionRAFT


def load_cwm(cwm_root: Path, weights: Path):
    sys.path.insert(0, str(cwm_root))
    raft_cls = install_external_stub(cwm_root)
    from cwm.model import model_pretrain
    import cwm.utils as cu

    model = model_pretrain.vitb_8x8patch_3frames()
    with torch.serialization.safe_globals(SAFE_GLOBALS):
        ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval().requires_grad_(False)
    train_args = {k: vars(ckpt["args"]).get(k) for k in
                  ("model", "mask_ratio", "context_frames", "target_frames", "sampling_rate",
                   "context_target_gap", "temporal_units", "input_size", "epochs")}
    return model, cu, raft_cls, train_args, int(ckpt.get("epoch", -1))


# --------------------------------------------------------------------------------------------
# Scene, prompt and region geometry
# --------------------------------------------------------------------------------------------
def load_scene(data_dir: Path, scene: str):
    img = Image.open(data_dir / "images" / f"{scene}.png").convert("RGB").resize((GF_W, GF_H), Image.BICUBIC)
    with open(data_dir / "csv" / f"{scene}.csv") as f:
        row = next(csv.DictReader(f))
    assert (int(row["width"]), int(row["height"])) == (GF_W, GF_H), row
    px = float(row["projectile_coordx"])
    py = GF_H - float(row["projectile_coordy"])  # CSV y is measured from the bottom
    th = math.radians(float(row["projectile_force_angle"]))
    direction = (math.cos(th), -math.sin(th))  # (dx, dy) in image coords, y down
    return img, (px, py), direction, row


def load_boxes(labels_csv: Path, scene: str):
    """C's object_frames.csv: normalised, y-down boxes per object; take k == 0."""
    boxes = []
    with open(labels_csv) as f:
        for r in csv.DictReader(f):
            if r["gen_id"] == scene and int(float(r["k"])) == 0:
                cx, cy, w, h = (float(r[c]) for c in ("box_cx", "box_cy", "box_w", "box_h"))
                boxes.append(dict(object=r["object"], participant=r["participant"],
                                  is_trigger=r["is_trigger"] == "True",
                                  box832=[(cx - w / 2) * GF_W, (cy - h / 2) * GF_H,
                                          (cx + w / 2) * GF_W, (cy + h / 2) * GF_H]))
    return boxes


def crop_geometry(px):
    x0 = int(round(min(max(px - CROP / 2, 0), GF_W - CROP)))
    return x0, IMG / CROP


def to224(x, y, x0, s):
    return (x - x0) * s, y * s


def patch_of(x, y):
    return int(min(max(y // P, 0), G - 1)), int(min(max(x // P, 0), G - 1))  # (row, col)


def box_to_patch_mask(b224, dilate=0):
    m = np.zeros((G, G), bool)
    r0, c0 = int(max(b224[1] // P - dilate, 0)), int(max(b224[0] // P - dilate, 0))
    r1, c1 = int(min(b224[3] // P + dilate, G - 1)), int(min(b224[2] // P + dilate, G - 1))
    if r1 >= r0 and c1 >= c0:
        m[r0:r1 + 1, c0:c1 + 1] = True
    return m


def choose_anchors(obj_patch_mask, avoid, n=4):
    cands = [(1, 1), (1, G - 2), (G - 2, 1), (G - 2, G - 2), (1, G // 2), (G - 2, G // 2),
             (G // 2, 1), (G // 2, G - 2), (3, 3), (3, G - 4), (G - 4, 3), (G - 4, G - 4)]
    out = []
    for rc in cands:
        if obj_patch_mask[rc] or any(abs(rc[0] - a[0]) + abs(rc[1] - a[1]) < 6 for a in avoid):
            continue
        out.append(rc)
        if len(out) == n:
            break
    return out


def choose_background_patch(obj_patch_mask, src, step, anchors):
    best, best_score = None, -1
    for r in range(2, G - 2):
        for c in range(2, G - 2):
            tr, tc = r + step[0], c + step[1]
            if not (0 <= tr < G and 0 <= tc < G) or obj_patch_mask[r, c] or obj_patch_mask[tr, tc]:
                continue
            if any(abs(r - a[0]) + abs(c - a[1]) < 4 for a in anchors):
                continue
            if abs(r - src[0]) + abs(c - src[1]) < 6:
                continue
            score = -abs(r - src[0])  # prefer the poke's row band (same depth / lighting)
            if score > best_score:
                best, best_score = (r, c), score
    return best


def move_rows(moves):
    """CWM's get_intervention_outcome reads rows as [row1, col1, row2, col2] in pixels
    (despite the x1,y1,x2,y2 naming); use patch centres so int() lands on the intended patch."""
    return torch.tensor([[r1 * P + P / 2, c1 * P + P / 2, r2 * P + P / 2, c2 * P + P / 2]
                         for (r1, c1), (r2, c2) in moves], dtype=torch.float32)


# --------------------------------------------------------------------------------------------
# Inference and metrics
# --------------------------------------------------------------------------------------------
def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def predict(model, xn, moves, dev):
    pred = model.get_intervention_outcome(xn.clone().to(dev), move_rows(moves).to(dev))  # writes into x
    return pred.clamp(0, 1)


def region_stats(flow, diff, mask, d):
    m = torch.from_numpy(mask).to(flow.device)
    if m.sum() == 0:
        return None
    mag = flow.norm(dim=0)
    mv = (mag > TAU) & m
    cos = None
    if mv.sum() > 0:
        u = flow[:, mv] / mag[mv]
        cos = float((u[0] * d[0] + u[1] * d[1]).mean())
    return dict(n_px=int(m.sum()), mean_flow=float(mag[m].mean()), p95_flow=float(mag[m].quantile(0.95)),
                frac_moving=float(mv.sum() / m.sum()), mean_cos_with_poke=cos,
                mean_abs_diff=float(diff[:, m].abs().mean()))


def run_scene(scene, args, model, cu, raft, dev, out_dir):
    img832, (px, py), d, row = load_scene(args.data, scene)
    boxes = load_boxes(args.labels, scene)
    x0, s = crop_geometry(px)
    crop = img832.crop((x0, 0, x0 + CROP, GF_H)).resize((IMG, IMG), Image.BICUBIC)
    pxc, pyc = to224(px, py, x0, s)
    src = patch_of(pxc, pyc)

    obj_px = np.zeros((IMG, IMG), bool)
    obj_patch = np.zeros((G, G), bool)
    for b in boxes:
        bx0, by0 = to224(b["box832"][0], b["box832"][1], x0, s)
        bx1, by1 = to224(b["box832"][2], b["box832"][3], x0, s)
        full = max((bx1 - bx0) * (by1 - by0), 1e-6)
        cx0, cy0, cx1, cy1 = max(bx0, 0), max(by0, 0), min(bx1, IMG), min(by1, IMG)
        b["box224"] = [bx0, by0, bx1, by1]
        b["frac_in_crop"] = max(cx1 - cx0, 0) * max(cy1 - cy0, 0) / full
        b["dist_to_poke_px224"] = float(math.hypot((bx0 + bx1) / 2 - pxc, (by0 + by1) / 2 - pyc))
        if b["frac_in_crop"] > 0:
            obj_px[int(max(cy0, 0)):int(math.ceil(cy1)), int(max(cx0, 0)):int(math.ceil(cx1))] = True
            obj_patch |= box_to_patch_mask([cx0, cy0, cx1, cy1], dilate=1)

    def step_for(k, sign=1):
        return (int(round(sign * k * d[1])), int(round(sign * k * d[0])))  # (drow, dcol)

    def poke(k, sign=1):
        st = step_for(k, sign)
        return (src, (min(max(src[0] + st[0], 0), G - 1), min(max(src[1] + st[1], 0), G - 1)))

    tgt2 = poke(2)[1]
    anchors = choose_anchors(obj_patch, avoid=[src, tgt2])
    anchor_moves = [(a, a) for a in anchors]
    bg_src = choose_background_patch(obj_patch, src, step_for(2), anchors)
    conds = {
        "anchors_only": anchor_moves,
        "poke_k1": [poke(1)] + anchor_moves,
        "poke_k2": [poke(2)] + anchor_moves,
        "poke_k3": [poke(3)] + anchor_moves,
        "poke_k2_reversed": [poke(2, -1)] + anchor_moves,
    }
    if bg_src is not None:
        st = step_for(2)
        conds["background_k2"] = [(bg_src, (bg_src[0] + st[0], bg_src[1] + st[1]))] + anchor_moves

    x01 = torch.from_numpy(np.asarray(crop).copy()).permute(2, 0, 1).float() / 255.0  # [3,224,224]
    xn = cu.imagenet_normalize(x01[None, :, None].repeat(1, 1, 3, 1, 1))  # static 3-frame clip
    x01_dev = x01[None].to(dev)

    res = dict(scene=scene, poke_832=[px, py], force_angle_deg=float(row["projectile_force_angle"]),
               force_dir_img=list(d), crop_x0=x0, poke_224=[pxc, pyc], src_patch=list(src),
               anchors=[list(a) for a in anchors], background_src_patch=list(bg_src) if bg_src else None,
               objects=[{k: v for k, v in b.items()} for b in boxes], conditions={})
    preds = {}
    for name, moves in conds.items():
        pred = predict(model, xn, moves, dev)
        flow = raft(x01_dev, pred)[0]  # [2,224,224], input -> prediction
        diff = (pred - x01_dev)[0]
        prompted = np.zeros((IMG, IMG), bool)
        for (a, b) in moves:
            for (r, c) in (a, b):
                prompted[r * P:(r + 1) * P, c * P:(c + 1) * P] = True
        per_obj = {}
        for b in boxes:
            if b["frac_in_crop"] < 0.5:
                continue
            m = np.zeros((IMG, IMG), bool)
            bx0, by0, bx1, by1 = b["box224"]
            m[int(max(by0, 0)):int(math.ceil(min(by1, IMG))), int(max(bx0, 0)):int(math.ceil(min(bx1, IMG)))] = True
            per_obj[b["object"]] = region_stats(flow, diff, m & ~prompted, d)
        res["conditions"][name] = dict(
            moves=[[list(a), list(b)] for a, b in moves],
            background=region_stats(flow, diff, ~obj_px & ~prompted, d),
            objects=per_obj,
        )
        preds[name] = (pred[0].permute(1, 2, 0).cpu().numpy(), flow.cpu().numpy(), diff.cpu().numpy())
        Image.fromarray((preds[name][0] * 255).round().astype(np.uint8)).save(out_dir / f"{scene}__{name}__pred.png")
    crop.save(out_dir / f"{scene}__input224.png")

    # determinism: repeat the main condition
    again = predict(model, xn, conds["poke_k2"], dev)[0].permute(1, 2, 0).cpu().numpy()
    res["determinism_max_abs_diff"] = float(np.abs(again - preds["poke_k2"][0]).max())

    plot_scene(scene, np.asarray(crop), boxes, conds, preds, out_dir)
    return res, xn, conds


def plot_scene(scene, crop_np, boxes, conds, preds, out_dir):
    names = [n for n in ("anchors_only", "poke_k2", "poke_k2_reversed", "background_k2", "poke_k1", "poke_k3") if n in conds]
    fig, axes = plt.subplots(len(names), 4, figsize=(13, 3.2 * len(names)))
    vmax = max(np.linalg.norm(preds[n][1], axis=0).max() for n in names)
    for i, n in enumerate(names):
        pred, flow, diff = preds[n]
        ax = axes[i, 0]
        ax.imshow(crop_np)
        for (a, b) in conds[n]:
            ya, xa, yb, xb = a[0] * P + P / 2, a[1] * P + P / 2, b[0] * P + P / 2, b[1] * P + P / 2
            if a == b:
                ax.add_patch(Rectangle((a[1] * P, a[0] * P), P, P, fill=False, ec="cyan", lw=1.5))
            else:
                ax.add_patch(Rectangle((a[1] * P, a[0] * P), P, P, fill=False, ec="lime", lw=1.5))
                ax.annotate("", xy=(xb, yb), xytext=(xa, ya), arrowprops=dict(arrowstyle="->", color="lime", lw=2))
        ax.set_ylabel(n, fontsize=10)
        axes[i, 1].imshow(pred)
        axes[i, 2].imshow(np.clip(np.abs(diff).mean(0) * 4, 0, 1), cmap="gray")
        im = axes[i, 3].imshow(np.linalg.norm(flow, axis=0), cmap="magma", vmin=0, vmax=vmax)
        for b in boxes:
            if b.get("frac_in_crop", 0) > 0:
                bx0, by0, bx1, by1 = b["box224"]
                axes[i, 3].add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False,
                                               ec="orange" if b["is_trigger"] else "white", lw=0.8))
        for ax in axes[i]:
            ax.set_xticks([]); ax.set_yticks([])
    for j, t in enumerate(["input + prompt (lime = move, cyan = anchor)", "CWM prediction (+150 ms)",
                           "|prediction - input| x4", "RAFT flow magnitude (px), boxes = objects"]):
        axes[0, j].set_title(t, fontsize=9)
    fig.colorbar(im, ax=axes[:, 3].tolist(), shrink=0.6)
    fig.suptitle(scene, fontsize=11)
    fig.savefig(out_dir / f"{scene}__panel.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def time_forward(model, xn, moves, dev, n):
    predict(model, xn, moves, dev); sync(dev)
    t = time.perf_counter()
    for _ in range(n):
        predict(model, xn, moves, dev)
    sync(dev)
    return (time.perf_counter() - t) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwm-root", type=Path, default=ROOT / "third_party" / "cwm_dynamics")
    ap.add_argument("--weights", type=Path, default=ROOT / "weights" / "stanford_neuroai_models" / "cwm" / "3frame_cwm_8x8.pth")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "causalcascade_inputs_main")
    ap.add_argument("--labels", type=Path, default=ROOT / "data" / "causalcascade_inputs_main" / "object_frames_c.csv")
    ap.add_argument("--scenes", nargs="+", default=["straight_domino_line__factual", "ball_drop_stack_collapse__factual",
                                                     "simple_platform_collapse__factual", "l_turn_domino_obstacle_course__factual"])
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(0)

    t0 = time.perf_counter()
    model, cu, raft_cls, train_args, epoch = load_cwm(args.cwm_root, args.weights)
    model.to(dev)
    raft = raft_cls().to(dev)
    load_s = time.perf_counter() - t0

    report = dict(
        env=dict(python=platform.python_version(), torch=torch.__version__, device=str(dev),
                 machine=platform.machine(), cwm_commit="c3a4d6a08b5e540cdf3ff610749ca17c18438ad7",
                 weights=str(args.weights.relative_to(ROOT)), checkpoint_epoch=epoch, train_args=train_args,
                 load_seconds=load_s, tau_px=TAU, crop_side_832=CROP),
        scenes=[],
    )
    last = None
    for scene in args.scenes:
        res, xn, conds = run_scene(scene, args, model, cu, raft, dev, args.out)
        report["scenes"].append(res)
        last = (xn, conds["poke_k2"])
        print(f"[done] {scene}", flush=True)

    xn, moves = last
    timing = {f"cwm_forward_{dev.type}_s": time_forward(model, xn, moves, dev, 5)}
    if dev.type != "cpu":
        model_cpu = model.to("cpu")
        timing["cwm_forward_cpu_s"] = time_forward(model_cpu, xn, moves, torch.device("cpu"), 2)
        model.to(dev)
    x = torch.rand(1, 3, IMG, IMG, device=dev)
    raft(x, x); sync(dev)
    t = time.perf_counter()
    for _ in range(3):
        raft(x, x)
    sync(dev)
    timing[f"raft_{dev.type}_s"] = (time.perf_counter() - t) / 3
    report["timing"] = timing
    with open(args.out / "smoke_report.json", "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print(json.dumps(timing, indent=1))


if __name__ == "__main__":
    main()
