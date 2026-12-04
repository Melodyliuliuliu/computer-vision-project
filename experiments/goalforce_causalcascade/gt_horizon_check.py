"""
Does the reference cascade fit inside Goal Force's 81-frame window?

Goal Force generates 81 frames (trained on 81 consecutive frames of 24 fps video,
i.e. ~3.4 s of physical time). CausalCascade references are 100-120 frames at 24 fps,
and eval_cf.py scores the generated clip against the FULL reference. Any reference
motion after frame 81 is therefore impossible for the model to produce.

This script measures that, using only the reference videos:

1. Per object onset and settle frames in every reference video (same box/threshold
   logic as object_timing.py). Objects whose onset is >= the horizon are "late";
   objects that start before it but are still moving at it are flagged separately.
2. Ceiling score: feed the reference itself, truncated to the first 81 frames, as the
   "generated" video to the same Effect/Preserve IoU code. A perfect 81-frame model
   could score at most this. A re-encoded but untruncated copy is scored too, as a
   control for video re-encoding noise (should be ~1.0).

Usage (from the repo root):
    python experiments/goalforce_causalcascade/gt_horizon_check.py
Outputs: results/horizon/{onsets.csv, late_objects.csv, ceiling_per_pair.csv,
                          ceiling_scene_macro.csv}
"""
import argparse, json, statistics, sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "third_party"))
from object_timing import curves, MOVE_THR  # noqa: E402
from cf_effect_metrics import MotionConfig, MotionMapCache, score_pair  # noqa: E402
from eval_cf import PRIMARY  # noqa: E402

SETTLE_EPS = 0.01   # per-frame change in box-change fraction that still counts as motion


def write_copy(src: Path, dst: Path, max_frames: int | None):
    """Re-encode src to dst, keeping fps/size, optionally keeping only the first frames."""
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = 0
    while max_frames is None or n < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        out.write(f)
        n += 1
    cap.release()
    out.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc-root", type=Path, default=HERE.parents[1] / "CausalCascade")
    ap.add_argument("--manifest", type=Path, default=HERE / "inputs" / "manifest.csv")
    ap.add_argument("--horizon", type=int, default=81)
    ap.add_argument("--out-dir", type=Path, default=HERE / "results" / "horizon")
    args = ap.parse_args()
    H = args.horizon
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(args.manifest)
    boxes = json.loads((HERE / "inputs" / "object_boxes.json").read_text())

    # ---- 1. onset frames per reference video -------------------------------------
    videos = {}   # rel path -> (boxes, participant map, label)
    for _, m in man.iterrows():
        sc = boxes["scenes"][m.scene_id]
        videos.setdefault(m.factual_reference_video,
                          (sc["factual"], sc["participant"], f"{m.scene_id} base"))
        videos.setdefault(m.counterfactual_reference_video,
                          (boxes["pairs"][m.pair_id], sc["participant"], m.pair_id))

    rows = []
    for rel, (bx, part, label) in videos.items():
        path = args.cc_root / rel
        c, fps = curves(path, bx)
        nf = len(next(iter(c.values())))
        for o, y in c.items():
            hit = np.nonzero(y >= MOVE_THR)[0]
            onset = int(hit[0]) if hit.size else None
            # settle frame: last frame where the box is still changing (motion ended)
            act = np.nonzero(np.abs(np.diff(y)) > SETTLE_EPS)[0]
            settle = int(act[-1] + 1) if (onset is not None and act.size) else None
            rows.append({"video": rel, "label": label, "object": o,
                         "role": part.get(o, "bystander"), "n_frames": nf, "fps": fps,
                         "onset_frame": onset,
                         "onset_s": None if onset is None else round(onset / fps, 3),
                         "settle_frame": settle,
                         "late": onset is not None and onset >= H,
                         "still_moving_at_horizon": settle is not None and settle > H})
    on = pd.DataFrame(rows)
    on.to_csv(out / "onsets.csv", index=False)
    late = on[on.late]
    late.to_csv(out / "late_objects.csv", index=False)

    print(f"reference fps: {sorted(on.fps.round(2).unique())}, "
          f"frames: {sorted(on.n_frames.unique())}, horizon = {H} frames "
          f"({H / on.fps.iloc[0]:.2f} s)\n")
    for label, g in on.groupby("label", sort=False):
        moved = g.dropna(subset=["onset_frame"])
        last = int(moved.onset_frame.max()) if len(moved) else None
        st = int(moved.settle_frame.max()) if moved.settle_frame.notna().any() else None
        flag = "  <-- motion starts after horizon" if g.late.any() else ""
        print(f"{label}: last onset = {last}, last settle = {st}{flag}")
        for _, r in g[g.late | g.still_moving_at_horizon].iterrows():
            what = "starts after" if r.late else "still moving at"
            print(f"      {r.object} ({r.role}) {what} horizon: onset {r.onset_frame}, "
                  f"settle {r.settle_frame}")

    # ---- 2. ceiling scores -------------------------------------------------------
    cache = MotionMapCache(out / "cache", MotionConfig())
    tdir = out / "videos"
    per = []
    for _, m in man.iterrows():
        rf, rc = args.cc_root / m.factual_reference_video, args.cc_root / m.counterfactual_reference_video
        res = {"pair_id": m.pair_id, "scene_id": m.scene_id, "edit_type": m.edit_type}
        for tag, mf in [("reencode_full", None), (f"trunc{H}", H)]:
            cf_ = tdir / tag / m.factual_reference_video
            cc_ = tdir / tag / m.counterfactual_reference_video
            write_copy(rf, cf_, mf)
            write_copy(rc, cc_, mf)
            s = score_pair(cache.get(rf), cache.get(rc), cache.get(cf_), cache.get(cc_))
            for k in PRIMARY:
                res[f"{tag}:{k}"] = s[k]
        per.append(res)
    per = pd.DataFrame(per)
    per.to_csv(out / "ceiling_per_pair.csv", index=False)

    cols = [c for c in per.columns if ":" in c]
    macro = (per.groupby(["edit_type", "scene_id"])[cols].mean()
             .groupby("edit_type").mean())
    macro.loc["ALL"] = per.groupby("scene_id")[cols].mean().mean()
    macro.T.round(3).to_csv(out / "ceiling_scene_macro.csv")
    pd.set_option("display.width", 200)
    print("\nCeiling (reference scored against itself), scene-macro:")
    print(macro.T.round(3).to_string())
    print("\nLowest truncated-ceiling pairs (spatial effect IoU):")
    k = f"trunc{H}:cf_spatial_effect_iou"
    print(per.sort_values(k)[["pair_id", k]].head(8).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
