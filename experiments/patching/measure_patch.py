"""
Measure what patching did: does the last domino fall, and how much of the gap between the
failing generation and the ground truth does a patch close?

Per video (baseline, patched, and the GT video itself), per chain object, from
probing/make_labels.labels_for (frame-difference "moved" rule and Farneback flow inside
the object's first-frame box):
  mean_log_speed   mean log(1+speed) over latent frames 1-20
  moves, onset_k   whether / when (latent frame) the object starts moving
plus, against the GT video, inside the end domino's box over the last --tail pixel frames:
  end_pix_err      mean |frame - GT frame| / 255 (grayscale, 416x240)

Recovery (per patched run, against the baseline of the SAME seed):
  R_speed = (m - m_base) / (m_gt - m_base),   m = end domino mean_log_speed
  R_pix   = (e_base - e) / e_base,            e = end_pix_err
0 = no change from the failing baseline, 1 = as in the GT video. Two metrics because
either can mislead alone (flow picks up any change in the box, including artefacts;
pixel error rewards copying GT appearance). Side effects: the change of the upstream
dominoes' mean_log_speed vs baseline and vs GT.

Usage:
    python experiments/patching/measure_patch.py --out-dir /root/autodl-tmp/patch --baseline
        -> which seeds fail (end domino does not move), baseline_summary.csv
    python experiments/patching/measure_patch.py --out-dir /root/autodl-tmp/patch
        -> patch_summary.csv (one row per patched run) and printed tables
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "probing"))
from common import GF_EXP, load_jobs  # noqa: E402
import make_labels as ml  # noqa: E402
from regions import chain_order  # noqa: E402

GT_DIR = HERE / "gt_videos"


def object_table(job, video):
    rows, _, n = ml.labels_for(job, video)
    df = pd.DataFrame(rows)
    df["log_speed"] = np.log1p(df["speed"])
    out = {}
    for obj, sub in df.groupby("object", sort=False):
        out[obj] = {"mean_log_speed": float(sub[sub.k >= 1].log_speed.mean()),
                    "moves": bool(sub.will_move.iloc[0]), "onset_k": float(sub.onset_k.iloc[0])}
    return out, n


def box_err(video, gt_gray, box, tail):
    g = ml.read_video(video).astype(np.float32)
    n = min(len(g), len(gt_gray))
    b = ml.box_px(box)
    X0, X1, Y0, Y1 = b
    sl = slice(n - tail, n)
    return float(np.abs(g[sl, Y0:Y1, X0:X1] - gt_gray[sl, Y0:Y1, X0:X1]).mean() / 255.0)


def measure_video(job, video, chain, end, gt_gray, tail):
    objs, _ = object_table(job, video)
    rec = {}
    for o in chain:
        if o in objs:
            rec[f"{o}__log_speed"] = objs[o]["mean_log_speed"]
            rec[f"{o}__moves"] = objs[o]["moves"]
            rec[f"{o}__onset_k"] = objs[o]["onset_k"]
    rec["end_log_speed"] = objs[end]["mean_log_speed"]
    rec["end_moves"] = objs[end]["moves"]
    rec["end_onset_k"] = objs[end]["onset_k"]
    ups = [o for o in chain if o != end and o in objs]
    rec["upstream_log_speed"] = float(np.mean([objs[o]["mean_log_speed"] for o in ups]))
    rec["end_pix_err"] = box_err(video, gt_gray, job["boxes"][end], tail) if gt_gray is not None else np.nan
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--inputs-dir", type=Path, default=GF_EXP / "rerender" / "inputs_P1")
    ap.add_argument("--gt-video", type=Path, default=None)
    ap.add_argument("--baseline", action="store_true", help="only summarise the baseline runs")
    ap.add_argument("--tail", type=int, default=20, help="last N pixel frames for end_pix_err")
    a = ap.parse_args()

    logs = [json.loads(p.read_text()) for p in sorted((a.out_dir / "logs").glob("*.json")) if p.name != "check_gt.json"]
    if not logs:
        raise SystemExit(f"no logs in {a.out_dir}/logs")
    jobs = {j["gen_id"]: j for j in load_jobs(a.inputs_dir)}
    gen_id = logs[0]["gen_id"]
    job = jobs[gen_id]
    end = next((l["regions"]["end"] for l in logs if l.get("regions")), None)
    chain = chain_order(job["boxes"])
    end = end or chain[-1]

    gt_path = a.gt_video or GT_DIR / f"{gen_id.removesuffix('__rr')}.mp4"
    gt_gray, gt_rec = None, None
    if Path(gt_path).exists():
        gt_gray = ml.read_video(gt_path).astype(np.float32)
        gt_rec = measure_video(job, gt_path, chain, end, gt_gray, a.tail)
        print(f"GT video {Path(gt_path).name}: end {end} moves={gt_rec['end_moves']} "
              f"log_speed {gt_rec['end_log_speed']:.3f}, upstream log_speed {gt_rec['upstream_log_speed']:.3f}")
    else:
        print(f"GT video not found ({gt_path}): R_speed and end_pix_err need it")

    def video_of(l):
        v = Path(l["video"])
        return v if v.exists() else a.out_dir / "videos" / v.name

    base = {}
    for l in logs:
        if l["kind"] == "baseline" and video_of(l).exists():
            base[l["seed"]] = measure_video(job, video_of(l), chain, end, gt_gray, a.tail)
    if base:
        bdf = pd.DataFrame([{"seed": s, **r} for s, r in sorted(base.items())])
        bdf.to_csv(a.out_dir / "baseline_summary.csv", index=False)
        print(f"\nbaseline ({end} = end domino; failing seed = end does not move):")
        cols = ["seed", "end_moves", "end_onset_k", "end_log_speed", "upstream_log_speed", "end_pix_err"]
        print(bdf[cols].round(3).to_string(index=False))
        fail = bdf[~bdf.end_moves].seed.tolist()
        print(f"failing seeds: {fail}")
    if a.baseline:
        return

    rows = []
    for l in logs:
        if l["kind"] != "patch":
            continue
        v = video_of(l)
        if not v.exists():
            print(f"skip {l['stem']}: video not found")
            continue
        r = measure_video(job, v, chain, end, gt_gray, a.tail)
        c = l["condition"]
        row = {"stem": l["stem"], "seed": l["seed"], "spec": c["spec"], "source": c["source"],
               "layers": c["layers_spec"], "steps": c["steps_spec"], "region": c["region"], **r}
        b = base.get(l["seed"])
        if b is not None:
            row["baseline_end_moves"] = b["end_moves"]
            row["d_end_log_speed"] = r["end_log_speed"] - b["end_log_speed"]
            row["d_upstream_log_speed"] = r["upstream_log_speed"] - b["upstream_log_speed"]
            if gt_rec is not None:
                gap = gt_rec["end_log_speed"] - b["end_log_speed"]
                row["R_speed"] = row["d_end_log_speed"] / gap if abs(gap) > 1e-6 else np.nan
                row["R_pix"] = (b["end_pix_err"] - r["end_pix_err"]) / b["end_pix_err"] if b["end_pix_err"] > 0 else np.nan
                row["upstream_vs_gt"] = r["upstream_log_speed"] - gt_rec["upstream_log_speed"]
        rows.append(row)
    if not rows:
        raise SystemExit("no patched runs with videos")
    df = pd.DataFrame(rows)
    out = a.out_dir / "patch_summary.csv"
    df.to_csv(out, index=False)

    pd.set_option("display.width", 220)
    show = [c for c in ["seed", "spec", "end_moves", "end_onset_k", "R_speed", "R_pix",
                        "d_upstream_log_speed", "upstream_vs_gt"] if c in df]
    print("\nper run:")
    print(df[show].round(3).to_string(index=False))
    if "R_speed" in df:
        agg = (df.groupby("spec", sort=False)
               .agg(n=("seed", "size"), end_falls=("end_moves", "mean"), R_speed=("R_speed", "mean"),
                    R_speed_sd=("R_speed", "std"), R_pix=("R_pix", "mean"), d_upstream=("d_upstream_log_speed", "mean")))
        print("\nmean over seeds:")
        print(agg.round(3).to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
