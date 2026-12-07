"""
Measure what steering did: per steered video, per object, how fast it moved and whether /
when it started moving, against the alpha = 0 run of the same generation and against the
physics ground truth.

Per object, from the generated video (make_labels.labels_for: Farneback flow and the
frame-difference "moved" rule inside the object's first-frame box):
  mean_log_speed   mean log(1+speed) over latent frames 1-20 (what the probe reads)
  peak_speed       max speed over latent frames (pixels per output frame)
  moves            the object moved at some point
  onset_k          first latent frame where it had moved (NaN if never)
  gt_moves         the object moves in the rebuilt physics scene (rerender/stability.json,
                   rebuilt_pushed); empty if the scene is not in that file
and, against the alpha = 0 video of the same generation (any direction):
  d_mean_log_speed, d_onset_k

Usage:
    python experiments/probing/measure_steer.py --log-dir /root/autodl-tmp/steer/logs
writes <log-dir>/steer_summary.csv and prints one table per generation.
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
from common import GF_EXP, load_jobs  # noqa: E402
import make_labels as ml  # noqa: E402


def gt_moved(gen_id):
    p = GF_EXP / "rerender" / "stability.json"
    if not p.exists():
        return None
    tag = gen_id.removesuffix("__rr")
    ref = json.loads(p.read_text()).get(tag)
    if ref is None:
        return None
    return {n for n, v in ref["rebuilt_pushed"].items() if v["moved"]}


def summarize(job, video):
    rows, _, _ = ml.labels_for(job, video)
    df = pd.DataFrame(rows)
    df["log_speed"] = np.log1p(df["speed"])
    out = []
    for obj, sub in df.groupby("object", sort=False):
        sub = sub.sort_values("k")
        out.append({"object": obj, "participant": sub.participant.iloc[0], "is_trigger": bool(sub.is_trigger.iloc[0]),
                    "mean_log_speed": float(sub[sub.k >= 1].log_speed.mean()),
                    "peak_speed": float(sub.speed.max()), "moves": bool(sub.will_move.iloc[0]),
                    "onset_k": float(sub.onset_k.iloc[0])})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", type=Path, required=True)
    ap.add_argument("--inputs-dir", type=Path, default=GF_EXP / "rerender" / "inputs_P1")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    jobs = {j["gen_id"]: j for j in load_jobs(a.inputs_dir)}
    rows = []
    for lp in sorted(a.log_dir.glob("*__steer_*.json")):
        log = json.loads(lp.read_text())
        video = Path(log["video"])
        if not video.exists():
            video = a.log_dir.parent / "videos" / video.name
        if not video.exists():
            print(f"skip {lp.name}: video not found")
            continue
        gt = gt_moved(log["gen_id"])
        c = log["condition"]
        for r in summarize(jobs[log["gen_id"]], video):
            rows.append({"gen_id": log["gen_id"], "stem": log["stem"], "direction": c["direction"],
                         "alpha": c["alpha"], "steered_object": c["object"],
                         "achieved_pred_shift": log.get("achieved_pred_shift_mean"), **r,
                         "gt_moves": (r["object"] in gt) if gt is not None else None})
    if not rows:
        raise SystemExit(f"no steering logs with videos in {a.log_dir}")
    df = pd.DataFrame(rows)

    base = (df[df.alpha == 0].groupby(["gen_id", "object"], as_index=False)[["mean_log_speed", "onset_k"]].first()
            .rename(columns={"mean_log_speed": "mean_log_speed_base", "onset_k": "onset_k_base"}))
    df = df.merge(base, on=["gen_id", "object"], how="left")
    df["d_mean_log_speed"] = df.mean_log_speed - df.mean_log_speed_base
    df["d_onset_k"] = df.onset_k - df.onset_k_base
    out = a.out or a.log_dir / "steer_summary.csv"
    df.to_csv(out, index=False)

    pd.set_option("display.width", 200)
    for g, sub in df.groupby("gen_id"):
        sub = sub.assign(cond=sub.direction + ":" + sub.alpha.map("{:g}".format) + "@" + sub.steered_object)
        print(f"\n=== {g}")
        print("mean log(1+speed), frames 1-20 (change vs alpha 0):")
        t = sub.pivot_table(index="object", columns="cond", values="mean_log_speed", aggfunc="first", sort=False)
        d = sub.pivot_table(index="object", columns="cond", values="d_mean_log_speed", aggfunc="first", sort=False)
        print((t.round(3).astype(str) + " (" + d.round(3).map("{:+.3f}".format) + ")").to_string())
        print("moves (onset latent frame); gt = moves in the physics ground truth:")
        m = sub.pivot_table(index="object", columns="cond", values="onset_k", aggfunc="first", sort=False)
        mv = m.map(lambda k: "-" if np.isnan(k) else f"yes@{int(k)}")
        gtc = sub.groupby("object", sort=False).gt_moves.first()
        mv["gt"] = gtc.map({True: "moves", False: "still", None: "?"})
        print(mv.to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
