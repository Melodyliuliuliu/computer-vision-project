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

Dose-response (for a sweep over alphas, steer_run.py --alphas): per generation, steered
object and direction (readout = the probe's speed direction, randomK = control)
  steered_d      d_mean_log_speed of the steered object at each alpha
  slope          least-squares slope of steered_d on alpha (per label SD of steering)
  others_d       mean d_mean_log_speed of the OTHER participants (does the change propagate
                 to objects that were not steered?), and its slope others_slope
Reading: readout slope > 0 and random slope ~ 0 -> the model uses the direction for speed;
others_slope > 0 for readout only -> the change reaches the objects downstream.

Usage:
    python experiments/probing/measure_steer.py --log-dir /root/autodl-tmp/steer/logs
writes <log-dir>/steer_summary.csv, steer_dose.csv, steer_dose.png and prints the tables.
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
    if ref is None or "rebuilt_pushed" not in ref:      # no pushed GT for this scene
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
    dose = dose_response(df)
    if not dose.empty:
        dose.to_csv(out.with_name("steer_dose.csv"), index=False)
        print("\ndose-response: change of mean log(1+speed) vs alpha 0 (steered object | mean of other participants)")
        t = dose.assign(cell=dose.steered_d.map("{:+.3f}".format) + " | " + dose.others_d.map("{:+.3f}".format))
        print(t.pivot_table(index=["gen_id", "steered_object", "direction"], columns="alpha", values="cell",
                            aggfunc="first").to_string())
        sl = dose.groupby(["gen_id", "steered_object", "direction"]).agg(
            slope=("slope", "first"), others_slope=("others_slope", "first"))
        print("\nslope per alpha (label SDs of steering):")
        print(sl.round(3).to_string())
        print("\nmean over generations:")
        print(sl.groupby("direction").mean().round(3).to_string())
        fig = plot_dose(dose, out.with_name("steer_dose.png"))
        print(f"wrote {fig}")
    print(f"\nwrote {out}")


def _slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~np.isnan(y)
    if ok.sum() < 2 or np.ptp(x[ok]) == 0:
        return np.nan
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def dose_response(df):
    """One row per generation x steered object x direction x alpha (alpha 0 shared)."""
    part = df[df.participant != "bystander"]
    rows = []
    for (g, so), sub in part.groupby(["gen_id", "steered_object"]):
        zero = sub[sub.alpha == 0]
        for d in sorted(set(sub.direction)):
            sd = pd.concat([zero, sub[(sub.direction == d) & (sub.alpha != 0)]])
            if sd.alpha.nunique() < 2:
                continue
            for a, s in sd.groupby("alpha"):
                rows.append({"gen_id": g, "steered_object": so, "direction": d, "alpha": a,
                             "steered_d": float(s[s.object == so].d_mean_log_speed.mean()),
                             "others_d": float(s[s.object != so].d_mean_log_speed.mean()),
                             "achieved_pred_shift": float(s.achieved_pred_shift.iloc[0] or 0)})
    dose = pd.DataFrame(rows)
    if dose.empty:
        return dose
    keys = ["gen_id", "steered_object", "direction"]
    sl = dose.groupby(keys).apply(lambda s: pd.Series({"slope": _slope(s.alpha, s.steered_d),
                                                       "others_slope": _slope(s.alpha, s.others_d)}),
                                  include_groups=False).reset_index()
    return dose.merge(sl, on=keys)


def plot_dose(dose, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gens = sorted(set(zip(dose.gen_id, dose.steered_object)))
    fig, axes = plt.subplots(2, len(gens), figsize=(3.0 * len(gens), 5.2), squeeze=False, sharex=True)
    for j, (g, so) in enumerate(gens):
        sub = dose[(dose.gen_id == g) & (dose.steered_object == so)]
        for d, s in sub.groupby("direction"):
            s = s.sort_values("alpha")
            kw = dict(marker="o", color="#dd8452" if d == "readout" else "#9a9a9a", label=d)
            axes[0, j].plot(s.alpha, s.steered_d, **kw)
            axes[1, j].plot(s.alpha, s.others_d, **kw)
        axes[0, j].set_title(f"{g.split('__')[0]}\n@{so}", fontsize=8)
        for i in (0, 1):
            axes[i, j].axhline(0, color="black", lw=0.6)
        axes[1, j].set_xlabel("alpha (label SDs)")
    axes[0, 0].set_ylabel("steered object\n\u0394 mean log(1+speed)")
    axes[1, 0].set_ylabel("other participants\n\u0394 mean log(1+speed)")
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    main()
