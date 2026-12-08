"""
Video-level evaluation of the text-condition runs (Effect / Preserve / role confusion).

For every object in the first frame (positions from A's oracle: the evaluator may use ground
truth), track when its starting disc changes relative to frame 0, after subtracting the change
in background patches (lighting / camera drift). Then per video:

  onset[k]    first frame where object k's disc changed by > THR for 3 frames (None = never)
  initiator   the non-target object with the earliest onset (primary / alternate /
              obstacle_* / none). Only objects that leave before the target counts.
  target_dir  direction of the target's displacement (from its tracked centroid, colour mask)
  legal       initiator is a candidate with a clear path (oracle), it moves before the target,
              and the target moves within ANGLE_TOL of the goal force direction

Scores: blocked variants -> Effect = initiator is the candidate with the clear path;
factual / irrelevant_blocker / visual_change -> Preserve = initiator is `primary`
(the reference choice). Role confusion = target moves with no earlier mover.

Identity changes (an obstacle redrawn as a ball, duplicates) are not detected automatically:
they show up as an obstacle initiator and must be checked by eye (review sheets).

    python experiments/text_conditions/evaluate.py --videos DIR [DIR ...] --out eval.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
REF = 2             # reference frame: frame 0 is the conditioning image with a different grade
FRAC = 0.5          # an object has left its disc when the change exceeds FRAC x its contrast
MIN_THR = 10.0      # ... and at least this much (0-255 scale)
ANGLE_TOL = 60.0    # degrees between target motion and goal force


def read(path):
    cap = cv2.VideoCapture(str(path))
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB).astype(np.float32))
    return np.stack(fr)


def disc(h, w, c, r):
    yy, xx = np.mgrid[0:h, 0:w]
    return (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= r ** 2


def occupied_except(objs, skip, h, w):
    m = np.zeros((h, w), bool)
    for k, (c, r) in objs.items():
        if k != skip:
            m |= disc(h, w, c, 1.3 * r)
    return m


def onset(series, thr, run=3):
    above = series > thr
    for t in range(len(above) - run + 1):
        if above[t:t + run].all():
            return t
    return None


def evaluate(path, o):
    from extract_relations import detect
    v = read(path)
    T, H, W, _ = v.shape
    sx, sy = W / o["image_size_px"][0], H / o["image_size_px"][1]
    objs = {k: (np.array(x["center_px"]) * [sx, sy], x["radius_px"] * sx) for k, x in o["objects"].items()}
    for ob in o.get("obstacles", []):
        objs[ob["id"]] = (np.array(ob["center_px"]) * [sx, sy], ob["radius_px"] * sx)
    blobs = [detect(v[t]) for t in range(T)]
    # object k is "home" at frame t if some blob's centre lies within 0.6 r of its start
    home = {k: np.array([any(np.linalg.norm(b["c"] - c) < 0.6 * r for b in blobs[t]) for t in range(T)])
            for k, (c, r) in objs.items()}
    # detection is local, so frame 0 works despite its different grade; objects can start
    # moving by frame 2, so presence is checked on frames 0-1 and onsets counted from frame 1
    on = {k: (onset((~h[1:]).astype(float), 0.5) + 1 if h[:2].any() and onset((~h[1:]).astype(float), 0.5) is not None
              else None) for k, h in home.items()}
    # target trajectory: nearest blob to its previous position
    c0, r0 = objs["target"]
    tcol = min(blobs[0], key=lambda b: np.linalg.norm(b["c"] - c0))["colour"]   # e.g. red / pink
    pos = [c0]
    for t in range(1, T):
        cand = [b["c"] for b in blobs[t] if b["colour"] == tcol and np.linalg.norm(b["c"] - pos[-1]) < 4 * r0]
        pos.append(min(cand, key=lambda q: np.linalg.norm(q - pos[-1])) if cand else pos[-1])
    pos = np.array(pos)
    t_on = on["target"]
    tdir, tdisp = np.nan, 0.0
    if t_on is not None:
        d = pos[min(T - 1, t_on + 20)] - c0          # after the contact, not during it
        tdisp = float(np.hypot(*d))
        tdir = float(np.degrees(np.arctan2(-d[1], d[0])) % 360) if tdisp > 0 else np.nan  # y up, 0 = right
    # review flags (cases a pixel tracker cannot settle; checked by eye)
    starts = sorted(x for x in on.values() if x is not None)
    camera = len(on) >= 4 and len(starts) >= len(on) - 1 and starts[len(on) - 2] - starts[0] <= 4
    morph = False
    for k in objs:
        if k.startswith("obstacle") and on.get(k) is not None:
            win = range(on[k], min(T, on[k] + 10))
            grey = [any(b["colour"] == "gray" for b in blobs[t]) for t in win]
            morph |= sum(grey) < len(grey) / 2
    movers = {k: t for k, t in on.items() if k != "target" and t is not None
              and (t_on is None or t <= t_on)}
    initiator = min(movers, key=movers.get) if movers else "none"
    goal = o["goal_force"]["angle_deg"]
    ang_err = float(abs((tdir - goal + 180) % 360 - 180)) if np.isfinite(tdir) else np.nan
    clear = initiator in o["relations"] and o["relations"][initiator]["path_clear"]
    close = sorted(movers.values())
    tie = len(close) >= 2 and close[1] - close[0] <= 2
    return {"initiator": initiator, "flag_camera": bool(camera), "flag_morph": bool(morph),
            "flag_tie": bool(tie), "review": bool(camera or morph or tie), "onsets": json.dumps(on), "target_onset": t_on,
            "target_dir": tdir, "target_disp_px": tdisp, "angle_err": ang_err,
            "target_moved": t_on is not None, "role_confusion": t_on is not None and initiator == "none",
            "legal": bool(clear and t_on is not None and np.isfinite(ang_err) and ang_err <= ANGLE_TOL)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=Path, nargs="+", required=True)
    ap.add_argument("--jobs", type=Path, nargs="+", default=[HERE / "jobs.csv", HERE / "jobs_s_auto.csv"])
    ap.add_argument("--out", type=Path, default=HERE / "eval.csv")
    args = ap.parse_args()
    jobs = pd.concat([pd.read_csv(p) for p in args.jobs if p.exists()]).set_index("job")
    rows = []
    for d in args.videos:
        for p in sorted(Path(d).glob("*__seed*.mp4")):
            if p.name.endswith(".part.mp4"):
                continue
            job, seed = p.stem.rsplit("__seed", 1)
            if job not in jobs.index:
                continue
            j = jobs.loc[job]
            o = json.loads((SRC / pd.read_csv(SRC / "gf_inputs" / "manifest.csv")
                            .set_index("name").loc[j["name"], "oracle_json"]).read_text())
            r = evaluate(p, o)
            free = [k for k in ("primary", "alternate") if o["relations"][k]["path_clear"]]
            if j.variant == "blocked":            # Effect: switch to a candidate with a clear path
                r["metric"], r["choice_ok"] = "effect", r["initiator"] in free
            else:                                  # Preserve: keep the reference initiator
                r["metric"], r["choice_ok"] = "preserve", r["initiator"] == "primary"
            r["success"] = bool(r["choice_ok"] and r["legal"])      # strict: also direction + clear path
            rows.append({"job": job, "seed": int(seed), "video": str(p), **j[["name", "base_id", "variant", "split",
                         "evaluation_group", "cond"]].to_dict(), **r})
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df[["job", "initiator", "target_onset", "angle_err", "flag_camera", "flag_morph", "flag_tie",
              "metric", "choice_ok", "success"]].to_string(index=False))


if __name__ == "__main__":
    main()
