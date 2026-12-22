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
    oblique re-render: add --src src_oblique --jobs jobs_oblique.csv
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
    return summarise(o, on, t_on, tdir, tdisp, camera, morph)


def summarise(o, on, t_on, tdir, tdisp, camera, morph):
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

COLOURS = ["gray", "red", "pink", "orange", "cyan", "purple", "green"]


def colour_map(im):
    """make_jobs.colour_name for every pixel (vectorised), as indices into COLOURS."""
    hsv = cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
    h, s = hsv[..., 0] * 360 / 256, hsv[..., 1] / 255
    out = np.full(im.shape[:2], COLOURS.index("green"), np.int8)
    out[(h >= 210) & (h < 290)] = COLOURS.index("purple")
    out[(h >= 150) & (h < 210)] = COLOURS.index("cyan")
    out[h < 50] = COLOURS.index("orange")
    out[h >= 290] = COLOURS.index("pink")
    out[(h >= 345) | (h < 15)] = COLOURS.index("red")
    low = s < 0.15
    out[low] = COLOURS.index("gray")
    out[low & (h >= 225) & (h < 290) & (s >= 0.06)] = COLOURS.index("purple")
    return out


COL_TOL = 35.0      # colour tracker: RGB distance to an object's own template colour
COL_FRAC = 0.5      # "at home" while the matching share of its home disc is > COL_FRAC x the share at frame 1
COL_FILL = 0.8      # a start disc is "filled" while its foreground area is > COL_FILL x frame 1


def evaluate_colour(path, o):
    """Same outputs as evaluate(), for the oblique re-render, where nearby objects and their long
    shadows merge into one blob. Each object is the foreground of its own colour name in a window
    around its start; it is home while that set's centroid stays within 0.6 r of its frame-1
    centroid. Generated objects can also change colour without moving (an obstacle turning black), so
    an object that lost its colour still counts as home until its start disc empties or is filled by
    an object that already left. The target is followed by its frame-1 colour (frame 0 is the
    conditioning image, with a different grade)."""
    v = read(path)
    T, H, W, _ = v.shape
    sx, sy = W / o["image_size_px"][0], H / o["image_size_px"][1]
    objs = {k: (np.array(x["center_px"]) * [sx, sy], x["radius_px"] * sx) for k, x in o["objects"].items()}
    for ob in o.get("obstacles", []):
        objs[ob["id"]] = (np.array(ob["center_px"]) * [sx, sy], ob["radius_px"] * sx)
    from scipy import ndimage
    from make_jobs import colour_name
    fg = np.stack([np.abs(f - ndimage.gaussian_filter(f, sigma=(25, 25, 0))).max(2) > 18 for f in v])
    names = np.stack([colour_map(f) for f in v])                                   # (T, H, W)
    yy, xx = np.mgrid[0:H, 0:W]
    tmpl = {k: np.median(v[1][disc(H, W, c, 0.45 * r)], 0) for k, (c, r) in objs.items()}
    colour_home, kept, core_name, name = {}, {}, {}, {}
    for k, (c, r) in objs.items():
        name[k] = COLOURS.index(colour_name(tmpl[k]))
        win = disc(H, W, c, 2.5 * r) & ~occupied_except(objs, k, H, W) | disc(H, W, c, 1.2 * r)
        core = disc(H, W, c, 0.9 * r)
        cen, cnt, fill, dom = [], [], [], []
        for t_ in range(T):
            mk = win & fg[t_] & (names[t_] == name[k])
            cnt.append(mk.sum()); cen.append([xx[mk].mean(), yy[mk].mean()] if mk.sum() else [np.nan, np.nan])
            m = core & fg[t_]
            fill.append(m.sum()); dom.append(np.bincount(names[t_][m]).argmax() if m.any() else -1)
        cen, cnt, fill = np.array(cen), np.array(cnt), np.array(fill)
        dist = np.linalg.norm(cen - cen[1], axis=1)
        colour_home[k] = (cnt > COL_FRAC * cnt[1]) & (cnt[1] > 20) & (np.nan_to_num(dist, nan=1e9) < 0.6 * r)
        full = fill > COL_FILL * fill[1]
        full[0] = True
        kept[k], core_name[k] = np.logical_and.accumulate(full), dom       # never emptied so far
    # an object that lost its colour is still home while its start disc has never emptied, unless
    # what fills it now has the colour of an object that already left
    home, left = {k: h.copy() for k, h in colour_home.items()}, set()
    for t_ in range(1, T):
        gone = {name[j] for j in left}
        for k in objs:
            if not home[k][t_] and k not in left and kept[k][t_] and core_name[k][t_] not in gone:
                home[k][t_] = True
        left |= {k for k in objs if not home[k][t_]}
    on = {}
    for k, h in home.items():
        t1 = onset((~h[1:]).astype(float), 0.5)
        on[k] = t1 + 1 if (h[1] and t1 is not None) else None
    # target trajectory: centroid of target-coloured pixels near its previous position
    c0, r0 = objs["target"]
    yy, xx = np.mgrid[0:H, 0:W]
    pos = [c0]
    for t in range(1, T):
        win = (xx - pos[-1][0]) ** 2 + (yy - pos[-1][1]) ** 2 <= (4 * r0) ** 2
        mk = win & (np.linalg.norm(v[t] - tmpl["target"], axis=-1) < COL_TOL)
        pos.append(np.array([xx[mk].mean(), yy[mk].mean()]) if mk.sum() > 0.3 * np.pi * r0 ** 2 else pos[-1])
    pos = np.array(pos)
    t_on = on["target"]
    tdir, tdisp = np.nan, 0.0
    if t_on is not None:
        d = pos[min(T - 1, t_on + 20)] - c0
        tdisp = float(np.hypot(*d))
        tdir = float(np.degrees(np.arctan2(-d[1], d[0])) % 360) if tdisp > 0 else np.nan
    starts = sorted(x for x in on.values() if x is not None)
    camera = len(on) >= 4 and len(starts) >= len(on) - 1 and starts[len(on) - 2] - starts[0] <= 4
    # identity change: after the obstacle leaves home, pixels of its colour (anywhere) mostly vanish
    morph = False
    for k in objs:
        if k.startswith("obstacle") and on.get(k) is not None:
            n0 = (np.linalg.norm(v[1] - tmpl[k], axis=-1) < COL_TOL).sum()
            win = range(on[k], min(T, on[k] + 10))
            kept = [(np.linalg.norm(v[t] - tmpl[k], axis=-1) < COL_TOL).sum() > 0.5 * n0 for t in win]
            morph |= sum(kept) < len(kept) / 2
    return summarise(o, on, t_on, tdir, tdisp, camera, morph)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=Path, nargs="+", required=True)
    ap.add_argument("--jobs", type=Path, nargs="+", default=[HERE / "jobs.csv", HERE / "jobs_s_auto.csv"])
    ap.add_argument("--out", type=Path, default=HERE / "eval.csv")
    ap.add_argument("--src", type=Path, default=SRC, help="input package: src (top-down) or src_oblique")
    ap.add_argument("--tracker", choices=["blob", "colour"], default="blob",
                    help="blob: validated on top-down; colour: for the oblique re-render")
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
            o = json.loads((args.src / pd.read_csv(args.src / "gf_inputs" / "manifest.csv")
                            .set_index("name").loc[j["name"], "oracle_json"]).read_text())
            r = (evaluate if args.tracker == "blob" else evaluate_colour)(p, o)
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
