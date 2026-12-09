"""
CPU test of measure_patch.py on synthetic domino videos (no model, no GT render needed).

The five dominoes of straight_domino_line are drawn as rectangles at their first-frame
boxes, each pivoting about its bottom-right corner (falling to the right). Scenes:

  gt        chain in order; every domino tips until it rests on the next; the end
            domino falls flat
  failure   as gt, but the end domino stays up; the purple domino leans on it and its top
            enters the end domino's box
  good      as gt, end falls 2 frames later than in gt          -> recovery, in order
  copy      upstream as in failure, end falls at frame 3        -> falls, but before contact
  noisy     as good, plus flicker over a background area        -> lower precision / preserve

Checks: GT in causal order; failure not counted as an end fall in the landing zone (but
counted in the end box, which is why the zone is the default); recovery near 1 for good,
order violated for copy, specificity lower for noisy; the validity flag; probe readout
columns (synthetic readouts in the logs: baseline end 0.1, GT path 0.6, good 0.5 -> R_probe 0.8).

Run:  python experiments/patching/measure_selftest.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "probing"))
from common import GF_EXP, load_jobs  # noqa: E402
import measure_patch as mp  # noqa: E402
from regions import chain_order  # noqa: E402

GEN = "straight_domino_line__factual__rr"
COLORS = {"Domino_Teal": (40, 170, 160), "Domino_Wood1": (150, 110, 60), "Domino_Wood2": (165, 120, 70),
          "Domino_Purple": (150, 85, 195), "Domino_Purple.001": (120, 60, 160)}   # RGB; same hue, the leaning
                                                                                 # one lit differently


def corners(box, ang_deg):
    x0, x1, y0, y1 = box[0] * 832, box[1] * 832, box[2] * 480, box[3] * 480
    w, h = x1 - x0, y1 - y0
    a = np.radians(ang_deg)
    pts = []
    for dx, dy in ((-w, 0), (0, 0), (0, -h), (-w, -h)):          # relative to bottom-right pivot
        pts.append((x1 + dx * np.cos(a) - dy * np.sin(a), y1 + dx * np.sin(a) + dy * np.cos(a)))
    return np.array(pts, np.int32)


def contact_angle(box, nxt):
    h = (box[3] - box[2]) * 480
    d = (nxt[0] - box[1]) * 832
    return float(np.degrees(np.arcsin(min(1.0, d / h))))


def write(path, boxes, chain, onsets, final, flicker=False, rate=6.0):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (832, 480))
    rng = np.random.default_rng(0)
    for t in range(81):
        img = np.full((480, 832, 3), 110, np.uint8)
        img[300:, :] = 95                                            # floor
        for o in [chain[-1]] + chain[:-1]:                         # end first: upstream drawn in front
            on = onsets.get(o)
            ang = 0.0 if on is None or t < on else min(final[o], rate * (t - on))
            cv2.fillPoly(img, [corners(boxes[o], ang)], COLORS[o][::-1])
        if flicker and t > 10:
            img[20:120, 40:300] = rng.integers(60, 200, (100, 260, 3), dtype=np.uint8)
        vw.write(img)
    vw.release()


def main():
    job = {j["gen_id"]: j for j in load_jobs(GF_EXP / "rerender" / "inputs_P1")}[GEN]
    boxes = job["boxes"]
    chain = chain_order(boxes)
    end, prev = chain[-1], chain[-2]
    lean = {o: contact_angle(boxes[o], boxes[n]) for o, n in zip(chain[:-1], chain[1:])}
    gt_on = {o: 5 + 8 * i for i, o in enumerate(chain)}
    final_gt = {**lean, end: 88.0}
    final_fail = {**lean, prev: lean[prev] + 15, end: 0.0}           # purple leans over the end box

    tmp = Path(tempfile.mkdtemp())
    (tmp / "videos").mkdir()
    (tmp / "logs").mkdir()
    gt = tmp / "gt.mp4"
    write(gt, boxes, chain, gt_on, final_gt)
    scenes = {
        "failure": (gt_on, final_fail, False),
        "good": ({**gt_on, end: gt_on[end] + 2}, final_gt, False),
        "copy": ({**gt_on, end: 3}, {**final_fail, end: 88.0}, False),
        "noisy": ({**gt_on, end: gt_on[end] + 2}, final_gt, True),
    }
    def ro(tag, end_val):
        return {"site": "hi.L36@s15", "by_tag": {tag: {o: [0.0] + [end_val if o == end else 0.4] * 20 for o in chain}}}

    (tmp / "logs" / "check_gt.json").write_text(json.dumps({"probe_readout": ro("gt", 0.6)}))
    probe_end = {"failure": 0.1, "good": 0.5, "copy": 0.5, "noisy": 0.5}
    mode = {"failure": "rand0", "good": "speed", "copy": "full", "noisy": "full"}
    for seed in (5, 6):
        v = tmp / "videos" / f"base{seed}.mp4"
        write(v, boxes, chain, gt_on, final_fail)
        (tmp / "logs" / f"baseline__seed{seed}.json").write_text(json.dumps(
            {"kind": "baseline", "gen_id": GEN, "seed": seed, "video": str(v), "probe_readout": ro("gen", 0.1)}))
        for name, (on, fin, fl) in scenes.items():
            v = tmp / "videos" / f"{name}{seed}.mp4"
            write(v, boxes, chain, on, fin, flicker=fl)
            (tmp / "logs" / f"{name}{seed}.json").write_text(json.dumps(
                {"kind": "patch", "gen_id": GEN, "stem": f"{name}{seed}", "seed": seed, "video": str(v),
                 "regions": {"end": end}, "probe_readout": ro("gen", probe_end[name]),
                 "condition": {"spec": name, "source": "gt", "layers_spec": "36", "steps_spec": "10-20",
                               "region": "upstream", "mode": mode[name]}}))

    mp.main(["--out-dir", str(tmp), "--gt-video", str(gt)])
    df = pd.read_csv(tmp / "patch_summary.csv").groupby("spec").mean(numeric_only=True)
    base = pd.read_csv(tmp / "baseline_summary.csv")

    a = mp.parse_args(["--out-dir", str(tmp)])
    gtm = mp.measure(mp.analyze(gt), job, chain, end, a)
    a_box = mp.parse_args(["--out-dir", str(tmp), "--end-zone", "box"])
    fail_box = mp.measure(mp.analyze(tmp / "videos" / "base5.mp4"), job, chain, end, a_box)

    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'ok' if cond else 'FAIL'}] {name} {detail}")

    check("GT: causal order (COA = 1, O_e = 1)", gtm["COA"] == 1 and gtm["O_e"] == 1, f"(COA {gtm['COA']}, O_e {gtm['O_e']})")
    check("GT: end tilt large", gtm["end_tilt"] > 60, f"({gtm['end_tilt']:.1f} deg)")
    check("failure: end not moving in the landing zone", (~base.end_moves).all())
    check("failure: end tilt small", (base.end_tilt.fillna(0) < 10).all(), f"({base.end_tilt.round(1).tolist()})")
    check("failure, end-zone box: counted as moving (why the zone is the default)", fail_box["end_moves"],
          f"(onset {fail_box['end_onset']:g})")
    g = df.loc["good"]
    check("good: R_speed, R_tilt, R_pix near 1", min(g.R_speed, g.R_tilt, g.R_pix) > 0.7,
          f"({g.R_speed:.2f}, {g.R_tilt:.2f}, {g.R_pix:.2f})")
    check("good: O_e = 1, COA = 1, lag_err = 2", g.O_e == 1 and g.COA == 1 and g.lag_err == 2)
    check("good: valid", g.valid == 1)
    c = df.loc["copy"]
    check("copy: end falls (R_tilt high) but O_e = 0 and not valid", c.R_tilt > 0.7 and c.O_e == 0 and c.valid == 0,
          f"(R_tilt {c.R_tilt:.2f}, O_e {c.O_e})")
    n = df.loc["noisy"]
    check("noisy: lower precision and preserve IoU than good", n.prec < g.prec and n.IoU_pres < g.IoU_pres,
          f"(prec {n.prec:.2f} vs {g.prec:.2f}, IoU_pres {n.IoU_pres:.3f} vs {g.IoU_pres:.3f})")
    check("probe columns: R_probe = 0.8 for good, 0 for failure", abs(g.R_probe - 0.8) < 1e-6 and abs(df.loc["failure"].R_probe) < 1e-6,
          f"({g.R_probe:.3f})")
    import subprocess
    r = subprocess.run([sys.executable, str(HERE / "plot_patch.py"), "--out-dir", str(tmp)], capture_output=True, text=True)
    figs = sorted(p.name for p in (tmp / "figures").glob("*.png")) if (tmp / "figures").exists() else []
    check("plot_patch.py draws probe_patch and probe_vs_video", r.returncode == 0 and
          {"probe_patch_R_speed.png", "probe_vs_video.png"} <= set(figs), f"({figs}{' ' + r.stderr[-300:] if r.returncode else ''})")
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
