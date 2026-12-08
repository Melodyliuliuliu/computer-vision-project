"""
How far does Goal Force carry a chain on its own training scenes?

For each generated video (generate.py) and its training video (the ground truth):
each domino's window (prepare.py) is compared in the LAST frames:
    d_init = mean |gen_end - frame0|      (how different from standing)
    d_gt   = mean |gen_end - gt_end|      (how different from the GT end state)
A domino counts as fallen in the generation when it is closer to the GT end state than
to its standing state (d_gt < d_init) AND it is fallen in the GT itself
(mean |gt_end - frame0| > --gt-thr). A domino that is leaned on but still standing stays
close to frame 0, so it is not counted (unlike a plain change-in-window rule).
gen_end / gt_end = mean of the last --tail frames (RGB, 832x480; differences are mean
absolute RGB differences in [0, 1], so a domino that differs from the floor in colour but
not in brightness still counts).

Chain length = consecutive fallen dominoes from the pushed one in the travel direction.
Per run: n_fall (dominoes that fall in the training video), gt_chain (same, measured on
the GT video: should equal n_fall), gen_chain, the index where the generated chain
stops. Summary by n_fall: mean gen_chain, share of full chains, where chains stop.
contact/<name>__seed<s>.jpg: frame 0 | GT end | generated end, windows green (fallen) /
red (standing) on the generated panel.

Usage:
    python experiments/train_dominos/measure.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
W, H = 832, 480


def read_rgb(path, size=(W, H)):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if f.shape[:2] != (size[1], size[0]):
            f = cv2.resize(f, size, interpolation=cv2.INTER_AREA)
        out.append(f.astype(np.float32) / 255.0)
    cap.release()
    if not out:
        raise RuntimeError(f"no frames in {path}")
    return np.stack(out)


def win_mean(img, w):
    x0, x1, y0, y1 = w
    return img[y0:y1, x0:x1]


def classify(frame0, gt_end, gen_end, wins, gt_thr):
    res = []
    for w in wins:
        f0, ge, gn = win_mean(frame0, w), win_mean(gt_end, w), win_mean(gen_end, w)
        d_init = float(np.abs(gn - f0).mean())
        d_gt = float(np.abs(gn - ge).mean())
        gt_change = float(np.abs(ge - f0).mean())
        res.append({"d_init": d_init, "d_gt": d_gt, "gt_change": gt_change,
                    "gt_fallen": gt_change > gt_thr, "gen_fallen": gt_change > gt_thr and d_gt < d_init})
    return res


def chain_len(flags, falling):
    n = 0
    for i in falling:
        if not flags[i]:
            break
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=HERE / "inputs")
    ap.add_argument("--gen", type=Path, default=HERE / "generated")
    ap.add_argument("--tail", type=int, default=5)
    ap.add_argument("--gt-thr", type=float, default=0.04, help="mean |gt_end - frame0| for a domino to count as fallen in GT")
    a = ap.parse_args()

    man = pd.read_csv(a.inputs / "manifest.csv")
    (a.gen / "contact").mkdir(parents=True, exist_ok=True)
    rows = []
    for m in man.itertuples():
        frame0 = cv2.imread(str(a.inputs / "images" / f"{m.name}.png")).astype(np.float32) / 255.0
        gt = read_rgb(m.source_video)
        gt_end = gt[-a.tail:].mean(0)
        wins = json.loads(m.windows_xyxy_from_top)
        falling = json.loads(m.falling)
        for gp in sorted(a.gen.glob(f"{m.name}__seed*.mp4")):
            seed = int(gp.stem.split("__seed")[1])
            gen = read_rgb(gp)
            gen_end = gen[-a.tail:].mean(0)
            c = classify(frame0, gt_end, gen_end, wins, a.gt_thr)
            gt_chain = chain_len([x["gt_fallen"] for x in c], falling)
            gen_chain = chain_len([x["gen_fallen"] for x in c], falling)
            stop = falling[gen_chain] if gen_chain < len(falling) else None
            rows.append({"name": m.name, "seed": seed, "n_dominoes": m.n_dominoes, "n_fall": m.n_fall,
                         "gt_chain": gt_chain, "gen_chain": gen_chain, "full_chain": gen_chain >= m.n_fall,
                         "stops_at_domino": stop, "force": m.force, "angle": m.angle,
                         "per_domino": json.dumps([{k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()} for x in c])})
            # contact sheet
            panels = []
            for title, img in (("frame 0", frame0), ("GT end", gt_end), (f"Goal Force end: chain {gen_chain}/{m.n_fall}", gen_end)):
                p = (img * 255).astype(np.uint8).copy()
                if title.startswith("Goal"):
                    for j, w in enumerate(wins):
                        col = (0, 200, 0) if c[j]["gen_fallen"] else ((0, 0, 255) if j in falling else (160, 160, 160))
                        cv2.rectangle(p, (w[0], w[2]), (w[1], w[3]), col, 2)
                cv2.putText(p, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                panels.append(cv2.resize(p, (W // 2, H // 2)))
            cv2.imwrite(str(a.gen / "contact" / f"{m.name}__seed{seed}.jpg"), np.hstack(panels))
    if not rows:
        raise SystemExit(f"no generated videos in {a.gen}")
    df = pd.DataFrame(rows)
    df.to_csv(a.gen / "chain_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(df[["name", "seed", "n_fall", "gt_chain", "gen_chain", "full_chain", "stops_at_domino", "force"]].to_string(index=False))
    bad = df[df.gt_chain != df.n_fall]
    if len(bad):
        print(f"\nWARNING: {len(bad)} runs where the GT video itself does not show the expected chain "
              f"(windows or --gt-thr do not fit): {bad.name.tolist()}")
    g = df.groupby("n_fall").agg(runs=("name", "size"), mean_gen_chain=("gen_chain", "mean"),
                                 full_chain=("full_chain", "mean"), min_gen_chain=("gen_chain", "min"),
                                 max_gen_chain=("gen_chain", "max"))
    print("\nby chain length in the training video (n_fall):")
    print(g.round(2).to_string())
    print(f"\noverall: {df.full_chain.mean():.0%} of runs reach the end of the chain; "
          f"generated chain length distribution {df.gen_chain.value_counts().sort_index().to_dict()}")
    print(f"wrote {a.gen / 'chain_summary.csv'} and contact sheets in {a.gen / 'contact'}")


if __name__ == "__main__":
    main()
