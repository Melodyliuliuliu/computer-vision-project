"""
Does a probe fitted on one set of generations read the same variable on another set?

Fits the probe (same preprocessing and penalty search as select_subspace.py) on all of the
--old generations at one site-step, freezes it, and scores it on the --new generations.
Used to check whether the subspace exported for B from the original CausalCascade inputs
still holds on the re-rendered inputs (rerender/inputs_P1) before the full rerun is done.

    python experiments/probing/transfer_check.py \
        --old-acts $R/acts --old-labels experiments/probing/results/labels \
        --new-acts $R/rr/acts --new-labels experiments/probing/results_rr/labels \
        --var speed --keys hi.L36@s10 hi.L36@s15 hi.L36@s20 --out experiments/probing/results_rr/transfer_speed.json

Reports, per key: the score on all new rows (pooled), the mean of the per-scene scores
(the headline metric of train_probes.py), and for speed also R^2 / Spearman on moving rows
only (speed > 0.5 px/frame), so a probe that only separates moving from still objects is
not mistaken for one that reads magnitude.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lib as pl  # noqa: E402
from train_probes import VARS, Store, assemble, grid_table, object_table  # noqa: E402


def load(acts, labels, key, var):
    st = Store(acts)
    feats = st.load(key, VARS[var][0])
    obj = object_table(labels)
    grid = grid_table(labels, list(feats)) if VARS[var][0] == "grid" else None
    return assemble(var, feats, st.meta, obj, grid, max_grid=10 ** 9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-acts", type=Path, required=True)
    ap.add_argument("--old-labels", type=Path, required=True)
    ap.add_argument("--new-acts", type=Path, required=True)
    ap.add_argument("--new-labels", type=Path, required=True)
    ap.add_argument("--var", default="speed", choices=sorted(VARS))
    ap.add_argument("--keys", nargs="+", default=["hi.L36@s15"])
    ap.add_argument("--n-components", type=int, default=256)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    task = VARS[args.var][1]
    m = pl.PRIMARY[task]
    res = {}
    for key in args.keys:
        Xo, Yo, go, _, _ = load(args.old_acts, args.old_labels, key, args.var)
        Xn, Yn, gn, _, dfn = load(args.new_acts, args.new_labels, key, args.var)
        pp, model, _, h = pl.fit_full(Xo, Yo, go, task, args.n_components)
        pred = pl.predict(model, pp.transform(Xn), task)
        r = {"n_old": int(len(Xo)), "n_new": int(len(Xn)), "hparams": h,
             "pooled": pl.metrics(Yn, pred, task)}
        per = {}
        for g in np.unique(gn):
            s = gn == g
            if task == "clf" and min(np.sum(Yn[s] == 1), np.sum(Yn[s] == 0)) < 5:
                continue
            per[str(g)] = pl.metrics(Yn[s], pred[s], task)[m]
        r["per_scene"] = per
        r["fold_mean"] = float(np.mean(list(per.values()))) if per else float("nan")
        if args.var == "speed":
            mv = dfn.speed.values > 0.5
            if mv.sum() > 10:
                r["moving_only"] = {"n": int(mv.sum()), "r2": pl.metrics(Yn[mv], pred[mv], task)["r2"],
                                    "spearman": float(spearmanr(Yn[mv], pred[mv]).statistic)}
        res[key] = r
        print(f"{key}: {m} pooled {r['pooled'][m]:.3f}  per-scene mean {r['fold_mean']:.3f}  "
              f"{ {k: round(v, 3) for k, v in per.items()} }"
              + (f"  moving-only R2 {r['moving_only']['r2']:.3f} rho {r['moving_only']['spearman']:.3f}"
                 if "moving_only" in r else ""))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
