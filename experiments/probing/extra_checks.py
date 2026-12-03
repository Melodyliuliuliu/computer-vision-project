"""
Two follow-up checks at single selected site-steps (no full sweep needed).

1. speed_on_moving: is the speed probe reading speed MAGNITUDE, or just motion on/off?
   Most object-frames are static (log-speed ~ 0). Held-out (leave-one-scene-out) speed
   predictions are re-scored on moving rows only (moved == 1): R2 and Spearman rank
   correlation, per held-out scene, then averaged.
2. contact_null: the contact probe vs a larger shuffled-label null (--n-shuffle, default 20),
   same within-scene unit permutation as train_probes.py; reports the real score's rank.

    python experiments/probing/extra_checks.py --acts-dir ... --labels-dir ...
Writes results/extra_checks.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lib as pl  # noqa: E402
from train_probes import Store, assemble, grid_table, object_table  # noqa: E402


def fold_mean(cv, metric):
    return float(np.mean([f[metric] for f in cv.fold_metrics])) if cv.fold_metrics else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", type=Path, required=True)
    ap.add_argument("--labels-dir", type=Path, required=True)
    ap.add_argument("--speed-key", default="hi.L36@s15")
    ap.add_argument("--contact-key", default="hi.L28@s10")
    ap.add_argument("--n-shuffle", type=int, default=20)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "extra_checks.json")
    args = ap.parse_args()
    store = Store(args.acts_dir)
    obj_df = object_table(args.labels_dir)
    obj_df = obj_df[obj_df.participant != "bystander"]
    grid_df = grid_table(args.labels_dir, list(store.meta))
    out = {}

    X, Y, groups, units, df = assemble("speed", store.load(args.speed_key, "obj"), store.meta, obj_df, grid_df)
    cv = pl.cross_validate(X, Y, groups, "reg", 256, units=units)
    mv = df.moved.values == 1
    per = {}
    for g in np.unique(groups):
        m = (groups == g) & mv
        if m.sum() >= 10:
            per[str(g)] = {"n_moving": int(m.sum()), "r2": float(r2_score(Y[m], cv.oof_pred[m])),
                           "spearman": float(spearmanr(Y[m], cv.oof_pred[m])[0])}
    out["speed_on_moving"] = {
        "key": args.speed_key, "frac_moving": float(mv.mean()),
        "all_rows_fold_mean_r2": fold_mean(cv, "r2"),
        "moving_only_mean_r2": float(np.mean([v["r2"] for v in per.values()])),
        "moving_only_mean_spearman": float(np.mean([v["spearman"] for v in per.values()])),
        "per_scene": per}
    print(json.dumps(out["speed_on_moving"], indent=1))

    X, Y, groups, units, df = assemble("contact", store.load(args.contact_key, "obj"), store.meta, obj_df, grid_df)
    cache = {}
    real = fold_mean(pl.cross_validate(X, Y, groups, "clf", 256, units=units, pp_cache=cache), "auc")
    null = [fold_mean(pl.cross_validate(X, Y, groups, "clf", 256, units=units, shuffle_seed=100 + s,
                                        pp_cache=cache), "auc") for s in range(args.n_shuffle)]
    out["contact_null"] = {"key": args.contact_key, "real_auc": real, "n_shuffle": args.n_shuffle,
                           "null_mean": float(np.nanmean(null)), "null_max": float(np.nanmax(null)),
                           "null_sd": float(np.nanstd(null)),
                           "n_null_ge_real": int(np.sum(np.asarray(null) >= real)), "null": null}
    print(json.dumps({k: v for k, v in out["contact_null"].items() if k != "null"}, indent=1))
    args.out.write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
