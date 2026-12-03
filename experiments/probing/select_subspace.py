"""
Pick, per target variable, the site-step to intervene on, and export a probe subspace for
B's activation patching.

Selection uses only the leave-one-scene-out (LOSO) validation scores in sweep.csv (score =
mean over held-out scenes of the within-scene metric).

1. Candidates: transformer blocks of the high-noise expert (steps 0-20: the ControlNet injects
   the force only there, and later latents already contain the answer). Input-only sites (L0,
   ctrl) and the head input (L40, not a block) are excluded.
2. Gate: a candidate is VALID only if its score beats every control by --min-gain (the
   input-only L0 site at the same step, clipped at chance; the shuffled-label control
   shuffled_fold_mean; the geometry-only baseline in baseline_meta.csv) AND it beats L0 in
   all held-out scenes but at most one. The variable as a whole also needs its less biased
   loso_selected score (below) to beat the controls by --min-gain. Otherwise it gets
   `validated: false` and no subspace file: report it as a negative result.
3. Plateau rule: among valid candidates, find the best margin over L0. Candidates within one
   standard error (across scenes) of the best are ties; the EARLIEST layer among them is picked
   (more downstream computation for a patch to affect), then the best margin within that layer.

Because the same CV scores are used for selection and reporting, the winner's score is
optimistic. `loso_selected_*` is less biased: each scene is held out in turn, the best
site-step on the OTHER scenes' folds is picked, and the held-out scene's score there is kept.

For the chosen site-step the probe is refitted on all generations. The script writes
subspaces/<var>.npz:
  U            (D, rank)   orthonormal basis in RAW activation space (INLP: probe directions,
                           projected out and refitted until `rank` directions are found)
  mean, std    (D,)        standardisation used by the probe
  pca          (k, D)      PCA components (probe input = pca @ ((h - mean) / std))
  coef, intercept          probe weights on the PCA features
  readout      (D, n_out)  the same probe as raw-space vectors (readout = (h-mean)/std @ ... )
  random_U     (n_rand, D, rank)  same-rank uniform random orthonormal bases (patching control)
and subspaces/<var>.json with the site, expert, layer, step, timestep, pooling, scores and
the patching formula.

Usage:
    python experiments/probing/select_subspace.py --acts-dir ... --labels-dir ... \
        --sweep experiments/probing/results/sweep.csv [--rank 2]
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
import probe_lib as pl  # noqa: E402
from train_probes import VARS, Store, assemble, grid_table, object_table  # noqa: E402


def fold_margins(rows, sweep):
    """Per-scene fold scores minus those of the input-only L0 site at the same expert/step."""
    l0 = sweep[sweep.site == "L0"].set_index(["var", "expert", "step"]).fold_scores.map(json.loads)
    out = []
    for _, r in rows.iterrows():
        f, b = json.loads(r.fold_scores), l0.get((r["var"], r.expert, r.step), {})
        chance = 0.5 if r.task == "clf" else 0.0       # a below-chance baseline counts as chance
        # a missing baseline (no L0 site at that step) also counts as chance
        out.append(json.dumps({g: v - max(b.get(g, chance), chance) for g, v in f.items()}))
    return out


def loso_selected(rows, select_col="fold_scores", report_col="fold_scores"):
    """Hold out each scene; select on the other scenes' folds (select_col); report the
    held-out scene's report_col at that pick."""
    sel = rows[select_col].map(json.loads)
    folds = rows[report_col].map(json.loads)
    scenes = sorted({g for f in folds for g in f})
    picks, scores = {}, []
    for g in scenes:
        other = sel.map(lambda f: np.nanmean([v for s, v in f.items() if s != g]) if len(f) > 1 else np.nan)
        if other.isna().all():
            continue
        best = other.idxmax()
        picks[g] = rows.loc[best, "key"]
        scores.append(folds[best].get(g, np.nan))
    return float(np.nanmean(scores)) if scores else np.nan, picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", type=Path, required=True)
    ap.add_argument("--labels-dir", type=Path, required=True)
    ap.add_argument("--sweep", type=Path, default=HERE / "results" / "sweep.csv")
    ap.add_argument("--out-dir", type=Path, default=HERE / "results" / "subspaces")
    ap.add_argument("--vars", nargs="*", default=None)
    ap.add_argument("--rank", type=int, default=None, help="default: number of label columns")
    ap.add_argument("--n-components", type=int, default=256)
    ap.add_argument("--n-random", type=int, default=10)
    ap.add_argument("--key", default=None, help="force a site-step instead of selecting")
    ap.add_argument("--experts", nargs="*", default=["hi"],
                    help="candidate experts. Default: high-noise only (steps 0-20), the only steps "
                         "where the ControlNet injects the force and where a patch can still "
                         "change the outcome; late low-noise latents already show the answer")
    ap.add_argument("--rank-by", choices=["margin", "score"], default="margin",
                    help="margin = mean per-scene score minus the input-only L0 site at the same step")
    ap.add_argument("--min-gain", type=float, default=0.05,
                    help="required gain of the score over each control (AUROC / R2 / cos units)")
    ap.add_argument("--max-layer", type=int, default=36, help="exclude the head input (L40)")
    ap.add_argument("--min-pairs", type=int, default=10)
    ap.add_argument("--min-pair-corr", type=float, default=0.5)
    ap.add_argument("--baseline", type=Path, default=None, help="default: baseline_meta.csv next to --sweep")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sweep = pd.read_csv(args.sweep)
    store = Store(args.acts_dir)
    obj_df = object_table(args.labels_dir)
    obj_df = obj_df[obj_df.participant != "bystander"]        # same default as train_probes.py
    grid_df = grid_table(args.labels_dir, list(store.meta))
    bp = args.baseline or args.sweep.parent / "baseline_meta.csv"
    base = pd.read_csv(bp).set_index("var") if bp.exists() else pd.DataFrame()
    summary = []
    mean_json = lambda f: np.nanmean(list(json.loads(f).values())) if json.loads(f) else np.nan
    for var in args.vars or sorted(sweep["var"].unique()):
        pooling, task, cols, _ = VARS[var]
        metric = pl.PRIMARY[task]
        chance = 0.5 if task == "clf" else 0.0
        rows = sweep[(sweep["var"] == var) & (~sweep.site.isin(["L0", "ctrl"]))
                     & sweep.expert.isin(args.experts) & (sweep.layer <= args.max_layer)].reset_index(drop=True)
        if rows.empty:
            continue
        rows["fold_margins"] = fold_margins(rows, sweep)
        rows["mean_margin"] = rows.fold_margins.map(mean_json)
        rows["se_margin"] = rows.fold_margins.map(
            lambda f: np.std(list(json.loads(f).values()), ddof=1) / np.sqrt(len(json.loads(f)))
            if len(json.loads(f)) > 1 else np.nan)
        rows["mean_score"] = rows.fold_scores.map(mean_json)
        geo = float(base.loc[var, "fold_mean"]) if var in base.index and "fold_mean" in base else np.nan
        rows["control"] = np.nanmax(np.stack([
            rows.mean_score - rows.mean_margin,                 # L0 at same step, clipped at chance
            rows.get("shuffled_fold_mean", pd.Series(np.nan, index=rows.index)),
            np.full(len(rows), geo)]), 0)
        rows["gain_over_controls"] = rows.mean_score - rows.control
        # beats L0 (clipped at chance) in all held-out scenes but at most one
        rows["scenes_beating_L0"] = rows.fold_margins.map(lambda f: int(sum(v > 0 for v in json.loads(f).values())))
        rows["n_scenes"] = rows.fold_margins.map(lambda f: len(json.loads(f)))
        valid = rows[(rows.gain_over_controls >= args.min_gain)
                     & (rows.scenes_beating_L0 >= rows.n_scenes - 1)]
        rank_col = "mean_margin" if args.rank_by == "margin" else "mean_score"
        sel_score, picks = loso_selected(rows, "fold_margins" if args.rank_by == "margin" else "fold_scores")
        sel_margin, _ = loso_selected(rows, "fold_margins" if args.rank_by == "margin" else "fold_scores", "fold_margins")
        top = rows.loc[rows[rank_col].idxmax()]
        # the less biased estimate (selection made without the scored scene) must clear the
        # controls too; otherwise the winner's score is selection noise
        loso_gain = sel_score - float(np.nanmax([chance, geo, top.get("shuffled_fold_mean", np.nan)]))
        reason = None
        if valid.empty:
            reason = (f"no candidate site beats L0, shuffled labels and geometry-only by {args.min_gain} "
                      f"while beating L0 in >= n_scenes-1 held-out scenes")
        elif not loso_gain >= args.min_gain:
            reason = (f"loso_selected {metric} = {sel_score:.3f} does not beat the controls "
                      f"by {args.min_gain} (selection noise)")
        if args.key is not None:
            best = rows[rows.key == args.key].iloc[0]
        elif reason is not None:
            info = {"var": var, "task": task, "validated": False, "recommended": False, "reason": reason,
                    "best_candidate": top["key"], "best_mean_fold_" + metric: float(top.mean_score),
                    "geometry_only_" + metric: geo, "best_gain_over_controls": float(rows.gain_over_controls.max()),
                    "loso_selected_" + metric: sel_score}
            (args.out_dir / f"{var}.json").write_text(json.dumps(info, indent=1))
            for ext in ("npz",):
                (args.out_dir / f"{var}.{ext}").unlink(missing_ok=True)
            summary.append(info)
            print(f"{var:14s} NOT VALIDATED: {reason} (best {top['key']} {top.mean_score:.3f}, "
                  f"max gain over controls {rows.gain_over_controls.max():+.3f}, loso_selected {sel_score:.3f})")
            continue
        else:
            b = valid.loc[valid[rank_col].idxmax()]
            tol = b[rank_col] - (b.se_margin if np.isfinite(b.se_margin) else 0.0)
            ties = valid[valid[rank_col] >= tol]
            first = ties[ties.layer == ties.layer.min()]
            best = first.loc[first[rank_col].idxmax()]
        key = best["key"]
        feats = store.load(key, pooling)
        X, Y, groups, units, _ = assemble(var, feats, store.meta, obj_df, grid_df)
        rank = args.rank or len(cols)
        pp, model, R, h = pl.fit_full(X, Y, groups, task, args.n_components)
        U = pl.nullspace_directions(X, Y, groups, task, rank, args.n_components)
        rand = np.stack([pl.random_subspace(X.shape[1], U.shape[1], seed=s) for s in range(args.n_random)])
        np.savez_compressed(
            args.out_dir / f"{var}.npz", U=U.astype(np.float32), mean=pp.mean_, std=pp.std_,
            pca=pp.pca_.components_.astype(np.float32), coef=np.atleast_2d(model.coef_).astype(np.float32),
            intercept=np.atleast_1d(model.intercept_).astype(np.float32), readout=R.astype(np.float32),
            random_U=rand.astype(np.float32))
        step_info = next(iter(store.meta.values()))["step_info"]
        info = {
            "var": var, "task": task, "label_columns": cols, "key": key,
            "expert": best["expert"], "site": best["site"], "layer": int(best["layer"]),
            "step": int(best["step"]),
            "timestep": step_info.get(int(best["step"]), step_info.get(str(int(best["step"])), {})).get("timestep"),
            "pooling": pooling, "rank": int(U.shape[1]), "hparam": float(h),
            "pooled_" + metric: float(best[metric]), "shuffled_pooled_" + metric: float(best.get("shuffled_" + metric, np.nan)),
            "mean_fold_" + metric: float(best["mean_score"]), "margin_over_L0": float(best["mean_margin"]),
            "ranked_by": args.rank_by, "candidate_experts": args.experts, "validated": True,
            "controls": {"geometry_only": geo, "shuffled_fold_mean": float(best.get("shuffled_fold_mean", np.nan)),
                         "L0_same_step_clipped": float(best.mean_score - best.mean_margin)},
            "gain_over_controls": float(best.gain_over_controls),
            "scenes_beating_L0": f"{int(best.scenes_beating_L0)}/{int(best.n_scenes)}",
            "best_margin_key": top["key"], "best_margin": float(top.mean_margin),
            "fold_scores": json.loads(best.fold_scores),
            "loso_selected_" + metric: sel_score, "loso_selected_margin": sel_margin, "loso_picks": picks,
            "hook": ("forward PRE-hook on pipe.%s.blocks[%d] (residual stream entering the block, "
                     "after the ControlNet residual of the previous block)") %
                    ("dit" if best["expert"] == "hi" else "dit2", int(best["layer"]))
                    if int(best["layer"]) < 40 else
                    "forward PRE-hook on pipe.%s.head (output of the last block)" % ("dit" if best["expert"] == "hi" else "dit2"),
            "patch": "h_patched = h_orig + (h_cf - h_orig) @ U @ U.T, per token, at the same tokens "
                     "and denoising step; random control: replace U by random_U[i]",
            "n_samples": int(len(Y)),
        }
        # recommendation for patching: the held-out probe must track what the edits changed
        from check_patch import pair_summary, pair_table
        z = dict(np.load(args.out_dir / f"{var}.npz"))
        pt = pair_table(var, feats, store.meta, obj_df, grid_df, z, args.n_components)
        pt.to_csv(args.out_dir / f"{var}_pairs.csv", index=False)
        ps = pair_summary(pt)
        rec = (ps["n_pairs"] >= args.min_pairs and np.isfinite(ps["corr_heldout"])
               and ps["corr_heldout"] >= args.min_pair_corr)
        info.update(pair_check=ps, recommended=bool(rec),
                    recommend_rule=f"validated, >= {args.min_pairs} aligned factual/cf pairs and "
                                   f"corr(d_label, held-out d_readout) >= {args.min_pair_corr}")
        (args.out_dir / f"{var}.json").write_text(json.dumps(info, indent=1))
        summary.append({**info, **{"pair_" + k: v for k, v in ps.items()}})
        print(f"{var:14s} recommended={rec} pairs={ps['n_pairs']} corr_heldout={ps['corr_heldout']:.2f}")
        print(f"{var:14s} {key:14s} {metric}={best.mean_score:.3f} margin_over_L0={best['mean_margin']:+.3f} "
              f"gain_over_controls={best.gain_over_controls:+.3f} (best margin {top['key']} {top.mean_margin:+.3f}) "
              f"loso_selected={sel_score:.3f} rank={U.shape[1]}")
    pd.DataFrame(summary).drop(columns=["loso_picks", "controls", "fold_scores", "pair_check"], errors="ignore").to_csv(args.out_dir / "selected.csv", index=False)


if __name__ == "__main__":
    main()
