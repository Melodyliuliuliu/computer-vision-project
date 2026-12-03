"""
Layer x denoising-step sweep of linear probes, with baselines and controls.

For every recorded site-step (e.g. hi.L16@s5) and every target variable, a leave-one-scene-out
probe is trained (probe_lib.cross_validate). Alongside it:
  * shuffled-label control at the same site-step (labels permuted across units)
  * input-only baselines: the same probe on hi/lo.L0 (patchified noisy latent + image
    condition, before any transformer block) and on hi/lo.ctrl (ControlNet embedding of the
    force/mass control video). These are ordinary rows of the sweep and are drawn as
    reference lines in the figures.
  * geometry baseline ("meta"): the same probe on latent-frame index, is-trigger, box centre
    and size, and distance to the force point (grid: frame index and cell position) - no
    activations at all.

Targets (see make_labels.py):
  object x latent-frame samples ("obj" pooling)
    moved        clf   has the object been displaced by latent frame k
    speed        reg   log(1 + flow speed in the object's box)
    velocity     reg   (vx, vy) flow in the box
    direction    dir   (cos, sin) of the flow direction, only where speed > 0.5 px/frame;
                       ridge on (cos, sin), scored by mean cos(angle error) (0 = chance)
    will_move    clf   will this (non-trigger) object ever move - read from latent frame 0,
                       i.e. is the future collision outcome represented at the object
    contact      clf   does a non-trigger object start moving at latent frame k
  grid-cell x latent-frame samples ("grid" pooling, 6 x 13 cells)
    grid_speed   reg   log(1 + flow speed in the cell)
    grid_velocity reg  (vx, vy) flow in the cell

Usage:
    python experiments/probing/train_probes.py --acts-dir /var/tmp/$USER/goalforce/acts \
        --labels-dir /var/tmp/$USER/goalforce/labels --out-dir experiments/probing/results
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lib as pl  # noqa: E402

VARS = {
    # name: (pooling, task, label columns, row filter)
    "moved":         ("obj", "clf", ["moved"], None),
    "speed":         ("obj", "reg", ["log_speed"], None),
    "velocity":      ("obj", "reg", ["vx", "vy"], None),
    "direction":     ("obj", "dir", ["dir_cos", "dir_sin"], "dir_valid == 1"),
    "will_move":     ("obj", "clf", ["will_move"], "k == 0 and not is_trigger"),
    "contact":       ("obj", "clf", ["contact_k"], "k > 0 and not is_trigger"),
    "grid_speed":    ("grid", "reg", ["log_speed"], None),
    "grid_velocity": ("grid", "reg", ["vx", "vy"], None),
}
SITE_RE = re.compile(r"^(hi|lo)\.(L(\d+)|ctrl)@s(\d+)$")


def parse_key(key):
    m = SITE_RE.match(key)
    expert, site, layer, step = m.group(1), m.group(2), m.group(3), int(m.group(4))
    return {"expert": expert, "site": site, "layer": int(layer) if layer else -1, "step": step}


# --------------------------------------------------------------------------------------
# data assembly
# --------------------------------------------------------------------------------------
class Store:
    """Memory-mapped access to the per-generation activation files."""

    def __init__(self, acts_dir):
        import torch
        self.files = sorted(Path(acts_dir).glob("*.pt"))
        if not self.files:
            raise SystemExit(f"no activation files in {acts_dir}")
        self.meta, self.keys = {}, None
        for f in self.files:
            d = torch.load(f, map_location="cpu", mmap=True, weights_only=False)
            self.meta[d["meta"]["gen_id"]] = d["meta"]
            ks = set(d["feats"])
            self.keys = ks if self.keys is None else self.keys & ks
        self.keys = sorted(self.keys, key=lambda k: (parse_key(k)["step"], k))

    def load(self, key, pooling):
        import torch
        out = {}
        for f in self.files:
            d = torch.load(f, map_location="cpu", mmap=True, weights_only=False)
            out[d["meta"]["gen_id"]] = d["feats"][key][pooling].float().numpy()
        return out


def object_table(labels_dir):
    df = pd.read_csv(Path(labels_dir) / "object_frames.csv")
    df["log_speed"] = np.log1p(df["speed"])
    return df


def grid_table(labels_dir, gen_ids):
    z = np.load(Path(labels_dir) / "grid_flow.npz")
    rows = []
    for g in gen_ids:
        if g not in z:
            continue
        a = z[g]                                    # (F, gh, gw, 2)
        F, gh, gw, _ = a.shape
        kk, rr, cc = np.meshgrid(np.arange(F), np.arange(gh), np.arange(gw), indexing="ij")
        rows.append(pd.DataFrame({"gen_id": g, "k": kk.ravel(), "r": rr.ravel(), "c": cc.ravel(),
                                  "vx": a[..., 0].ravel(), "vy": a[..., 1].ravel()}))
    df = pd.concat(rows, ignore_index=True)
    df["log_speed"] = np.log1p(np.hypot(df.vx, df.vy))
    return df


def assemble(var, feats, meta, obj_df, grid_df, max_grid=15000, seed=0):
    """Return X, Y, groups, units for one target variable at one site-step."""
    pooling, task, cols, filt = VARS[var]
    Xs, rows = [], []
    if pooling == "obj":
        df = obj_df.query(filt) if filt else obj_df
        for g, sub in df.groupby("gen_id"):
            if g not in feats:
                continue
            idx = {o: i for i, o in enumerate(meta[g]["objects"])}
            sub = sub[sub.object.isin(idx)]
            Xs.append(feats[g][sub.object.map(idx).values, sub.k.values])
            rows.append(sub)
        df = pd.concat(rows)
        units = (df.gen_id + "|" + df.object).values
    else:
        df = grid_df.query(filt) if filt else grid_df
        df = df[df.gen_id.isin(feats)]
        if len(df) > max_grid:
            df = df.sample(max_grid, random_state=seed)
        for g, sub in df.groupby("gen_id"):
            Xs.append(feats[g][sub.k.values, sub.r.values, sub.c.values])
            rows.append(sub)
        df = pd.concat(rows)
        units = (df.gen_id + "|" + df.r.astype(str) + "_" + df.c.astype(str)).values
    X = np.concatenate(Xs)
    Y = df[cols].values.astype(np.float64)
    Y = Y[:, 0].astype(int) if task == "clf" else (Y[:, 0] if Y.shape[1] == 1 else Y)
    groups = df.gen_id.map(lambda g: meta[g]["scene_id"]).values
    return X, Y, groups, units, df


def meta_features(df, var):
    """Geometry-only baseline features (no activations)."""
    if VARS[var][0] == "obj":
        f = [df.k.values, df.k.values ** 2, df.is_trigger.astype(float).values,
             df.box_cx.values, df.box_cy.values, df.box_w.values, df.box_h.values, df.dist_force.values]
    else:
        f = [df.k.values, df.k.values ** 2, df.r.values, df.c.values]
    return np.stack(f, 1).astype(np.float32)


# --------------------------------------------------------------------------------------
# sweep
# --------------------------------------------------------------------------------------
def run_key(key, store, obj_df, grid_df, vars_, n_components, n_shuffle):
    info = parse_key(key)
    cache, rows, pp_cache = {}, [], {}
    for var in vars_:
        pooling, task, _, _ = VARS[var]
        if pooling not in cache:
            cache.clear()
            pp_cache.clear()
            cache[pooling] = store.load(key, pooling)
        X, Y, groups, units, _ = assemble(var, cache[pooling], store.meta, obj_df, grid_df)
        if task == "clf" and (len(np.unique(Y)) < 2 or min(np.bincount(Y)) < 5):
            continue
        m = pl.PRIMARY[task]
        res = pl.cross_validate(X, Y, groups, task, n_components, units=units, pp_cache=pp_cache)
        row = {"key": key, **info, "var": var, "task": task, **res.metrics,
               "fold_scores": json.dumps({f["group"]: f[m] for f in res.fold_metrics}),
               "fold_n_pos": json.dumps({f["group"]: f["n_pos"] for f in res.fold_metrics if "n_pos" in f}),
               "hparams": json.dumps([float(h) for h in res.hparams])}
        sh = [pl.cross_validate(X, Y, groups, task, n_components, units=units, shuffle_seed=s,
                                pp_cache=pp_cache) for s in range(n_shuffle)]
        sh_pooled = [r.metrics.get(m, np.nan) for r in sh]
        sh_fold = [np.mean([f[m] for f in r.fold_metrics]) if r.fold_metrics else np.nan for r in sh]
        row["shuffled_" + m] = float(np.mean(sh_pooled)) if sh else np.nan
        row["shuffled_sd"] = float(np.std(sh_pooled)) if len(sh) > 1 else np.nan
        row["shuffled_fold_mean"] = float(np.nanmean(sh_fold)) if sh else np.nan
        row["shuffled_fold_sd"] = float(np.nanstd(sh_fold)) if len(sh) > 1 else np.nan
        rows.append(row)
    return rows


def add_margins(res):
    """Primary score, mean of per-scene fold scores, and the margin over the input-only L0
    site at the same expert and step (what the transformer adds beyond its input)."""
    res = res.copy()
    nan = pd.Series(np.nan, index=res.index)
    res["pooled_score"] = np.select([res.task == "reg", res.task == "clf", res.task == "dir"],
                                    [res.get("r2", nan), res.get("auc", nan), res.get("cos_sim", nan)], np.nan)
    res["fold_mean"] = res.fold_scores.map(lambda f: np.nanmean(list(json.loads(f).values())) if json.loads(f) else np.nan)
    # headline score: mean over held-out scenes of the within-scene metric. Pooling out-of-fold
    # predictions across scenes mixes in per-scene offsets (e.g. AUROC below 0.5 at input sites)
    res["score"] = res["fold_mean"]
    # a below-chance baseline (negative R2 on a held-out scene) is no better than chance
    chance = res.task.map({"reg": 0.0, "dir": 0.0, "clf": 0.5})
    l0 = res.fold_mean.clip(lower=chance)[res.site == "L0"]
    l0.index = pd.MultiIndex.from_frame(res.loc[res.site == "L0", ["var", "expert", "step"]])
    res["margin_over_L0"] = [r.fold_mean - l0.get((r["var"], r.expert, r.step), np.nan) for _, r in res.iterrows()]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", type=Path, required=True)
    ap.add_argument("--labels-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=HERE / "results")
    ap.add_argument("--vars", nargs="*", default=list(VARS))
    ap.add_argument("--keys", default=None, help="regex to restrict site-steps")
    ap.add_argument("--n-components", type=int, default=256)
    ap.add_argument("--n-shuffle", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--include-bystanders", action="store_true",
                    help="also use non-event-graph objects (vases, cones); their box labels are "
                         "dominated by occlusion, so they are excluded by default as in object_timing.py")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    store = Store(args.acts_dir)
    obj_df = object_table(args.labels_dir)
    obj_df = obj_df[obj_df.gen_id.isin(store.meta)]
    if not args.include_bystanders:
        obj_df = obj_df[obj_df.participant != "bystander"]
    grid_df = grid_table(args.labels_dir, list(store.meta))
    keys = [k for k in store.keys if not args.keys or re.search(args.keys, k)]
    print(f"{len(store.meta)} generations, {len(keys)} site-steps, vars={args.vars}")

    os.environ.setdefault("OMP_NUM_THREADS", "4")
    from joblib import Parallel, delayed
    # per-site-step cache, so an interrupted sweep resumes (delete it after changing settings)
    cache_dir = args.out_dir / "_cache" / f"nc{args.n_components}_sh{args.n_shuffle}_by{int(args.include_bystanders)}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    def cached(k):
        f = cache_dir / f"{k}.json"
        if f.exists():
            rows = json.loads(f.read_text())
            if {r["var"] for r in rows} >= set(args.vars):
                return [r for r in rows if r["var"] in args.vars]
        rows = run_key(k, store, obj_df, grid_df, args.vars, args.n_components, args.n_shuffle)
        tmp = cache_dir / f".{k}.json.partial"
        tmp.write_text(json.dumps(rows, default=float))
        os.replace(tmp, f)
        return rows

    out = Parallel(n_jobs=args.jobs, verbose=5)(delayed(cached)(k) for k in keys)
    res = add_margins(pd.DataFrame([r for rs in out for r in rs]))

    # geometry-only baseline (independent of site-step; uses the first key only for row sets)
    base = []
    feats = {p: store.load(keys[0], p) for p in ("obj", "grid")}
    for var in args.vars:
        task = VARS[var][1]
        X, Y, groups, units, df = assemble(var, feats[VARS[var][0]], store.meta, obj_df, grid_df)
        if task == "clf" and (len(np.unique(Y)) < 2 or min(np.bincount(Y)) < 5):
            continue
        r = pl.cross_validate(meta_features(df, var), Y, groups, task, None, units=units)
        fs = {f["group"]: f[pl.PRIMARY[task]] for f in r.fold_metrics}
        base.append({"var": var, "task": task, "baseline": "meta", **r.metrics,
                     "fold_scores": json.dumps(fs), "fold_mean": float(np.mean(list(fs.values()))) if fs else np.nan})
    res.to_csv(args.out_dir / "sweep.csv", index=False)
    pd.DataFrame(base).to_csv(args.out_dir / "baseline_meta.csv", index=False)
    step_info = next(iter(store.meta.values()))["step_info"]
    (args.out_dir / "step_info.json").write_text(json.dumps(step_info, indent=1))
    print(f"wrote {args.out_dir/'sweep.csv'} ({len(res)} rows)")


if __name__ == "__main__":
    main()
