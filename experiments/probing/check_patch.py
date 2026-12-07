"""
Check that a subspace activation patch was applied correctly (helping B; part of C's brief).

The patch for an orthonormal basis U (D, r), at one hook site / step / token set:
    h_patched = h_orig + (h_cf - h_orig) @ U @ U.T
so that, up to bf16 precision,
    (1) h_patched @ U          == h_cf @ U            (subspace part comes from the counterfactual)
    (2) h_patched @ (I - UU^T) == h_orig @ (I - UU^T) (everything else is unchanged)
    (3) probe readout(h_patched) ~= readout(h_cf)     (for pooled features; the patch is linear
                                                       and pooling is a mean, so it commutes)
A no-change patch (h_cf = h_orig) must give h_patched == h_orig exactly.

Modes
  --selftest                       synthetic check of the formulas above
  --orig A.pt --cf B.pt --patched C.pt --subspace results/subspaces/<var>.npz
                                   check B's dumped activations (tensors (..., D), same tokens)
  --pair-demo --acts-dir DIR --subspace ...npz [--labels-dir ...] [--out pairs.csv]
                                   for every factual/counterfactual pair in DIR: does the
                                   HELD-OUT probe readout difference track the label difference,
                                   and how much of the readout difference does a U patch
                                   transfer vs random subspaces (simulated on pooled features)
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


def patch(h_orig, h_cf, U):
    """Replace the U-subspace component of h_orig with that of h_cf. Works for numpy or torch."""
    return h_orig + ((h_cf - h_orig) @ U) @ U.T


def load_subspace(path):
    z = np.load(path)
    info_p = Path(path).with_suffix(".json")
    info = json.loads(info_p.read_text()) if info_p.exists() else {}
    return z, info


def readout(h, z):
    """Probe output for raw activations h (N, D): PCA features -> linear (logit for clf)."""
    f = ((np.asarray(h, np.float64) - z["mean"]) / z["std"]) @ z["pca"].T
    return f @ z["coef"].T + z["intercept"]


def identity_errors(h_orig, h_cf, h_pat, U):
    U = np.asarray(U, np.float64)
    o, c, p = (np.asarray(a, np.float64).reshape(-1, U.shape[0]) for a in (h_orig, h_cf, h_pat))
    P = lambda a: a @ U
    Q = lambda a: a - (a @ U) @ U.T
    rel = lambda a, b: float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
    return {"subspace_matches_cf": rel(P(p), P(c)),
            "complement_matches_orig": rel(Q(p), Q(o)),
            "patch_changed_norm": rel(p, o)}


def selftest():
    rng = np.random.RandomState(0)
    D, r, N = 512, 2, 300
    from probe_lib import random_subspace
    U = random_subspace(D, r, 1)
    ho, hc = rng.randn(N, D), rng.randn(N, D)
    hp = patch(ho, hc, U)
    e = identity_errors(ho, hc, hp, U)
    assert e["subspace_matches_cf"] < 1e-10 and e["complement_matches_orig"] < 1e-10, e
    assert np.array_equal(patch(ho, ho, U), ho), "no-change patch must be the identity"
    # bf16 round-trip should stay well below 1e-2
    import torch
    t = lambda a: torch.tensor(a, dtype=torch.bfloat16)
    hp16 = patch(t(ho), t(hc), t(U)).float().numpy()
    e16 = identity_errors(ho, hc, hp16, U)
    print("float64:", e, "\nbf16:   ", e16)
    print("selftest OK")


def pair_table(var, feats, meta, obj_df, grid_df, z=None, n_components=256):
    """Factual/counterfactual pairs at one site-step (feats: gen_id -> pooled features).

    Rows (object x frame, or grid cell x frame) present in both halves of a pair are aligned.
    Per pair:
      d_label     mean label, cf minus factual
      d_heldout   mean probe readout, cf minus factual, from leave-one-scene-out predictions
                  (both halves of a pair are in the same scene, so neither was trained on):
                  this is the evidence that the probe tracks what the edit changed
      d_insample, U_frac, rand_frac  (if z, the exported subspace, is given) the refitted probe's
                  readout difference, and the fraction of it a U patch / random patch transfers.
                  U_frac is ~1 by construction when U contains the readout direction.
    Readouts are predictions (regression) or logits (classification), first output.
    """
    import probe_lib as pl
    from train_probes import VARS, assemble
    _, task, _, _ = VARS[var]
    pooling = VARS[var][0]
    X, Y, groups, units, df = assemble(var, feats, meta, obj_df, grid_df, max_grid=10 ** 9)
    oof = pl.cross_validate(X, Y, groups, task, n_components, units=units).oof_pred
    oof = np.asarray(oof, np.float64).reshape(len(X), -1)[:, 0]
    if task == "clf":
        p = np.clip(oof, 1e-6, 1 - 1e-6)
        oof = np.log(p / (1 - p))
    Y1 = np.asarray(Y, np.float64).reshape(len(X), -1)[:, 0]
    ids = (df.object if pooling == "obj" else df.r.astype(str) + "_" + df.c.astype(str)).values
    index = {}
    for i, (g, u, k) in enumerate(zip(df.gen_id.values, ids, df.k.values)):
        index.setdefault(g, {})[(u, k)] = i
    pairs = {}
    for g, m in meta.items():                 # pairs and roles are stored in each .pt's meta
        for p_ in m["pairs"]:
            pairs.setdefault(p_, {})[m["role"]] = g
    out = []
    for pid, d in sorted(pairs.items()):
        gf, gc = d.get("factual"), d.get("cf")
        if gf not in index or gc not in index:
            continue
        common = sorted(set(index[gf]) & set(index[gc]))
        if len(common) < 3:
            continue
        io = np.array([index[gf][c] for c in common])
        ic = np.array([index[gc][c] for c in common])
        row = {"pair": pid, "n": len(common), "d_label": float(Y1[ic].mean() - Y1[io].mean()),
               "d_heldout": float(oof[ic].mean() - oof[io].mean())}
        if z is not None:
            ho, hc = X[io].astype(np.float64), X[ic].astype(np.float64)
            r = lambda h: readout(h, z)[:, 0].mean()
            ro, rc = r(ho), r(hc)
            dr = rc - ro
            ok = abs(dr) > 1e-9
            row.update(d_insample=float(dr),
                       U_frac=float((r(patch(ho, hc, z["U"].astype(np.float64))) - ro) / dr) if ok else np.nan,
                       rand_frac=float(np.mean([(r(patch(ho, hc, R.astype(np.float64))) - ro) / dr
                                                for R in z["random_U"]])) if ok else np.nan)
        out.append(row)
    return pd.DataFrame(out)


def pair_summary(t):
    """corr(d_label, d_heldout) across pairs, and sign agreement on the larger half of edits."""
    if len(t) < 3 or t.d_label.std() == 0:
        return {"n_pairs": int(len(t)), "corr_heldout": np.nan, "sign_agree_heldout": np.nan}
    big = t[t.d_label.abs() >= t.d_label.abs().median()]
    s = {"n_pairs": int(len(t)),
         "corr_heldout": float(np.corrcoef(t.d_label, t.d_heldout)[0, 1]),
         "sign_agree_heldout": float((np.sign(big.d_label) == np.sign(big.d_heldout)).mean())}
    if "d_insample" in t:
        s.update(corr_insample=float(np.corrcoef(t.d_label, t.d_insample)[0, 1]),
                 median_U_frac=float(t.U_frac.median()), median_rand_frac=float(t.rand_frac.median()))
    return s


def pair_demo(acts_dir, sub_path, labels_dir):
    import torch
    from train_probes import grid_table, object_table
    z, info = load_subspace(sub_path)
    key, pooling, var = info["key"], info["pooling"], info["var"]
    feats, meta = {}, {}
    for f in sorted(Path(acts_dir).glob("*.pt")):
        d = torch.load(f, map_location="cpu", mmap=True, weights_only=False)
        feats[d["meta"]["gen_id"]] = d["feats"][key][pooling].float().numpy()
        meta[d["meta"]["gen_id"]] = d["meta"]
    obj_df = object_table(labels_dir)
    obj_df = obj_df[obj_df.participant != "bystander"]
    grid_df = grid_table(labels_dir, list(meta))
    t = pair_table(var, feats, meta, obj_df, grid_df, z)
    print(f"{var} at {key} ({pooling})")
    if len(t):
        print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(json.dumps(pair_summary(t), indent=1))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--pair-demo", action="store_true")
    ap.add_argument("--acts-dir", type=Path)
    ap.add_argument("--orig", type=Path)
    ap.add_argument("--cf", type=Path)
    ap.add_argument("--patched", type=Path)
    ap.add_argument("--subspace", type=Path)
    ap.add_argument("--labels-dir", type=Path, default=HERE / "results" / "labels")
    ap.add_argument("--out", type=Path, default=None, help="pair-demo: write the table as csv")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.pair_demo:
        t = pair_demo(args.acts_dir, args.subspace, args.labels_dir)
        if args.out is not None and len(t):
            t.to_csv(args.out, index=False)
        return
    import torch
    z, info = load_subspace(args.subspace)
    ld = lambda p: torch.load(p, map_location="cpu").float().numpy()
    ho, hc, hp = ld(args.orig), ld(args.cf), ld(args.patched)
    e = identity_errors(ho, hc, hp, z["U"])
    print(json.dumps(e, indent=1))
    ok = e["subspace_matches_cf"] < 2e-2 and e["complement_matches_orig"] < 2e-2
    print("PATCH OK" if ok else "PATCH MISMATCH (tolerance 2e-2 for bf16)")


if __name__ == "__main__":
    main()
