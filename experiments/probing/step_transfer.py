"""
Does a probe trained at one denoising step read the same variable at other steps?

B patches over a range of steps, so a subspace is only useful if it is stable across them.
For one variable and one block L, this trains a probe at step s (leave-one-scene-out) and
tests it at every step s' (same held-out scene) using the same expert's site L. The
diagonal of the result is the usual sweep score.

    python experiments/probing/step_transfer.py --acts-dir ... --labels-dir ... --var moved --layer 20
Writes results/step_transfer_<var>_L<layer>.{csv,png}.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lib as pl  # noqa: E402
from train_probes import VARS, Store, assemble, grid_table, object_table, parse_key  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", type=Path, required=True)
    ap.add_argument("--labels-dir", type=Path, required=True)
    ap.add_argument("--var", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--expert", default=None, help="restrict to one expert (hi / lo)")
    ap.add_argument("--out-dir", type=Path, default=HERE / "results")
    ap.add_argument("--n-components", type=int, default=256)
    args = ap.parse_args()
    pooling, task, _, _ = VARS[args.var]
    store = Store(args.acts_dir)
    obj_df = object_table(args.labels_dir)
    obj_df = obj_df[obj_df.participant != "bystander"]
    grid_df = grid_table(args.labels_dir, list(store.meta))
    keys = [k for k in store.keys if parse_key(k)["layer"] == args.layer
            and (args.expert is None or parse_key(k)["expert"] == args.expert)]
    data = {}
    for k in keys:
        X, Y, groups, _, _ = assemble(args.var, store.load(k, pooling), store.meta, obj_df, grid_df)
        data[k] = (X, Y, groups)
    scenes = np.unique(next(iter(data.values()))[2])
    S = pd.DataFrame(index=keys, columns=keys, dtype=float)
    for ktr in keys:
        Xtr_all, Y, groups = data[ktr]
        oof = {kte: np.full(Y.shape, np.nan) for kte in keys}
        for g in scenes:
            tr, te = groups != g, groups == g
            pp = pl.Preproc(args.n_components).fit(Xtr_all[tr])
            model, _ = pl.fit_probe(pp.transform(Xtr_all[tr]), Y[tr], task, groups[tr])  # inner CV by scene
            for kte in keys:
                oof[kte][te] = pl.predict(model, pp.transform(data[kte][0][te]), task)
        m = pl.PRIMARY[task]
        for kte in keys:                         # mean over held-out scenes, as in the sweep
            fs = []
            for g in scenes:
                te = groups == g
                if task == "clf" and min(np.sum(Y[te] == 1), np.sum(Y[te] == 0)) < 5:
                    continue
                fs.append(pl.metrics(Y[te], oof[kte][te], task)[m])
            S.loc[ktr, kte] = float(np.mean(fs)) if fs else np.nan
        print(ktr, " ".join(f"{v:.2f}" for v in S.loc[ktr]))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / f"step_transfer_{args.var}_L{args.layer}"
    S.to_csv(f"{stem}.csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1 + 0.6 * len(keys), 1 + 0.5 * len(keys)))
    im = ax.imshow(S.values.astype(float), cmap="viridis")
    lab = [k.split("@")[1] + "\n" + k.split(".")[0] for k in keys]
    ax.set_xticks(range(len(keys)), lab, fontsize=7)
    ax.set_yticks(range(len(keys)), lab, fontsize=7)
    for (i, j), v in np.ndenumerate(S.values.astype(float)):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="w")
    ax.set_xlabel("test step")
    ax.set_ylabel("train step")
    ax.set_title(f"{args.var} @ L{args.layer}: cross-step transfer\n({pl.PRIMARY[task]}, mean over held-out scenes)")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(f"{stem}.png", dpi=130)
    print(f"wrote {stem}.csv/.png")


if __name__ == "__main__":
    main()
