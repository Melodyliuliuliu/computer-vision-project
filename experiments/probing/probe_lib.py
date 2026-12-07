"""
Linear-probe library for Part C (RQ2: what physical information is linearly decodable
from Goal Force's internal activations).

Design choices, all driven by the small number of generations (35 videos, 4 scenes):

* Grouped cross-validation. Every sample carries a `group` (default: the CausalCascade
  scene). All frames, objects, seeds and both halves of a factual/counterfactual pair of
  a scene stay in the same fold, so a probe can never score by recognising the scene.
* Train-only preprocessing. Standardisation and PCA are fitted on the training fold only,
  then applied to the held-out fold.
* Strong regularisation. Ridge / L2-logistic with the penalty picked by an inner grouped
  CV on the training fold.
* Shuffled-label control. Labels are permuted across *units* (e.g. one object in one
  video) within each scene, not across individual samples, so autocorrelated frames of
  one unit stay together and each scene keeps its own label timing.

Everything here is plain numpy / scikit-learn and runs on CPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score

RIDGE_ALPHAS = (1e-1, 1e0, 1e1, 1e2, 1e3, 1e4, 1e5)
LOGREG_CS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


# --------------------------------------------------------------------------------------
# preprocessing
# --------------------------------------------------------------------------------------
@dataclass
class Preproc:
    """Standardise then (optionally) PCA. Fitted on training data only."""
    n_components: int | None = 256
    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None
    pca_: PCA | None = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float32)
        self.mean_ = X.mean(0)
        sd = X.std(0)
        # floor: near-constant dimensions (e.g. the control-signal embedding away from the
        # force blob) would otherwise be divided by ~0 and explode on a held-out scene
        self.std_ = np.maximum(sd, 0.05 * float(sd.mean()) + 1e-6)
        Z = (X - self.mean_) / self.std_
        k = self.n_components
        if k is not None:
            k = int(min(k, Z.shape[0] - 1, Z.shape[1]))
            self.pca_ = PCA(n_components=k, svd_solver="randomized", random_state=0).fit(Z)
        return self

    def transform(self, X):
        Z = (np.asarray(X, dtype=np.float32) - self.mean_) / self.std_
        return self.pca_.transform(Z) if self.pca_ is not None else Z

    def raw_directions(self, W):
        """Map probe weights W (k_pca, n_out) back to raw activation space (D, n_out).

        The readout of a raw activation h is  W^T P^T ((h - mean) / std)  where P is the
        PCA projection, so the raw-space readout vector is  (P W) / std.
        """
        W = np.atleast_2d(W.T).T if W.ndim == 1 else W
        V = self.pca_.components_.T @ W if self.pca_ is not None else W
        return V / self.std_[:, None]


# --------------------------------------------------------------------------------------
# probes
# --------------------------------------------------------------------------------------
def _inner_splits(groups, max_splits=3):
    """Grouped inner folds for hyper-parameter selection (falls back to 2-way split)."""
    ug = np.unique(groups)
    if len(ug) >= 2:
        k = min(max_splits, len(ug))
        perm = np.random.RandomState(0).permutation(ug)
        chunks = np.array_split(perm, k)
        return [(np.where(~np.isin(groups, c))[0], np.where(np.isin(groups, c))[0]) for c in chunks]
    n = len(groups)
    idx = np.random.RandomState(0).permutation(n)
    return [(idx[: n // 2], idx[n // 2:])]


def fit_probe(Z, y, task, groups=None):
    """Fit a ridge (task='reg') or logistic (task='clf') probe, penalty chosen by inner grouped CV."""
    y = np.asarray(y)
    if task == "dir":
        grid, make = RIDGE_ALPHAS, (lambda a: Ridge(alpha=a))
        score = lambda m, Zt, yt: metrics(yt, m.predict(Zt), "dir")["cos_sim"]
    elif task == "reg":
        grid, make = RIDGE_ALPHAS, (lambda a: Ridge(alpha=a))
        score = lambda m, Zt, yt: r2_score(yt, m.predict(Zt))
    else:
        grid = LOGREG_CS
        make = lambda c: LogisticRegression(C=c, max_iter=2000, class_weight="balanced")
        score = lambda m, Zt, yt: balanced_accuracy_score(yt, m.predict(Zt))
    best, best_s = grid[len(grid) // 2], -np.inf
    if groups is not None and len(grid) > 1:
        for h in grid:
            s = []
            for tr, va in _inner_splits(groups):
                if task == "clf" and len(np.unique(y[tr])) < 2:
                    continue
                s.append(score(make(h).fit(Z[tr], y[tr]), Z[va], y[va]))
            if s and np.mean(s) > best_s:
                best, best_s = h, np.mean(s)
    return make(best).fit(Z, y), best


def predict(model, Z, task):
    if task in ("reg", "dir"):
        return model.predict(Z)
    return model.predict_proba(Z)[:, 1]


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------
def metrics(y, pred, task):
    y, pred = np.asarray(y), np.asarray(pred)
    if task == "dir":                              # direction as (cos, sin)
        ang_t = np.arctan2(y[:, 1], y[:, 0])
        ang_p = np.arctan2(pred[:, 1], pred[:, 0])
        d = ang_t - ang_p
        return {"cos_sim": float(np.mean(np.cos(d))),
                "ang_err_deg": float(np.mean(np.degrees(np.abs(np.angle(np.exp(1j * d)))))),
                "n": int(len(y))}
    if task == "reg":
        # flatten: for 2-column targets (vx, vy) corrcoef would otherwise treat every ROW as a
        # variable and build an N x N matrix (segfaulted on the grid_velocity table)
        r = (np.corrcoef(y.ravel(), pred.ravel())[0, 1]
             if np.std(y) > 0 and np.std(pred) > 0 else np.nan)
        return {"r2": float(r2_score(y, pred)), "pearson": float(r), "n": int(len(y))}
    out = {"bal_acc": float(balanced_accuracy_score(y, pred >= 0.5)), "n": int(len(y)),
           "pos_rate": float(np.mean(y))}
    out["auc"] = float(roc_auc_score(y, pred)) if len(np.unique(y)) == 2 else np.nan
    return out


PRIMARY = {"reg": "r2", "clf": "auc", "dir": "cos_sim"}


# --------------------------------------------------------------------------------------
# cross-validation
# --------------------------------------------------------------------------------------
def permute_by_unit(y, units, rng, groups=None):
    """Shuffle labels across units: every sample of unit u gets the labels of unit pi(u).

    If groups are given, units are only permuted WITHIN their group (scene). Otherwise the
    held-out scene would receive labels pooled from all scenes, whose timing the probe can
    learn from training, which makes the control easier than the real task.
    Units of different length are matched by resampling the source unit's label sequence
    onto the target length (nearest index), so temporal structure is kept.
    """
    y = np.asarray(y)
    units = np.asarray(units)
    if groups is not None:
        out = np.empty_like(y)
        groups = np.asarray(groups)
        for g in np.unique(groups):
            m = groups == g
            out[m] = permute_by_unit(y[m], units[m], rng)
        return out
    uu = np.unique(units)
    src = rng.permutation(uu)
    out = np.empty_like(y)
    for u, s in zip(uu, src):
        ti = np.where(units == u)[0]
        si = np.where(units == s)[0]
        pick = si[np.round(np.linspace(0, len(si) - 1, len(ti))).astype(int)]
        out[ti] = y[pick]
    return out


@dataclass
class CVResult:
    metrics: dict
    oof_pred: np.ndarray
    fold_metrics: list = field(default_factory=list)
    hparams: list = field(default_factory=list)


def cross_validate(X, y, groups, task, n_components=256, units=None, shuffle_seed=None,
                   test_groups=None, pp_cache=None, min_fold_pos=5):
    """Leave-one-group-out CV with train-only preprocessing.

    shuffle_seed: if given, run the shuffled-label control: every unit's label sequence is
                  replaced by another unit's (permute_by_unit) for ALL samples, and the probe
                  is trained and scored on these permuted labels. Labels then carry no
                  information about the unit's activations beyond shared structure (e.g.
                  time-in-video), so the score is the floor the real probe must beat.
    test_groups:  if given, only these groups are used as held-out folds (all other
                  groups are always in training). To keep a test split untouched during
                  selection, pass only development data instead.
    min_fold_pos: classification folds are only scored if the held-out scene has at least
                  this many samples of each class (AUROC on 1-2 positives is noise).
    pp_cache:     optional dict reused across calls on the same X (e.g. the real run and its
                  shuffled controls). Preprocessing never sees labels, so each fold's
                  standardise+PCA is fitted once and reused.
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    groups = np.asarray(groups)
    if units is None:
        units = np.arange(len(y))
    if shuffle_seed is not None:
        y = permute_by_unit(y, units, np.random.RandomState(shuffle_seed), groups)
    y_train_all = y
    oof = np.full(y.shape, np.nan, dtype=np.float64)
    folds, hps = [], []
    held = np.unique(groups) if test_groups is None else np.asarray(test_groups)
    for g in held:
        te = groups == g
        tr = ~te
        if task == "clf" and (len(np.unique(y_train_all[tr])) < 2):
            continue
        ck = (X.shape, float(X[::97, ::31].sum()), str(g), n_components)
        if pp_cache is not None and ck in pp_cache:
            Ztr, Zte = pp_cache[ck]
        else:
            pp = Preproc(n_components).fit(X[tr])
            Ztr, Zte = pp.transform(X[tr]), pp.transform(X[te])
            if pp_cache is not None:
                pp_cache[ck] = (Ztr, Zte)
        # inner (penalty) folds: by group; with a single training group, by unit, never by
        # sample (adjacent frames of one object would leak and pick too weak a penalty)
        inner = groups[tr] if len(np.unique(groups[tr])) >= 2 else np.asarray(units)[tr]
        model, h = fit_probe(Ztr, y_train_all[tr], task, inner)
        oof[te] = predict(model, Zte, task)
        hps.append(h)
        if task != "clf":
            folds.append({"group": str(g), **metrics(y[te], oof[te], task)})
        elif min(np.sum(y[te] == 1), np.sum(y[te] == 0)) >= min_fold_pos:
            folds.append({"group": str(g), "n_pos": int(np.sum(y[te] == 1)),
                          **metrics(y[te], oof[te], task)})
    ok = ~np.isnan(oof).reshape(len(y), -1).any(1)
    m = metrics(y[ok], oof[ok], task) if ok.sum() > 2 else {}
    return CVResult(m, oof, folds, hps)


def fit_full(X, y, groups, task, n_components=256):
    """Fit preprocessing + probe on all given data (used after selection, for the subspace)."""
    pp = Preproc(n_components).fit(X)
    model, h = fit_probe(pp.transform(X), np.asarray(y), task, np.asarray(groups))
    W = model.coef_.T                                          # (k, n_out)
    if W.ndim == 1:
        W = W[:, None]
    return pp, model, pp.raw_directions(W), h


def nullspace_directions(X, y, groups, task, rank, n_components=256):
    """Iterative nullspace projection (INLP-style): returns an orthonormal raw-space basis
    (D, rank) of directions that linearly encode y. Each round fits a probe, takes its
    raw-space direction(s), orthonormalises them against the basis so far, projects them
    out of X and repeats."""
    X = np.asarray(X, dtype=np.float32).copy()
    basis = np.zeros((X.shape[1], 0), dtype=np.float64)
    while basis.shape[1] < rank:
        _, _, V, _ = fit_full(X, y, groups, task, n_components)
        V = V - basis @ (basis.T @ V)
        Q, R = np.linalg.qr(V)
        keep = np.abs(np.diag(R)) > 1e-8 * max(1.0, np.abs(R).max())
        Q = Q[:, keep][:, : rank - basis.shape[1]]
        if Q.shape[1] == 0:
            break
        basis = np.concatenate([basis, Q], 1)
        X = X - (X @ basis) @ basis.T
    return basis


def random_subspace(dim, rank, seed=0):
    """Uniform random orthonormal basis (dim, rank) - the same-rank control for patching."""
    A = np.random.RandomState(seed).randn(dim, rank)
    Q, _ = np.linalg.qr(A)
    return Q
