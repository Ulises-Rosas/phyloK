"""Chained phylogenetic regressions for incomplete trait matrices."""

import importlib

import numpy as np

from phyloK.alpha_beta_weighting import split_data_idx
from phyloK.block_cross_validation import k_fold_cv_weigthed
from phyloK.tree_solve import get_scaled_tree, get_training_tree


RESPONSE_TYPES = {
    "logistic": "Logistic",
    "multinomial": "Multinomial",
    "continuous": "PhyloKernel",
    "ordinal": "PhyloKernel",
}
RESPONSE_METRIC = {
    "logistic": "log_loss",
    "multinomial": "log_loss",
    "continuous": "rmse",
    "ordinal": "rmse",
}
DEFAULT_SEED = 12038
MODEL_MODULE = "phyloK.phyloK_v2"
params = {
    'lam':   np.logspace(-12, 3, 100, base=2),
    'gamma': np.logspace(-15, 4, 100, base=2)
}


def nearest_neighbor_mean(y_train, distances, k=3):
    """Average the observed responses of the k closest taxa to each query."""
    neighbors = np.argsort(distances, axis=1)[:, :k]
    return y_train[neighbors].mean(axis=1)


def get_model_class(response_type="logistic", model_module=MODEL_MODULE):
    module = importlib.import_module(model_module)
    return getattr(module, RESPONSE_TYPES[response_type.lower()])


def init_imputation(X_obs, obs_idx, mis_idx, use_ALS=False, lambda1=4, lambda2=4,
                    als_epochs=4, als_tol=0.001, seed=DEFAULT_SEED, *,
                    distances=None, k=3, als_rank=None):
    """Fill missing entries with phylogenetic neighbor means or optional ALS."""

    X_cur = X_obs.copy()

    if use_ALS and any(len(rows) for rows in mis_idx.values()):
        from phyloK.LRMF import ALS

        rank = als_rank or min(X_obs.shape[0], int(np.sqrt(X_obs.shape[1])))
        options = dict(k=rank, lam1=lambda1, lam2=lambda2, nan_value=np.nan,
                       epsilon=als_tol, max_epochs=als_epochs, rng=np.random.default_rng(seed))
        A, B = ALS(X_obs, **options)
        X_als = A @ B
        for cols, rows in mis_idx.items():
            X_cur[np.ix_(rows, cols)] = X_als[np.ix_(rows, cols)]
        return X_cur

    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    for cols, rows in mis_idx.items():
        if not len(rows):
            continue
        if distances is None:
            raise ValueError("Phylogenetic distances are required for nearest-neighbor initialization")
        donors = np.asarray(obs_idx[cols], dtype=int)
        values = X_obs[np.ix_(donors, cols)]
        observed = np.isfinite(values).all(axis=1)
        if not observed.any():
            raise ValueError(f"Columns {cols} have no observed taxa for nearest-neighbor initialization")
        X_cur[np.ix_(rows, cols)] = nearest_neighbor_mean(
            values[observed], distances[np.ix_(rows, donors[observed])], k,
        )

    return X_cur


def iteration_change(A_curr, A_prev, cont_cols, cat_groups, row_idx=None, eps=1e-12,
                     fallback_variances=None):
    """Compare normalized RMSE, class flips and probability changes by trait."""
    def sub(A, cols):
        if row_idx is None:
            return A[:, list(cols)]
        return A[np.ix_(np.asarray(row_idx[cols], dtype=int), list(cols))]

    out = {"cont": {}, "cat_flip": {}, "cat_tv": {}}

    for cols in cont_cols:
        Ac, Ap = sub(A_curr, cols), sub(A_prev, cols)
        if not len(Ac):
            continue
        d = Ac - Ap
        variance = Ap.var()
        if variance <= eps and fallback_variances is not None:
            variance = fallback_variances[cols]
        out["cont"][cols] = np.sqrt(np.mean(d**2) / (variance + eps))

    for cols in cat_groups:
        Pc, Pp = sub(A_curr, cols), sub(A_prev, cols)
        if not len(Pc):
            continue
        if len(cols) == 1:
            # binary: one column with P(y = 1); the total variation of a
            # Bernoulli is |p - q| and a flip is a change of side of 0.5
            p, q = Pc[:, 0], Pp[:, 0]
            out["cat_flip"][cols] = np.mean((p >= 0.5) != (q >= 0.5))
            out["cat_tv"][cols] = np.mean(np.abs(p - q))
        else:
            out["cat_flip"][cols] = np.mean(Pc.argmax(1) != Pp.argmax(1))
            out["cat_tv"][cols] = 0.5 * np.mean(np.abs(Pc - Pp).sum(1))

    def mean(d):
        return float(np.mean(list(d.values()))) if d else 0.0

    out["mean_cont"] = mean(out["cont"])
    out["mean_flip"] = mean(out["cat_flip"])
    out["mean_tv"] = mean(out["cat_tv"])
    return out


class ConvergenceMonitor:
    """Stop on tolerance, increasing change with patience, or the epoch limit."""
    def __init__(self, tol_cont=1e-3, tol_cat=5e-3, patience=1, max_iter=50, eps=1e-12):
        self.tol_cont, self.tol_cat = tol_cont, tol_cat
        self.patience, self.max_iter = patience, max_iter
        self.eps = eps
        self.history, self.best, self.bad = [], None, 0
        self.best_epoch = None
        self.returned_epoch = 0
        self.validation_predictions = None
        self.stop_reason = ""

    def update(self, A_curr, A_prev, cont_cols, cat_groups, row_idx):
        # Only the imputed rows of each variable change between epochs.
        c = iteration_change(A_curr, A_prev, cont_cols, cat_groups, row_idx=row_idx, eps=self.eps)
        self.history.append(c)
        change = c["mean_cont"] + c["mean_tv"]
        if self.best is None or change <= self.best[0]:
            self.best = (change, A_curr.copy())
            self.best_epoch = len(self.history)
            self.bad = 0
        else:
            self.bad += 1

        if c["mean_cont"] <= self.tol_cont and max(c["mean_flip"], c["mean_tv"]) <= self.tol_cat:
            return True, "converged"
        if self.bad > self.patience:
            return True, "change increasing"
        if len(self.history) >= self.max_iter:
            return True, "max_epochs reached"
        return False, ""


def validation_split(X, var_types, weights, test_fraction, seed=DEFAULT_SEED):
    """Draw one fixed, tree-weighted holdout from each trait's observed rows."""
    if not 0 < test_fraction < 1:
        raise ValueError("--test-fraction must be at least zero and less than one")
    rng = np.random.default_rng(seed)
    val_idx = {}
    for cols in var_types:
        observed = np.flatnonzero(np.isfinite(X[:, cols]).all(axis=1))
        count = int(test_fraction * len(observed))
        if not count:
            continue
        probabilities = np.asarray(weights, dtype=float)[observed]
        probabilities /= probabilities.sum()
        selected, _ = split_data_idx(count, probabilities, rng)
        val_idx[cols] = np.sort(observed[selected])
    if not val_idx:
        raise ValueError("No observed values would be held out. Increase --test-fraction or use 0 to disable validation")
    return get_X_val(X, val_idx), val_idx


def get_X_val(X_cur, val_idx, shape=None):
    """Pack held-out rows by trait, padding shorter columns with NaN."""
    if shape is None:
        shape = (max(map(len, val_idx.values())), X_cur.shape[1])
    X_val_cur = np.full(shape, np.nan)
    for cols, rows in val_idx.items():
        X_val_cur[:len(rows), cols] = X_cur[np.ix_(rows, cols)]
    return X_val_cur


def get_val_err(X_cur, X_val, val_idx, cont_cols, cat_groups, eps=1e-12,
                fallback_variances=None):
    X_val_cur = get_X_val(X_cur, val_idx, X_val.shape)
    rows = {cols: np.flatnonzero(np.isfinite(X_val[:, cols]).all(axis=1)
                                & np.isfinite(X_val_cur[:, cols]).all(axis=1))
            for cols in cont_cols + cat_groups}
    if not any(len(indices) for indices in rows.values()):
        return None
    c = iteration_change(X_val_cur, X_val, cont_cols, cat_groups, row_idx=rows, eps=eps,
                         fallback_variances=fallback_variances)
    return c["mean_cont"] + c["mean_tv"]


def order_columns(mis_idx):
    """Update the variables with the most missing rows first, retaining order on ties."""
    return sorted(mis_idx.items(), key=lambda item: len(item[1]), reverse=True)


def prune_cv_candidates(candidates, mean_errors):
    """Keep sampled combinations within the bounds of the ten best distinct sets."""
    order = np.argsort(mean_errors, kind="stable")
    ranked = candidates[order[np.isfinite(mean_errors[order])]]
    if not len(ranked):
        return np.unique(candidates, axis=0)

    _, first = np.unique(ranked, axis=0, return_index=True)
    top = ranked[np.sort(first)[:10]]
    lower, upper = top.min(axis=0), top.max(axis=0)
    inside = np.all((candidates >= lower) & (candidates <= upper), axis=1)
    return np.unique(candidates[inside], axis=0)


def epoch_missPhyloK(X_cur, T, names, nodes, obs_idx, S, var_types,
                    folds=5, sample=50, cores=5, seed=DEFAULT_SEED, epoch=0,
                    model_module=MODEL_MODULE, model_max_iter=100,
                    cv_tol=1e-3, fit_tol=1e-6, verbose=True, cv_history=None):
    if cv_history is None:
        cv_history = {}

    for cols, test_idx in S:
        if len(test_idx) == 0:
            continue
        kind = var_types[cols]
        train_idx = obs_idx[cols]
        n = len(train_idx)
        if verbose:
            print(f"epoch: {epoch}, variable type: {kind}, columns: {list(cols)}")

        y_train = X_cur[np.ix_(train_idx, cols)]
        if np.all(y_train == y_train[0]):
            X_cur[np.ix_(test_idx, cols)] = y_train[0]
            continue
        if n // folds < 2:
            raise ValueError(f"Columns {cols} have {n} observed tips for {folds} folds. "
                             "Each fold needs at least two tips. Use --max-epochs 0 for initialization only")
        if kind != "multinomial":
            y_train = y_train.ravel()

        X_minus = np.delete(X_cur, cols, axis=1)
        X_train, X_test = X_minus[train_idx], X_minus[test_idx]
        offset, scale = X_train.mean(0), X_train.std(0)
        scale[scale == 0] = 1.0
        X_train = (X_train - offset) / scale
        X_test = (X_test - offset) / scale
        T_train = T[np.ix_(train_idx, train_idx)]
        T_test_train = T[np.ix_(test_idx, train_idx)]

        spps_train = names[train_idx]
        tree_train = get_training_tree(nodes, spps_train)
        # Zero-length edges make the recursive OU precision singular.
        if any(node.branch_length == 0 for node in tree_train[0] if node.ancestor is not None):
            tree_train = None
        model = get_model_class(kind, model_module)(max_iter=model_max_iter, tol=cv_tol, verbose=verbose)
        model.memory_qn = n

        W_train = np.full(n, 1 / n)
        candidates = None
        if epoch >= 3 and cols in cv_history:
            candidates = prune_cv_candidates(*cv_history[cols])
            if verbose:
                print(f"CV candidates after pruning for columns {list(cols)}: {len(candidates)}")

        best, evaluated, mean_errors = k_fold_cv_weigthed(
            X_train, y_train, T_train, model, W_train, params,
            folds=folds, sample=sample, verbose=False, seed=seed, cores=cores,
            nodes=tree_train[0] if tree_train else None, leaves=spps_train, metric=RESPONSE_METRIC[kind],
            candidates=candidates, return_scores=True,
        )
        cv_history[cols] = evaluated, mean_errors
        model.set_params(**best)

        model.tol = fit_tol
        model.verbose = verbose
        model.set_training_tree(tree_train, spps_train)
        model.do_agop = X_train.shape[1] > 0
        model.fit(X_train, y_train, T_train)
        model.do_corr = True

        if kind in ("logistic", "multinomial"):
            pred = model.predict_proba(X_test, T_test_train)
        else:
            pred = model.predict(X_test, T_test_train)
        if kind == "multinomial":
            X_cur[np.ix_(test_idx, cols)] = pred
        else:
            X_cur[test_idx, cols[0]] = pred


def numeric_matrix(values, nan_char=""):
    """Convert a numeric batch, including a user-specified missing token."""
    values = np.asarray(values)
    if values.dtype.kind in "OUS":
        values = np.where(np.asarray(values, dtype=str) == nan_char, np.nan, values.astype(object))
    result = np.array(values, dtype=float, copy=True)
    if nan_char:
        try:
            marker = float(nan_char)
        except ValueError:
            pass  # A text token cannot occur in a numeric array.
        else:
            result[result == marker] = np.nan
    if np.isinf(result).any():
        raise ValueError("Trait values must be finite or marked as missing")
    return result


def _trait_indices(X, var_types, obs_idx, mis_idx, val_idx):
    """Find training and imputation rows for each trait and mask X in place.

    Each row represents a taxon. Column 0 is mass, and columns 1 and 2
    jointly encode habitat. All row and column indices start at zero.

    >>> X = np.array([[12.,    0.    , 1.],
    ...               [np.nan, 1.    , 0.],
    ...               [8.,     np.nan, 1.],
    ...               [10.,    0.    , 1.]])
    >>> var_types = {(0,): "continuous", (1, 2): "multinomial"}
    >>> mis_idx = {(0,): [], (1, 2): [3]}
    >>> val_idx = {(1, 2): [0]}
    >>> observed, missing = _trait_indices(X, var_types, None, mis_idx, val_idx)
    >>> observed
    {(0,): array([0, 2, 3]), (1, 2): array([1])}
    >>> missing
    {(0,): array([1]), (1, 2): array([0, 2, 3])}
    >>> X
    array([[12., nan, nan],
           [nan,  1.,  0.],
           [ 8., nan, nan],
           [10., nan, nan]])
    """
    # 1. Store row indices by trait. A taxon can supply an observed mass
    # even when its habitat needs imputation, as row 2 does here.
    observed, missing = {}, {}
    for cols in var_types:
        # cols = (0,)
        
        # 2. Check each row across all columns of this trait. For habitat,
        # row 2 has one missing indicator, so the whole label is unknown.
        # The initial mask is [False, False, True, False].
        mask = np.isnan(X[:, cols]).any(axis=1)
        # 3. Include rows explicitly marked missing by the batch, even if
        # they still contain numbers. For habitat this adds row 3.
        if mis_idx is not None:
            mask[np.asarray(mis_idx[cols], dtype=int)] = True
        # 4. Hide the observed values reserved for validation. Adding row 0
        # gives [True, False, True, True] for habitat. The empty default
        # leaves mass unchanged because it has no validation rows.
        if val_idx is not None:
            mask[np.asarray(val_idx.get(cols, []), dtype=int)] = True
        # 5. Start with all taxa or the batch's eligible training rows.
        # ~mask[rows] keeps only unmasked candidates in their original order.
        rows = np.arange(len(X)) if obs_idx is None else np.asarray(obs_idx[cols], dtype=int)
        observed[cols] = rows[~mask[rows]]
        # 6. flatnonzero returns the positions of True entries. For habitat
        # we must predict rows [0, 2, 3], leaving row 1 as the only donor.
        missing[cols] = np.flatnonzero(mask)
        if not len(observed[cols]):
            raise ValueError(f"Columns {cols} have no observed values")
        # 7. np.ix_ selects every combination of masked rows and trait
        # columns. Clearing both habitat indicators prevents initialization
        # and fitting from seeing a partial label or a held-out answer.
        X[np.ix_(missing[cols], cols)] = np.nan
    return observed, missing


def impute(X_obs, X_val=None, obs_idx=None, mis_idx=None, val_idx=None, var_types=None,
           use_ALS=False, names=None, lambda1=0.1, lambda2=0.1,
           max_epochs=1, tree_file=None, folds=2, sample=5, cores=5, seed=DEFAULT_SEED,
           tol_cont=1e-3, tol_cat=5e-3, patience=1, eps=1e-12,
           als_epochs=4, als_tol=0.001, als_rank=None, verbose=True, *, k=3,
           nan_char="", hard_categories=False, **fit_options):
    """Impute a numeric matrix, returning the fit, convergence monitor and validation errors.

    Each tuple of column indices in var_types names one trait. One-hot groups
    are fitted jointly. Without validation targets the error history is empty.
    """
    X_obs = numeric_matrix(X_obs, nan_char)
    if X_obs.ndim != 2 or not X_obs.size:
        raise ValueError("Expected a nonempty matrix of taxa by traits")
    if var_types is None:
        var_types = {(i,): "continuous" for i in range(X_obs.shape[1])}
    if use_ALS and als_rank is not None and not 1 <= als_rank <= min(X_obs.shape):
        raise ValueError(f"ALS rank must be between 1 and {min(X_obs.shape)}")
    obs_idx, mis_idx = _trait_indices(X_obs, var_types, obs_idx, mis_idx, val_idx)
    ordered = order_columns({cols: rows for cols, rows in mis_idx.items() if len(rows)})
    T = nodes = None
    if ordered and (not use_ALS or max_epochs > 0):
        if tree_file is None or names is None:
            raise ValueError("Supply a tree file and taxon names for phylogenetic imputation")
        names = np.asarray(names, dtype=str)
        if names.shape != (len(X_obs),) or len(set(names)) != len(names):
            raise ValueError("Supply one unique taxon name per matrix row")
        T, nodes = get_scaled_tree(tree_file, names)

    X_cur = init_imputation(
        X_obs, obs_idx, mis_idx, use_ALS=use_ALS, lambda1=lambda1, lambda2=lambda2,
        als_epochs=als_epochs, als_tol=als_tol, als_rank=als_rank, seed=seed, distances=T, k=k,
    )
    mon = ConvergenceMonitor(tol_cont=tol_cont, tol_cat=tol_cat, patience=patience,
                             max_iter=max_epochs, eps=eps)
    cat_groups = [cols for cols, kind in var_types.items() if kind in ("logistic", "multinomial")]
    cont_cols = [cols for cols in var_types if cols not in cat_groups]
    val_errors = []
    if X_val is not None and val_idx:
        X_val = numeric_matrix(X_val, nan_char)
        # A small holdout can have a single value or a single ordinal level.
        fallback_variances = {}
        for cols in cont_cols:
            variance = X_obs[np.ix_(obs_idx[cols], cols)].var()
            fallback_variances[cols] = variance if variance > eps else 1.0

    def record_validation(epoch):
        if X_val is not None and val_idx and len(X_val):
            error = get_val_err(X_cur, X_val, val_idx, cont_cols, cat_groups, eps=eps,
                                fallback_variances=fallback_variances)
            if error is None:
                return
            val_errors.append(error)
            if verbose:
                print(f"epoch: {epoch}, validation error: {error:.6g}", flush=True)

    record_validation(0)
    cv_history = {}
    if not ordered:
        mon.stop_reason = "no missing entries"
    elif max_epochs == 0:
        mon.stop_reason = "initialization only"
    else:
        for epoch in range(1, max_epochs + 1):
            X_prev = X_cur.copy()
            epoch_missPhyloK(
                X_cur, T, names, nodes, obs_idx, ordered, var_types,
                folds=2 if epoch == 1 else folds, sample=10 if epoch == 1 else sample,
                cores=cores, seed=seed, epoch=epoch, verbose=verbose,
                cv_history=cv_history, **fit_options,
            )
            stop, reason = mon.update(X_cur, X_prev, cont_cols, cat_groups, mis_idx)
            record_validation(epoch)
            if stop:
                X_cur = mon.best[1].copy()
                mon.returned_epoch = mon.best_epoch
                mon.stop_reason = reason
                break

    if not np.isfinite(X_cur).all():
        raise ValueError("Imputation produced nonfinite values")
    if val_errors:
        # Keep the probabilities used for scoring even when hard categories are requested.
        mon.validation_predictions = get_X_val(X_cur, val_idx, X_val.shape)
    if hard_categories:
        for cols in cat_groups:
            index = np.ix_(mis_idx[cols], cols)
            values = X_cur[index]
            if len(cols) == 1:
                X_cur[index] = values >= 0.5
            else:
                X_cur[index] = np.eye(len(cols))[values.argmax(axis=1)]
    return X_cur, mon, val_errors
