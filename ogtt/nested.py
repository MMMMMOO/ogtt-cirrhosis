"""Nested choice of predictor ranking, classifier and predictor count.

One prediction matrix has rows ordered by method, classifier, then size.
The matrices stay in memory. Only fold-level choices and summary statistics
leave run_screen().
"""
from collections import defaultdict
import warnings

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .development import (MAX_K, TOP_K, _classifiers, _rfe_ranking, _xgboost,
                          screen_features_training)
from .model import FOLDS, REPEATS, SEED, QuantileClipper, splits

METHODS = ("LASSO", "RF-RFE", "XGBoost", "Consensus")
MODELS = ("Logistic Regression", "Random Forest", "SVM-RBF", "XGBoost", "LightGBM")
COMBOS = tuple((m, c) for m in METHODS for c in MODELS)
GRID = len(COMBOS) * MAX_K
SCOPES = (("free", MAX_K), ("cap", TOP_K))
METRICS = ["AUC", "Brier", "average_precision"]


def auc(y, scores):
    """Mann–Whitney AUC for each row with average ranks for tied scores."""
    y = np.asarray(y)
    n = int(y.sum())
    if not 0 < n < len(y) or scores.shape[1] != len(y) or not np.isfinite(scores).all():
        raise ValueError("Expected complete scores and both outcome classes.")
    ranks = rankdata(scores, method="average", axis=1)
    return (ranks[:, y == 1].sum(axis=1) - n * (n + 1) / 2) / (n * (len(y) - n))


def rankers(x, y, seed):
    cols = list(x.columns)
    if len(cols) < MAX_K:
        raise ValueError("Each inner and outer training fold needs 30 screened predictors.")
    data = SimpleImputer(strategy="median").fit_transform(x)
    univariate = np.abs(auc(y.to_numpy(), data.T) - 0.5)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", ConvergenceWarning)
        lasso = LogisticRegressionCV(
            Cs=np.logspace(-3, 1, 10),
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=seed),
            penalty="l1", solver="saga", scoring="roc_auc", class_weight="balanced",
            max_iter=5000, random_state=seed, refit=True, n_jobs=1,
        ).fit(StandardScaler().fit_transform(data), y)
    warnings_count = sum(issubclass(w.category, ConvergenceWarning) for w in captured)
    ls = np.abs(lasso.coef_[0])
    xs = _xgboost(seed, y, selection=True).fit(data, y).feature_importances_

    def ranks(scores, eps):
        def key(j):
            if scores[j] > eps:
                return 0, -float(scores[j]), cols[j]
            return 1, -float(univariate[j]), cols[j]

        return [cols[j] for j in sorted(range(len(cols)), key=key)[:MAX_K]]

    orders = [ranks(ls, 1e-10), _rfe_ranking(x, y, seed)[:MAX_K], ranks(xs, 0.0)]
    votes = defaultdict(list)
    for features in orders:
        for j, name in enumerate(features, 1):
            votes[name].append(j)
    orders.append(sorted(votes, key=lambda f: (-len(votes[f]), np.mean(votes[f]), f))[:MAX_K])
    if any(len(set(order)) != MAX_K for order in orders):
        raise RuntimeError("Incomplete predictor rankings.")
    info = dict(eligible=len(cols), lasso_nonzero=int(sum(ls > 1e-10)),
                xgb_nonzero=int(sum(xs > 0)), lasso_C=float(lasso.C_[0]),
                lasso_warnings=warnings_count,
                consensus_two=sum(len(v) >= 2 for v in votes.values()))
    return orders, info


def fit_grid(X, y, train, test, seed):
    """Fit all 600 configurations in a single training partition."""
    if np.intersect1d(train, test).size:
        raise ValueError("Overlapping training and test sets.")
    x, labels = X.iloc[train], y.iloc[train]
    cols = screen_features_training(x, labels)
    x = x[cols]
    orders, info = rankers(x, labels, seed)

    # Each transformation is column-wise. Fit once and reuse across prefixes.
    imputer = SimpleImputer(strategy="median")
    clipper = QuantileClipper()
    a = clipper.fit_transform(imputer.fit_transform(x))
    b = clipper.transform(imputer.transform(X.iloc[test][cols]))
    scaler = StandardScaler()
    aa, bb = scaler.fit_transform(a), scaler.transform(b)
    models = _classifiers(seed, labels)
    if tuple(models) != MODELS:
        raise RuntimeError("Unexpected classifier order.")
    estimators = [model.steps[-1][1] for model in models.values()]
    out = np.full((len(METHODS), len(MODELS), MAX_K, len(test)), np.nan)
    cache = {}
    for i, order in enumerate(orders):
        indices = tuple(cols.index(f) for f in order)
        for k in range(1, MAX_K + 1):
            idx = indices[:k]
            if idx in cache:
                out[i, :, k - 1, :] = cache[idx]
                continue
            plain = np.ascontiguousarray(a[:, idx]), np.ascontiguousarray(b[:, idx])
            scaled = np.ascontiguousarray(aa[:, idx]), np.ascontiguousarray(bb[:, idx])
            for j, estimator in enumerate(estimators):
                t, v = scaled if MODELS[j] in ("Logistic Regression", "SVM-RBF") else plain
                fitted = clone(estimator).fit(t, labels)
                out[i, j, k - 1, :] = fitted.predict_proba(v)[:, 1]
            cache[idx] = out[i, :, k - 1, :]
    if not np.isfinite(out).all() or out.min() < 0 or out.max() > 1:
        raise RuntimeError("Invalid grid predictions.")
    info.update(unique_prefixes=len(cache), n_train=len(train), n_test=len(test), seed=seed)
    return out.reshape(GRID, -1), orders, info


def choose(y, scores, limit):
    """Pool inner predictions. Break ties by size and then by COMBOS order."""
    if not 1 <= limit <= MAX_K or scores.shape != (GRID, len(y)):
        raise ValueError("Unexpected grid or predictor limit.")
    values = auc(y, scores).reshape(len(COMBOS), MAX_K)[:, :limit]
    opt = values.argmax(axis=1)
    rows = MAX_K * np.arange(len(COMBOS)) + opt
    best = min(range(len(COMBOS)), key=lambda j: (-values[j, opt[j]], opt[j], j))
    return rows, best, values.max(axis=1)


def outer_fold(X, y, index, train, test):
    """Use only outer training data to choose models and predictor counts."""
    seed = SEED + index + 1
    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed + 5000)
    scores = np.full((GRID, len(train)), np.nan)
    seen = np.zeros(len(train), dtype=int)
    diagnostics = []
    labels = y.iloc[train]
    for i, (fit_rows, val_rows) in enumerate(cv.split(X.iloc[train], labels), 1):
        pred, _, meta = fit_grid(X, y, train[fit_rows], train[val_rows], seed + 100 * i)
        scores[:, val_rows] = pred
        seen[val_rows] += 1
        diagnostics.append(meta)
    if not (seen == 1).all():
        raise RuntimeError("Incomplete inner prediction coverage.")
    choices = {scope: choose(labels.to_numpy(), scores, limit) for scope, limit in SCOPES}

    # Outer predictions for fixed counts also form the descriptive grid.
    grid, orders, meta = fit_grid(X, y, train, test, seed)
    record = dict(repeat=index // FOLDS + 1, fold=index % FOLDS + 1,
                  order=orders, meta=[meta, *diagnostics])
    predictions = [grid]
    for scope, (rows, winner, values) in choices.items():
        record[scope] = dict(k=(rows % MAX_K + 1).tolist(), winner=int(winner),
                             inner_auc=values.tolist())
        predictions.extend((grid[rows], grid[[rows[winner]]]))
    return record, test, np.vstack(predictions)

def evaluate_repeat(y, folds, repeat):
    """Pool held-out probabilities for a single repeat before scoring."""
    nrows = GRID + len(SCOPES) * (len(COMBOS) + 1)
    scores = np.full((nrows, len(y)), np.nan)
    seen = np.zeros(len(y), dtype=int)
    records = []
    for record, test, pred in folds:
        if record["repeat"] != repeat or pred.shape != (nrows, len(test)):
            raise RuntimeError("Unexpected outer-fold result.")
        scores[:, test] = pred
        np.add.at(seen, test, 1)
        records.append(record)
    if len(records) != FOLDS or not (seen == 1).all():
        raise RuntimeError("Incomplete outer prediction coverage.")
    results = np.column_stack([
        auc(y, scores),
        ((scores - y) ** 2).mean(axis=1),
        [average_precision_score(y, p) for p in scores],
    ])
    res = dict(repeat=repeat, folds=records, grid=results[:GRID])
    start = GRID
    for scope, _ in SCOPES:
        res[scope] = results[start:start + len(COMBOS)]
        res[scope + "_joint"] = results[start + len(COMBOS)]
        start += len(COMBOS) + 1
    return res


def performance(rows):
    values = np.asarray(rows)
    if values.shape != (REPEATS, len(METRICS)) or not np.isfinite(values).all():
        raise RuntimeError("Expected complete repeat metrics.")
    stats = {}
    for metric, scores in zip(METRICS, values.T):
        stats["mean_repeat_" + metric] = scores.mean()
        stats["sd_repeat_" + metric] = scores.std(ddof=1)
    return stats


def summarize(repeats):
    """Create aggregate tables for the main comparison and its capped sensitivity analysis."""
    if [r["repeat"] for r in repeats] != list(range(1, REPEATS + 1)):
        raise RuntimeError("Incomplete or reordered repeats.")
    folds = [z for r in repeats for z in r["folds"]]
    if len(folds) != REPEATS * FOLDS:
        raise RuntimeError("Incomplete fold records.")
    diagnostics, choices, joint = [], [], []
    for z in folds:
        idx = dict(repeat=z["repeat"], fold=z["fold"])
        diagnostics.extend(dict(**idx, inner=i, **meta) for i, meta in enumerate(z["meta"]))
        for scope, limit in SCOPES:
            choice = z[scope]
            winner = choice["winner"]
            method, model = COMBOS[winner]
            joint.append(dict(**idx, scope=scope, feature_set=method, model=model,
                              k=choice["k"][winner], inner_auc=choice["inner_auc"][winner]))
            for j, (method, model) in enumerate(COMBOS):
                k = choice["k"][j]
                if not 1 <= k <= limit:
                    raise RuntimeError("Selected count outside search range.")
                names = z["order"][j // len(MODELS)][:k]
                meta = z["meta"][0]
                nonzero = {"LASSO": meta["lasso_nonzero"],
                           "XGBoost": meta["xgb_nonzero"]}.get(method, MAX_K)
                choices.append(dict(**idx, scope=scope, feature_set=method, model=model,
                                    k=k, winner=int(j == winner), inner_auc=choice["inner_auc"][j],
                                    n_zero_filled=max(0, k - nonzero), features=" | ".join(names)))

    summary, by_repeat, grid, grid_repeats = [], [], [], []
    for j, (method, model) in enumerate(COMBOS):
        key = dict(feature_set=method, model=model)
        row = key.copy()
        for scope, _ in SCOPES:
            values = [r[scope][j] for r in repeats]
            prefix = "" if scope == "free" else "cap_"
            row.update({prefix + name: value for name, value in performance(values).items()})
            ks = [z[scope]["k"][j] for z in folds]
            row[prefix + "median_k"] = np.median(ks)
            row[prefix + "wins"] = sum(z[scope]["winner"] == j for z in folds)
        row["delta_cap"] = row["mean_repeat_AUC"] - row["cap_mean_repeat_AUC"]
        summary.append(row)
        for r in repeats:
            by_repeat.append(dict(**key, repeat=r["repeat"], **dict(zip(METRICS, r["free"][j])),
                                  **dict(zip(("cap_" + m for m in METRICS), r["cap"][j]))))
        for k in range(1, MAX_K + 1):
            values = [r["grid"][j * MAX_K + k - 1] for r in repeats]
            grid.append(dict(**key, k=k, **performance(values)))
            for i, metrics in enumerate(values, 1):
                grid_repeats.append(dict(**key, k=k, repeat=i, **dict(zip(METRICS, metrics))))

    summary.sort(key=lambda r: (-round(r["mean_repeat_AUC"], 13), r["mean_repeat_Brier"],
                                -r["mean_repeat_average_precision"], r["feature_set"], r["model"]))
    for i, row in enumerate(summary, 1):
        row["rank"] = i
    joint_summary, joint_repeats = [], []
    for scope, _ in SCOPES:
        values = [r[scope + "_joint"] for r in repeats]
        ks = [r["k"] for r in joint if r["scope"] == scope]
        joint_summary.append(dict(scope=scope, median_k=np.median(ks), **performance(values)))
        for i, metrics in enumerate(values, 1):
            joint_repeats.append(dict(scope=scope, repeat=i, **dict(zip(METRICS, metrics))))
    return {
        "model_screen": pd.DataFrame(summary),
        "model_screen_repeats": pd.DataFrame(by_repeat),
        "joint_summary": pd.DataFrame(joint_summary),
        "joint_repeats": pd.DataFrame(joint_repeats),
        "joint_selections": pd.DataFrame(joint),
        "outer_selections": pd.DataFrame(choices),
        "training_diagnostics": pd.DataFrame(diagnostics),
        "grid_600": pd.DataFrame(grid),
        "grid_by_repeat": pd.DataFrame(grid_repeats),
    }


def _worker(X, y, index, train, test):
    # Load native libraries before limiting their thread pools.
    import lightgbm  # noqa: F401
    import xgboost  # noqa: F401

    with threadpool_limits(limits=1):
        return outer_fold(X, y, index, train, test)


def run_screen(X, y, *, n_jobs=1):
    """Parallelize outer folds. Discard probability arrays as each repeat is scored."""
    jobs = (delayed(_worker)(X, y, i, train, test)
            for i, (train, test) in enumerate(splits(X, y)))
    results = Parallel(n_jobs=n_jobs, max_nbytes=None, return_as="generator")(jobs)
    repeats = []
    for r in range(1, REPEATS + 1):
        folds = [next(results) for _ in range(FOLDS)]
        repeats.append(evaluate_repeat(y.to_numpy(), folds, r))
        print(f"Nested screening: completed repeat {r} of {REPEATS}.", flush=True)
    return summarize(repeats)
