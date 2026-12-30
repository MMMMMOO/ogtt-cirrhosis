"""Nested threshold selection. Only training predictions set each cutoff."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold

from .model import FEATURES, FOLDS, REPEATS, SEED, make_pipeline, splits


def cutoffs(y, p):
    """Youden's index and the highest cutoff meeting training sensitivity >= 90%."""
    fpr, tpr, thresholds = roc_curve(y, p)
    j = np.where(np.isfinite(thresholds), tpr - fpr, -np.inf)
    # Specificity is non-decreasing in the cutoff. The highest feasible cutoff
    # maximizes specificity and resolves ties toward the higher threshold.
    positive = np.sort(p[y == 1])[::-1]
    k = int(np.ceil(0.90 * len(positive)))
    return {"Youden": float(thresholds[np.argmax(j)]), "Screen90": float(positive[k - 1])}


def binary(y, flag):
    tn, fp, fn, tp = np.bincount(2 * y + flag.astype(int), minlength=4)
    return dict(sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
                PPV=tp / (tp + fp) if tp + fp else 0.,
                NPV=tn / (tn + fn) if tn + fn else np.nan,
                TN=tn, FP=fp, FN=fn, TP=tp)


def held_out(X, y, train, test, seed):
    model = make_pipeline(seed)
    model.fit(X.iloc[train], y.iloc[train])
    return model.predict_proba(X.iloc[test])[:, 1]


def nested_thresholds(X, y):
    X = X[FEATURES]
    flags = {s: np.full((REPEATS, len(y)), -1, dtype=int) for s in ("Screen90", "Youden")}
    outer = np.full((REPEATS, len(y)), np.nan)
    rows = []
    for i, (train, test) in enumerate(splits(X, y)):
        repeat, fold = divmod(i, FOLDS)
        seed = SEED + i + 1
        xtr, ytr = X.iloc[train], y.iloc[train]
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + 5000)
        inner = np.full(len(train), np.nan)
        for j, (tr, va) in enumerate(cv.split(xtr, ytr), 1):
            inner[va] = held_out(xtr, ytr, tr, va, seed + 100 * j)
        if not np.isfinite(inner).all():
            raise RuntimeError("Incomplete inner predictions.")
        selected = cutoffs(ytr.to_numpy(), inner)
        prob = held_out(X, y, train, test, seed)
        outer[repeat, test] = prob
        for strategy, threshold in selected.items():
            flags[strategy][repeat, test] = prob >= threshold
            rows.append(dict(repeat=repeat + 1, fold=fold + 1, strategy=strategy,
                             threshold=threshold, n_outer_train=len(train),
                             n_outer_holdout=len(test)))

    thresholds = pd.DataFrame(rows)
    outcome = y.to_numpy()
    avg = outer.mean(axis=0)
    if not np.isfinite(avg).all() or any((v < 0).any() for v in flags.values()):
        raise RuntimeError("Incomplete outer predictions.")
    rows = []
    for strategy, array in flags.items():
        for i, flag in enumerate(array, 1):
            scores = binary(outcome, flag)
            rows.append(dict(strategy=strategy, repeat=i, **scores,
                             referred=flag.sum(), referral_fraction=flag.mean()))
    repeats = pd.DataFrame(rows)
    metrics = ["sensitivity", "specificity", "PPV", "NPV", "TP", "FP", "TN", "FN",
               "referred", "referral_fraction"]
    summary = repeats.groupby("strategy")[metrics].agg(["mean", "std"])
    summary.columns = [f"{'sd' if stat == 'std' else stat}_{key}" for key, stat in summary]
    values = thresholds.groupby("strategy").threshold.agg(["mean", "std", "median", "min", "max"])
    # These two displays are descriptive. The primary results use nested cutoffs above.
    confusions = [dict(strategy=s, threshold=t, **binary(outcome, avg >= t))
                  for s, t in values["median"].items()]
    grid = [dict(threshold=t, **binary(outcome, avg >= t)) for t in np.linspace(.05, .95, 181)]
    return {"nested_thresholds": thresholds, "threshold_values": values.reset_index(),
            "threshold_repeat": repeats, "threshold_summary": summary.reset_index(),
            "confusions": pd.DataFrame(confusions), "threshold_grid": pd.DataFrame(grid)}

