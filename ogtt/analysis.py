"""Paired, fixed-predictor comparisons for the current manuscript."""
import numpy as np
import pandas as pd

from .metrics import METRICS, curves, scores, summarize
from .model import (COMPARATORS, FEATURES, FINAL, FOLDS, HBA1C, LABELS, REDUCED,
                    REPEATS, SEED, make_pipeline, splits)
from .validation import held_out


def _global_explanation(X, y):
    """Full-cohort linear interventional SHAP in log-odds with the cohort as reference."""
    pipeline = make_pipeline(SEED + 1_000_001).fit(X[FEATURES], y)
    transformed = pipeline[:-1].transform(X[FEATURES])
    beta = pipeline.named_steps["model"].coef_.ravel()
    effects = (transformed - transformed.mean(axis=0)) * beta
    return pd.DataFrame({
        "feature": [LABELS[f] for f in FEATURES],
        "standardized_coefficient": beta,
        "standardized_odds_ratio": np.exp(beta),
        "mean_absolute_SHAP_log_odds": np.abs(effects).mean(axis=0),
    }).sort_values("mean_absolute_SHAP_log_odds", ascending=False, ignore_index=True)


def _ablation(repeats):
    data = repeats[repeats.model.isin([FINAL, REDUCED])].copy()
    data = data.rename(columns={"model": "candidate"})
    data["candidate"] = data.candidate.replace({FINAL: "The final model"})
    groups = data.groupby("candidate", sort=False)[METRICS].agg(["mean", "std"])
    groups.columns = [f"{'sd' if f == 'std' else f}_{k}" for k, f in groups.columns]
    pivot = data.set_index(["candidate", "repeat"])[METRICS]
    diff = pivot.loc[REDUCED] - pivot.loc["The final model"]
    summary = diff.agg(["mean", "std", "min", "max"]).T
    summary.columns = ["mean_difference", "sd_difference", "minimum_difference", "maximum_difference"]
    summary.index.name = "metric"
    summary["comparison"] = "Six predictors without HbA1c minus seven predictors"
    return {"HbA1c_repeat": data, "HbA1c_summary": groups.reset_index(),
            "HbA1c_paired_repeat": summary.reset_index()}


def fixed(X, y, order):
    """One holdout score per subject per repeat. Never export individual predictions."""
    models = {FINAL: FEATURES, **COMPARATORS, REDUCED: FEATURES[1:]}
    assert FEATURES[0] == HBA1C
    preds = {name: np.full((REPEATS, len(y)), np.nan) for name in models}
    for i, (train, test) in enumerate(splits(X, y)):
        for name, cols in models.items():
            # The same training folds are used for all specifications.
            seed = SEED + (i if name in COMPARATORS else 1000 * i) + 1
            preds[name][i // FOLDS, test] = held_out(X[cols], y, train, test, seed)
    rows, means = [], {}
    for model, matrix in preds.items():
        if not np.isfinite(matrix).all():
            raise RuntimeError("Missing predictions during repeated cross-validation.")
        for r, p in enumerate(matrix, 1):
            rows.append(dict(model=model, repeat=r, **scores(y, p)))
        if model != REDUCED:
            # Match the original group-by mean, including floating-point ties.
            pooled = pd.Series(matrix.ravel()).groupby(np.tile(np.arange(len(y)), REPEATS))
            means[model] = pooled.mean().to_numpy()[order]
    all_repeats = pd.DataFrame(rows)
    repeats = all_repeats[all_repeats.model != REDUCED].copy()
    outcome = y.to_numpy()[order]
    performance, paired = summarize(outcome, means, repeats)
    return {"performance_summary": performance, "repeat_metrics": repeats,
            "paired_differences": paired, "coefficients_SHAP": _global_explanation(X, y),
            **curves(outcome, means), **_ablation(all_repeats)}

