"""Discrimination, calibration, stratified bootstrap and aggregate curve data."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             roc_auc_score, roc_curve)

from .model import COMPARATORS, FINAL, SEED

METRICS = ["AUC", "average_precision", "Brier", "calibration_intercept", "calibration_slope"]
SHORT = ["AUC", "AP", "Brier", "calibration_intercept", "calibration_slope"]


def scores(y, p):
    y = np.asarray(y, dtype=int)
    prob = np.clip(p, 1e-6, 1 - 1e-6)
    logit = np.log(prob / (1 - prob))
    family = sm.families.Binomial()
    offset = sm.GLM(y, np.ones((len(y), 1)), offset=logit, family=family).fit()
    slope = sm.GLM(y, sm.add_constant(logit), family=family).fit()
    return dict(AUC=roc_auc_score(y, p), average_precision=average_precision_score(y, p),
                Brier=brier_score_loss(y, p), calibration_intercept=offset.params[0],
                calibration_slope=slope.params[1], mean_predicted_probability=prob.mean(),
                observed_prevalence=y.mean())


def draw_weights(y, draws, rng):
    """One row per outcome-stratified patient bootstrap. Keep historical RNG order."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    weights = np.empty((draws, len(y)), dtype=np.int32)
    for i in range(draws):
        ix = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        weights[i] = np.bincount(ix, minlength=len(y))
    return weights


def bootstrap_scores(y, p, weights):
    """AUC with half credit for ties, stepwise AP and Brier from resampled counts."""
    order = np.argsort(-p, kind="stable")
    groups = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
    w = weights[:, order]
    pos = np.add.reduceat(w * y[order], groups, axis=1)
    neg = np.add.reduceat(w * (1 - y[order]), groups, axis=1)
    tp = pos.cumsum(axis=1)
    fp = neg.cumsum(axis=1)
    auc = ((tp - .5 * pos) * neg).sum(axis=1) / (tp[:, -1] * fp[:, -1])
    ap = (pos * tp / np.maximum(tp + fp, 1)).sum(axis=1) / tp[:, -1]
    brier = weights @ ((y - p) ** 2) / weights.sum(axis=1)
    return np.column_stack((auc, ap, brier))


def intervals(draws, prefix=""):
    out = {}
    for key, col in zip(SHORT, draws.T):
        low, high = np.quantile(col, [.025, .975])
        out[prefix + key + "_ci_low"] = low
        out[prefix + key + "_ci_high"] = high
    return out


def summarize(y, means, repeats):
    """Use mean within-repeat measures for headlines. Bootstrap averaged scores separately."""
    weights = draw_weights(y, 2000, np.random.default_rng(SEED))
    summaries, points = [], {}
    for model, pred in means.items():
        sub = repeats[repeats.model == model]
        point = scores(y, pred)
        points[model] = np.array([point[k] for k in METRICS[:3]])
        row = {"model": model, "observed_prevalence": y.mean(),
               "averaged_OOF_mean_predicted_probability": point["mean_predicted_probability"]}
        for k, key in zip(METRICS, SHORT):
            row["mean_repeat_" + key] = sub[k].mean()
            row["sd_repeat_" + key] = sub[k].std(ddof=1)
            row["averaged_OOF_" + key] = point[k]
        row.update(intervals(bootstrap_scores(y, pred, weights)))
        summaries.append(row)

    rng = np.random.default_rng(SEED + 2026)
    comparisons = []
    for label in COMPARATORS:
        weights = draw_weights(y, 5000, rng)
        delta = bootstrap_scores(y, means[FINAL], weights) - bootstrap_scores(y, means[label], weights)
        row = dict(primary_model=FINAL, comparator=label, bootstrap_resamples=len(weights))
        for key, value in zip(SHORT, points[FINAL] - points[label]):
            row["delta_" + key] = value
        row.update(intervals(delta, "delta_"))
        comparisons.append(row)
    return pd.DataFrame(summaries), pd.DataFrame(comparisons)


def curves(y, means):
    points, bins, dca = [], [], []
    grid = np.linspace(.05, .80, 151)
    for model, p in means.items():
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        # Individual risk thresholds are deliberately omitted.
        for name, x, z in [("ROC", fpr, tpr), ("PR", recall, precision)]:
            points.extend((model, name, u, v) for u, v in zip(x, z))
        obs, pred = calibration_curve(y, p, n_bins=6, strategy="quantile")
        bins.extend((model, i, u, v) for i, (u, v) in enumerate(zip(pred, obs), 1))
        for t in grid:
            flag = p >= t
            benefit = (flag * y).mean() - (flag * (1 - y)).mean() * t / (1 - t)
            dca.append((model, t, benefit))
    for t in grid:
        dca.extend([("Treat all", t, y.mean() - (1 - y.mean()) * t / (1 - t)),
                    ("Treat none", t, 0.)])
    return {
        "ROC_PR_curves": pd.DataFrame(points, columns=["model", "curve", "x", "y"]),
        "calibration": pd.DataFrame(bins, columns=[
            "model", "bin", "mean_predicted_probability", "observed_probability"]),
        "DCA": pd.DataFrame(dca, columns=["model", "threshold", "net_benefit"]),
    }

