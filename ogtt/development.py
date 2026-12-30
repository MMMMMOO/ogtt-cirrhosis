"""RF-RFE count curve and shared training-fold filters and classifiers."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline as sklearn_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .model import FOLDS, LABELS, REPEATS, SEED, QuantileClipper, make_pipeline, splits

TOP_K = 7
MAX_K = 30


def screen_features_training(X_train: pd.DataFrame, y_train: pd.Series) -> list[str]:
    """Screen in one training fold, ordering ties by the original column name."""
    missing = X_train.isna()
    rates = missing.mean()
    difference = (missing[y_train.eq(1)].mean() - missing[y_train.eq(0)].mean()).abs()
    eligible = []
    for name in X_train:
        if rates[name] > 0.40 or difference[name] > 0.20:
            continue
        counts = X_train[name].value_counts(dropna=True)
        if len(counts) < 2 or (len(counts) == 2 and counts.min() < 5):
            continue
        eligible.append(name)
    if len(eligible) < 3:
        raise ValueError("Fewer than three candidates passed the training-fold screen.")

    ordered = sorted(eligible, key=lambda f: (rates[f], f))
    imputed = SimpleImputer(strategy="median").fit_transform(X_train[ordered])
    rho = pd.DataFrame(imputed, columns=ordered).corr(method="spearman").abs()
    retained = []
    for name in ordered:
        if not any(rho.at[name, other] > 0.95 for other in retained):
            retained.append(name)
    return retained


def _forest(seed, n_estimators=180):
    return RandomForestClassifier(
        n_estimators=n_estimators, max_depth=4, min_samples_leaf=4,
        class_weight="balanced_subsample", random_state=seed, n_jobs=1,
    )


def _rfe_ranking(X, y, seed):
    """Eliminate to one. Break ties with a second forest on the screened set."""
    data = SimpleImputer(strategy="median").fit_transform(X)
    selector = RFE(
        _forest(seed), n_features_to_select=1, step=max(1, int(0.10 * X.shape[1]))
    ).fit(data, y)
    importance = _forest(seed + 100000, 300).fit(data, y).feature_importances_
    positions = sorted(
        range(X.shape[1]),
        key=lambda j: (selector.ranking_[j], -importance[j], X.columns[j]),
    )
    return [X.columns[j] for j in positions]


def _xgboost(seed, y, *, selection):
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=180 if selection else 220,
        learning_rate=0.04 if selection else 0.035,
        max_depth=2, min_child_weight=4, subsample=0.80, colsample_bytree=0.80,
        reg_alpha=0.10, reg_lambda=2.0, eval_metric="logloss",
        scale_pos_weight=int(len(y) - y.sum()) / int(y.sum()),
        random_state=seed, n_jobs=1,
    )


def _classifiers(seed, y):
    from lightgbm import LGBMClassifier

    def model(estimator, *, standardize=False):
        steps = [SimpleImputer(strategy="median"), QuantileClipper()]
        if standardize:
            steps.append(StandardScaler())
        return sklearn_pipeline(*steps, estimator)

    return {
        "Logistic Regression": make_pipeline(seed),
        "Random Forest": model(RandomForestClassifier(
            n_estimators=350, max_depth=4, min_samples_split=8, min_samples_leaf=4,
            max_features="sqrt", class_weight="balanced_subsample",
            random_state=seed, n_jobs=1,
        )),
        "SVM-RBF": model(SVC(
            C=1.0, kernel="rbf", gamma="scale", class_weight="balanced",
            probability=True, random_state=seed,
        ), standardize=True),
        "XGBoost": model(_xgboost(seed, y, selection=False)),
        "LightGBM": model(LGBMClassifier(
            n_estimators=220, learning_rate=0.035, max_depth=3, num_leaves=7,
            min_child_samples=10, subsample=0.80, colsample_bytree=0.80,
            reg_alpha=0.10, reg_lambda=2.0, class_weight="balanced",
            random_state=seed, verbosity=-1, n_jobs=1,
        )),
    }


def _fold(X, y, split, train, test):
    seed = SEED + split + 1
    labels = y.iloc[train]
    retained = screen_features_training(X.iloc[train], labels)
    training = X.iloc[train][retained]
    testing = X.iloc[test][retained]
    scores = {}

    def predict(model, features):
        model.fit(training[features], labels)
        return model.predict_proba(testing[features])[:, 1]

    if len(retained) < MAX_K:
        raise ValueError("The predictor-count curve requires 30 candidates in every fold.")
    order = _rfe_ranking(training, labels, seed)
    for k in range(1, MAX_K + 1):
        scores[k, "Unweighted"] = predict(make_pipeline(seed), order[:k])
    scores[TOP_K, "Balanced"] = predict(make_pipeline(seed, "balanced"), order[:TOP_K])
    return scores, order


def _statistics(y, values):
    return {
        "AUC": roc_auc_score(y, values),
        "average_precision": average_precision_score(y, values),
        "Brier": brier_score_loss(y, values),
    }


def _calibration_intercept(y, values):
    import statsmodels.api as sm

    p = np.clip(values, 1e-6, 1.0 - 1e-6)
    logit = np.log(p / (1.0 - p))
    offset_model = sm.GLM(y, np.ones((len(y), 1)), offset=logit, family=sm.families.Binomial())
    return float(offset_model.fit().params[0])


def _summary(y, pooled):
    """Evaluate each repeat using its complete set of out-of-fold scores."""
    counts, repeats, weights = [], [], []
    for (key, label), predictions in pooled.items():
        if not np.isfinite(predictions).all():
            raise RuntimeError("Incomplete out-of-fold predictions.")
        names = {"n_features": key, "weighting": label}
        results = []
        for rep, values in enumerate(predictions, 1):
            row = {**names, "repeat": rep, **_statistics(y, values)}
            if key == TOP_K:
                row["calibration_intercept"] = _calibration_intercept(y, values)
                weights.append({**row, "model": f"{label} k={TOP_K}"})
            if label != "Balanced":
                repeats.append(row.copy())
            results.append(row)
        if label == "Balanced":
            continue
        columns = ["AUC", "average_precision", "Brier"]
        data = pd.DataFrame(results)[columns]
        entry = dict(names)
        for col in columns:
            entry["mean_" + col] = data[col].mean()
            entry["sd_" + col] = data[col].std(ddof=1)
        for col, value in _statistics(y, predictions.mean(axis=0)).items():
            if col == "average_precision":
                col = "AP"
            entry["averaged_OOF_" + col] = value
        counts.append(entry)

    summary = pd.DataFrame(counts)
    by_repeat = pd.DataFrame(repeats)
    weight_table = pd.DataFrame(weights).rename(columns={"average_precision": "AP"})
    measures = ["AUC", "AP", "Brier", "calibration_intercept"]
    grouped = weight_table.groupby("model", sort=False)[measures].agg(["mean", "std"])
    grouped.columns = [
        f"{'sd' if stat == 'std' else stat}_repeat_{metric}" for metric, stat in grouped.columns
    ]
    summary["is_maximum_mean_auc"] = summary["mean_AUC"].eq(summary["mean_AUC"].max())
    return {
        "feature_count": summary,
        "feature_count_repeats": by_repeat.drop(columns=["calibration_intercept"]),
        "weighting_development": grouped.reset_index(),
        "weighting_repeats": weight_table,
    }


def run_development(X: pd.DataFrame, y: pd.Series, mode: str, *, n_jobs=1):
    """Run the 20-way screen or the development curve with class-weight audit.

    Pass the complete prepared candidate matrix from the study loader. Names
    and ordering must be preserved for historical tie breaking. The optional
    n_jobs parallelizes independent training folds without disk-backed arrays.
    """
    if mode not in ("development", "model-screen"):
        raise ValueError("Expected development or model-screen.")
    if not X.index.equals(y.index) or not X.columns.is_unique:
        raise ValueError("Expected aligned rows and unique candidate names.")
    if X.shape[1] != 96:
        raise ValueError("Supply the complete 96-candidate matrix without identifiers or labels.")
    if mode == "model-screen":
        from .nested import run_screen
        return run_screen(X, y, n_jobs=n_jobs)
    partitions = list(splits(X, y))
    tasks = (
        delayed(_fold)(X, y, i, train, test)
        for i, (train, test) in enumerate(partitions)
    )
    outputs = Parallel(n_jobs=n_jobs, max_nbytes=None)(tasks)
    pooled = defaultdict(lambda: np.full((REPEATS, len(y)), np.nan))
    ranks = defaultdict(list)
    for i, ((_, test), (scores, order)) in enumerate(zip(partitions, outputs)):
        for key, values in scores.items():
            pooled[key][i // FOLDS, test] = values
        for rank, name in enumerate(order, 1):
            ranks[name].append(rank)

    result = _summary(y.to_numpy(dtype=int), pooled)
    # Conditional ranks use folds where a feature survived screening.
    # Selection frequencies use all 50 training folds as the denominator.
    rows = []
    for name, positions in ranks.items():
        count = sum(rank <= TOP_K for rank in positions)
        rows.append({
            "feature": LABELS.get(name, name),
            "mean_rank": np.mean(positions),
            "median_rank": np.median(positions),
            "top_selected_k_folds": count,
            "top_selected_k_frequency_pct": count / len(partitions) * 100,
        })
    result["feature_stability"] = pd.DataFrame(rows).sort_values(
        ["mean_rank", "feature"], ignore_index=True,
    )
    return result
