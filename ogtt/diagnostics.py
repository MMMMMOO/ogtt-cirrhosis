"""Descriptive statistics and missingness-only diagnostics for the OGTT study.

All tables use observed data before model preprocessing. The diagnostic models
use binary missingness indicators only and do not enter the final score.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .model import FEATURES, FOLDS, LABELS, SEED, splits

# Labels and units follow Additional file 1. The last element specifies the
# number of decimals for a continuous measure or the level to count for a category.
_CATEGORIES = (
    ("Male sex", "性别_男", 1),
    ("Hypertension", "高血压", 1),
    ("Child–Pugh class A", "ChildPugh", 1),
    ("Child–Pugh class B", "ChildPugh", 2),
    ("Child–Pugh class C", "ChildPugh", 3),
)
_CONTINUOUS = (
    ("Age, years", "年龄", 1),
    ("FPG, mmol/L", "葡萄糖", 2),
    ("HbA1c, %", "糖化血红蛋白", 1),
    ("Hemoglobin, g/L", "血红蛋白（g/L）", 1),
    ("Platelet count, 10⁹/L", "血小板计数（10^9/L）", 1),
    ("Platelet distribution width, fL", "血小板体积分布宽度（fL）", 1),
    ("Albumin, g/L", "白蛋白", 1),
    ("Total bilirubin, µmol/L", "总胆红素", 1),
    ("Conjugated bilirubin, µmol/L", "结合胆红素", 1),
    ("Unconjugated bilirubin, µmol/L", "游离胆红素", 1),
    ("Creatinine, µmol/L", "肌酐", 1),
    ("INR", "国际正常化(凝血活酶时间)比值", 2),
    ("Anion gap, mmol/L", "阴离子间隙", 1),
)
DESCRIPTIVE_COLUMNS = list(dict.fromkeys(col for _, col, _ in _CATEGORIES + _CONTINUOUS))


def _frequency(series: pd.Series, level: int) -> str:
    n = int(series.count())
    if not n:
        return "NA"
    count = int(series.eq(level).sum())
    return f"{count}/{n} ({100 * count / n:.1f}%)"


def _median_iqr(series: pd.Series, digits: int) -> str:
    if not series.notna().any():
        return "NA"
    low, middle, high = series.quantile([0.25, 0.5, 0.75]).tolist()
    # The anion-gap row was added separately to Table S1. Its presentation
    # uses decimal half-up rounding. Remove binary noise at half-ties only
    # for this display step; the original rows used Python float formatting.
    if series.name == "阴离子间隙":
        unit = Decimal(1).scaleb(-digits)
        low, middle, high = [
            Decimal(str(round(value, 8))).quantize(unit, rounding=ROUND_HALF_UP)
            for value in (low, middle, high)
        ]
    return f"{middle:.{digits}f} [{low:.{digits}f}–{high:.{digits}f}]"


def _descriptive(X: pd.DataFrame, y: pd.Series) -> dict[str, pd.DataFrame]:
    missing = set(DESCRIPTIVE_COLUMNS).difference(X.columns)
    if missing:
        raise ValueError(f"Table S1 requires these additional columns: {sorted(missing)}")
    for col in ("性别_男", "高血压", "ChildPugh"):
        levels = [1, 2, 3] if col == "ChildPugh" else [0, 1]
        if not X[col].dropna().isin(levels).all():
            raise ValueError(f"{col} must use codes {levels} or missing values.")

    negative = X.loc[y.eq(0)]
    positive = X.loc[y.eq(1)]
    groups = {"Overall": X, "OGTT-negative": negative, "OGTT-positive": positive}
    rows = []
    for specs, summarize in ((_CATEGORIES, _frequency), (_CONTINUOUS, _median_iqr)):
        for label, col, arg in specs:
            row = {"Characteristic": label}
            for name, group in groups.items():
                row[name] = summarize(group[col], arg)
            row["Missing, n"] = int(X[col].isna().sum())
            rows.append(row)

    # The difference is absolute and measured in percentage points. Coefficients
    # and selection frequencies for Table S2 come from the modelling workflows.
    values = X.loc[:, FEATURES].rename(columns=LABELS)
    absent = values.isna()
    pos_pct = 100 * absent.loc[y.eq(1)].mean()
    neg_pct = 100 * absent.loc[y.eq(0)].mean()
    rates = pd.DataFrame({
        "nonmissing_n": values.count(),
        "missing_n": absent.sum(),
        "missing_pct": 100 * absent.mean(),
        "positive_missing_pct": pos_pct,
        "negative_missing_pct": neg_pct,
        "absolute_missingness_difference_pct": (pos_pct - neg_pct).abs(),
    })

    # Preserve full precision in the numeric table. For Figure S2, export
    # outcome-group summaries only, without individual points or extremes.
    distributions = []
    for label, col, _ in _CONTINUOUS:
        for name, group in groups.items():
            observed = group[col].dropna()
            q1, median, q3 = observed.quantile([0.25, 0.5, 0.75]).tolist()
            distributions.append({
                "feature": LABELS.get(col, label.split(",")[0]),
                "group": name, "nonmissing_n": len(observed),
                "q1": q1, "median": median, "q3": q3,
            })
    continuous = pd.DataFrame(distributions)
    by_outcome = continuous.loc[
        continuous["feature"].isin(LABELS.values()) & continuous["group"].ne("Overall")
    ].reset_index(drop=True)

    # Pairwise-complete observations, distinct from the imputed training-fold
    # correlations used when screening development candidates.
    corr = values.corr(method="spearman")
    present = values.notna().astype(int)
    pair_n = present.T @ present
    return {
        "baseline_s1": pd.DataFrame(rows),
        "baseline_continuous_s1": continuous,
        "missingness_s2": rates.rename_axis("feature").reset_index(),
        "distribution_s2": by_outcome,
        "spearman_s3": corr.rename_axis("feature").reset_index(),
        "spearman_n_s3": pair_n.rename_axis("feature").reset_index(),
    }


def _missingness(X: pd.DataFrame, y: pd.Series) -> dict[str, pd.DataFrame]:
    from .development import screen_features_training

    if X.shape[1] != 96:
        raise ValueError("Missingness diagnostics require the full 96 candidate variables.")
    rows = []
    masks = X.isna().astype(float)
    for split, (train, test) in enumerate(splits(X, y)):
        if split % FOLDS == 0:
            # Keep probabilities in memory only for the current repetition.
            scores = {
                "Conservative screening": np.full(len(y), np.nan),
                "Permissive screening": np.full(len(y), np.nan),
            }
        target = y.iloc[train]
        screened = screen_features_training(X.iloc[train], target)
        for strategy, columns in (
            ("Conservative screening", screened),
            ("Permissive screening", X.columns),
        ):
            training = masks.iloc[train][columns]
            usable = training.columns[training.nunique() > 1]
            if len(usable) == 0:
                scores[strategy][test] = target.mean()
                continue
            model = LogisticRegression(
                penalty="l2", C=0.1, class_weight="balanced", solver="liblinear",
                max_iter=2000, random_state=SEED + 10000 + split,
            )
            model.fit(training[usable], target)
            scores[strategy][test] = model.predict_proba(masks.iloc[test][usable])[:, 1]

        if split % FOLDS == FOLDS - 1:
            for strategy, prob in scores.items():
                if not np.isfinite(prob).all():
                    raise RuntimeError("Incomplete out-of-fold missingness predictions.")
                rows.append({
                    "repeat": split // FOLDS + 1,
                    "regime": strategy,
                    "AUC": roc_auc_score(y, prob),
                    "average_precision": average_precision_score(y, prob),
                    "Brier": brier_score_loss(y, prob),
                })
    repeats = pd.DataFrame(rows)
    summary = repeats.groupby("regime", sort=False, as_index=False).agg(
        mean_AUC=("AUC", "mean"),
        sd_AUC=("AUC", "std"),
        mean_average_precision=("average_precision", "mean"),
        mean_Brier=("Brier", "mean"),
    )
    return {"missingness_repeat": repeats, "missingness_summary": summary}


def run_diagnostics(X: pd.DataFrame, y: pd.Series, mode: str) -> dict[str, pd.DataFrame]:
    """Return aggregate tables for the prepared candidate matrix and binary outcome."""
    if not X.index.equals(y.index) or not X.columns.is_unique:
        raise ValueError("Aligned observations and unique candidate names are required.")
    if set(y.unique()) != {0, 1}:
        raise ValueError("Both OGTT outcome groups (0 and 1) are required.")
    if mode == "descriptive":
        return _descriptive(X, y)
    if mode == "missingness":
        return _missingness(X, y)
    raise ValueError("Expected 'descriptive' or 'missingness'.")

