"""The fixed seven-variable logistic model and its training-only transformations."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 20260723
FOLDS, REPEATS = 5, 10
OUTCOME = "结局_OGTT糖尿病范围高血糖"
HBA1C, FPG = "糖化血红蛋白", "葡萄糖"
LABELS = {
    HBA1C: "HbA1c",
    "结合胆红素": "Conjugated bilirubin",
    "游离胆红素": "Unconjugated bilirubin",
    "血小板体积分布宽度（fL）": "Platelet distribution width",
    "肌酐": "Creatinine",
    "年龄": "Age",
    "阴离子间隙": "Anion gap",
}
FEATURES = list(LABELS)
FINAL = "Final model"
COMPARATORS = {"HbA1c only": [HBA1C], "FPG + HbA1c": [FPG, HBA1C], "FPG only": [FPG]}
REDUCED = "Six predictors without HbA1c"


class QuantileClipper(TransformerMixin, BaseEstimator):
    """Learn column limits after median imputation in each training fold."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        self.lower_bounds_, self.upper_bounds_ = np.nanquantile(
            np.asarray(X, dtype=float), [self.lower, self.upper], axis=0
        )
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_bounds_, self.upper_bounds_)


def make_pipeline(seed, class_weight=None):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clipper", QuantileClipper()),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(penalty="l2", C=1.0, solver="liblinear",
                                     class_weight=class_weight, max_iter=3000,
                                     random_state=seed)),
    ])


def splits(X, y):
    cv = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED)
    return cv.split(X, y)

