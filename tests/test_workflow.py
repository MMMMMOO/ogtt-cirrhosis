"""Self-contained checks. Only artificial data are used."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from ogtt.__main__ import BLACKLIST, ROOT, outside, run
from ogtt.data import demo_frame, prepare
from ogtt.metrics import bootstrap_scores, draw_weights
from ogtt.model import FEATURES, FINAL, FPG, REPEATS, SEED, splits
from ogtt.validation import cutoffs


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.frame = demo_frame()
        self.X, self.y, self.order = prepare(self.frame, ["fixed"], demo=True)

    def test_specification_and_splits(self):
        self.assertEqual(len(FEATURES), 7)
        self.assertIn("阴离子间隙", FEATURES)
        self.assertNotIn(FPG, FEATURES)
        self.assertEqual(len(self.X.columns), 96)
        n = np.zeros(len(self.y))
        for train, test in splits(self.X, self.y):
            self.assertFalse(set(train) & set(test))
            n[test] += 1
        np.testing.assert_array_equal(n, REPEATS)

    def test_validation(self):
        bad = [self.frame.assign(unexpected=1), self.frame.assign(fpg=7.0),
               self.frame.assign(hba1c=6.5), self.frame.assign(outcome=3),
               self.frame.assign(age=17), self.frame.assign(study_id=1),
               self.frame.drop(columns="anion_gap"), self.frame.assign(pdw=np.inf)]
        for table in bad:
            with self.assertRaises(ValueError):
                prepare(table, ["fixed"], demo=True)
        with self.assertRaises(ValueError):
            prepare(self.frame, ["fixed"])
        core = self.frame[["age", "fpg", "hba1c", "conjugated_bilirubin",
                           "unconjugated_bilirubin", "creatinine", "pdw",
                           "anion_gap", "outcome"]]
        prepare(core, ["fixed"], demo=True)
        with self.assertRaises(ValueError):
            prepare(core, ["development"], demo=True)

    def test_identifier_exclusion(self):
        table = self.frame.assign(study_id=np.arange(len(self.frame))[::-1])
        X, y, order = prepare(table, ["fixed"], demo=True)
        pd.testing.assert_frame_equal(X, self.X)
        pd.testing.assert_series_equal(y, self.y)
        np.testing.assert_array_equal(order, self.order[::-1])
        with self.assertRaises(ValueError):
            outside(ROOT / "output")
        self.assertEqual(outside(ROOT.parent), Path(ROOT.parent))

    def test_bootstrap_ties(self):
        y = self.y.to_numpy()
        p = np.round(np.random.default_rng(SEED).random(len(y)), 1)
        weights = draw_weights(y, 12, np.random.default_rng(17))
        for w, observed in zip(weights, bootstrap_scores(y, p, weights)):
            rows = np.repeat(np.arange(len(y)), w)
            self.assertEqual(y[rows].sum(), y.sum())
            ref = [metric(y[rows], p[rows]) for metric in
                   (roc_auc_score, average_precision_score, brier_score_loss)]
            np.testing.assert_allclose(observed, ref, atol=1e-12)

    def test_screening_tie_rule(self):
        y = self.y.to_numpy()
        p = np.round(np.random.default_rng(SEED).random(len(y)), 2)
        eligible = [t for t in np.unique(p) if np.mean(p[y == 1] >= t) >= .90]
        best = max(eligible, key=lambda t: (np.mean(p[y == 0] < t), t))
        self.assertEqual(cutoffs(y, p)["Screen90"], best)

    def test_main(self):
        tables = run(["fixed", "thresholds", "descriptive"], self.X, self.y, self.order, 1)
        for df in tables.values():
            self.assertFalse(BLACKLIST.intersection(c.lower() for c in df.columns))
        self.assertEqual(len(tables["coefficients_SHAP"]), 7)
        repeat = tables["repeat_metrics"]
        auc = repeat.query("model == @FINAL").AUC.mean()
        self.assertTrue(0 < auc < 1)
        self.assertAlmostEqual(auc, tables["performance_summary"].set_index("model")
                               .at[FINAL, "mean_repeat_AUC"])
        self.assertEqual(len(tables["nested_thresholds"]), 100)
        ref = tables["threshold_repeat"]
        self.assertEqual(len(ref), 20)
        self.assertTrue((ref.TP + ref.FN == self.y.sum()).all())
        self.assertTrue((ref.TP + ref.FP == ref.referred).all())


if __name__ == "__main__":
    unittest.main()

