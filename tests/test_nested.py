"""Synthetic tests for model and size selection. No external files required."""
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

from ogtt import nested
from ogtt.__main__ import BLACKLIST, GROUPS, run
from ogtt.data import demo_frame, prepare
from ogtt.model import FOLDS, REPEATS, SEED, splits


class NestedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y, cls.order = prepare(demo_frame(), ["model-screen"], demo=True)
        cls.train, cls.test = next(splits(cls.X, cls.y))

    def test_tied_scores_and_joint_choices(self):
        y = self.y.to_numpy()
        p = np.round(np.random.default_rng(42).random((4, len(y))), 1)
        np.testing.assert_allclose(nested.auc(y, p), [roc_auc_score(y, row) for row in p])
        scores = np.zeros((nested.GRID, len(y)))
        # Three equally good combinations. Choose the smallest count, then first pair.
        scores[[29, 30 + 8, 30 + 9, 60 + 8]] = y
        rows, winner, values = nested.choose(y, scores, 30)
        self.assertEqual(winner, 1)
        self.assertEqual(tuple(rows[:3]), (29, 38, 68))
        np.testing.assert_allclose(values[:3], 1.0)
        rows, winner, values = nested.choose(y, scores, 7)
        self.assertEqual(winner, 0)
        np.testing.assert_array_equal(rows, np.arange(20) * 30)
        np.testing.assert_allclose(values, 0.5)

    def test_outer_test_excluded_from_selection(self):
        # Artificial scores allow the expected inner optimum to be set exactly.
        calls = []

        def grid(X, y, train, test, seed):
            calls.append((train, test, seed))
            p = np.zeros((nested.GRID, len(test)))
            if len(calls) <= 5:
                self.assertFalse(set(self.test) & (set(train) | set(test)))
                self.assertFalse(set(train) & set(test))
                p[29] = y.iloc[test]
            else:
                # The outer comparison intentionally favours a different size.
                p[0] = y.iloc[test]
            return p, [], {}

        with patch.object(nested, "fit_grid", side_effect=grid):
            rec, _, p = nested.outer_fold(self.X, self.y, 0, self.train, self.test)
        self.assertEqual(len(calls), 6)
        self.assertEqual([c[-1] for c in calls], [SEED + 1 + 100 * i for i in [1, 2, 3, 4, 5, 0]])
        idx = np.concatenate([c[1] for c in calls[:5]])
        np.testing.assert_array_equal(np.sort(idx), self.train)
        self.assertEqual(rec["free"]["k"][0], 30)
        self.assertEqual(rec["cap"]["k"][0], 1)
        np.testing.assert_array_equal(p[nested.GRID + 20], p[29])
        np.testing.assert_array_equal(p[nested.GRID + 41], p[0])

    def test_nested_aggregate_outputs(self):
        self.assertIn("model-screen", GROUPS["all"])
        names = list(self.X.columns[:30])

        def grid(X, y, train, test, seed):
            values = np.random.default_rng(seed).random((nested.GRID, len(test)))
            return values, [names] * 4, dict(lasso_nonzero=4, xgb_nonzero=6, seed=seed)

        with patch.object(nested, "fit_grid", side_effect=grid) as mocked:
            tables = run(["model-screen"], self.X, self.y, self.order, 1)
        self.assertEqual(mocked.call_count, FOLDS * REPEATS * (FOLDS + 1))
        expected = {"model_screen": 20, "model_screen_repeats": 200, "grid_600": 600,
                    "grid_by_repeat": 6000, "joint_summary": 2, "joint_repeats": 20,
                    "outer_selections": 2000, "joint_selections": 100, "training_diagnostics": 300}
        self.assertEqual({k: len(df) for k, df in tables.items()}, expected)
        for df in tables.values():
            self.assertFalse(BLACKLIST.intersection(c.lower() for c in df.columns))
        choices = tables["outer_selections"]
        self.assertTrue(choices.query("scope == 'cap'").k.between(1, 7).all())
        self.assertTrue(choices.query("scope == 'free'").k.between(1, 30).all())
        self.assertGreater(choices.query("scope == 'free'").k.max(), 7)
        wins = choices.groupby(["scope", "repeat", "fold"]).winner.sum()
        self.assertTrue(wins.eq(1).all())
        summary = tables["joint_summary"].set_index("scope")
        self.assertAlmostEqual(summary.at["free", "mean_repeat_AUC"],
                               tables["joint_repeats"].query("scope == 'free'").AUC.mean())

    def test_fails_closed(self):
        with self.assertRaises(ValueError):
            nested.fit_grid(self.X, self.y, self.train, self.train[:2], SEED)
        with self.assertRaises(ValueError):
            nested.rankers(self.X.iloc[:, :29], self.y, SEED)
        with self.assertRaises(ValueError):
            nested.choose(self.y.to_numpy(), np.full((nested.GRID, len(self.y)), np.nan), 30)


if __name__ == "__main__":
    unittest.main()
