"""Unit tests for core LSG gating, calibration, and evaluation logic."""
import unittest

import numpy as np

from lsg.baseline import StatisticalGate
from lsg.evaluate import compute_ece, compute_net_utility, evaluate
from lsg.model import LSGEnsemble


class TestEvaluate(unittest.TestCase):
    def test_compute_ece_perfect_calibration(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        probs = np.array([0.05, 0.05, 0.95, 0.95])
        ece = compute_ece(y_true, probs, n_bins=10)
        self.assertAlmostEqual(ece, 0.05, places=6)

    def test_compute_net_utility(self) -> None:
        self.assertAlmostEqual(compute_net_utility(0.8, 0.5, lam=0.3), 0.65, places=6)

    def test_evaluate_returns_expected_keys(self) -> None:
        y_true = np.array([1, 0, 1, 0, 1, 0])
        y_pred = np.array([1, 0, 1, 1, 0, 0])
        probs = np.array([0.9, 0.1, 0.8, 0.6, 0.4, 0.2])
        metrics = evaluate(y_true, y_pred, probs)
        for key in ("precision", "recall", "f1", "roc_auc", "auprc", "ece", "write_rate", "net_utility"):
            self.assertIn(key, metrics)
            self.assertFalse(np.isnan(metrics[key]))


class TestStatisticalGate(unittest.TestCase):
    def test_predict_binary_output(self) -> None:
        rng = np.random.default_rng(0)
        embs = rng.normal(size=(10, 16))
        gate = StatisticalGate()
        preds = gate.predict(embs)
        self.assertEqual(preds.shape, (10,))
        self.assertTrue(set(np.unique(preds)).issubset({0, 1}))
        self.assertEqual(preds[0], 1)


class TestLSGEnsemble(unittest.TestCase):
    def test_fit_and_predict_shapes(self) -> None:
        rng = np.random.default_rng(42)
        X = rng.normal(size=(40, 12)).astype(np.float32)
        y = np.array([0, 1] * 20)
        domains = np.array(["taskoriented"] * 40)

        model = LSGEnsemble(use_adapter=True, calibrate=True)
        model.fit(X, y, domains)
        probs = model.predict_proba(X[:8], domains[:8])
        preds = model.predict(X[:8], domains[:8])

        self.assertEqual(probs.shape, (8,))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))
        self.assertTrue(set(np.unique(preds)).issubset({0, 1}))


if __name__ == "__main__":
    unittest.main()
