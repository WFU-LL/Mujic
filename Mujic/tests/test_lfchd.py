"""Unit tests for Leaf-First Consistent Hierarchical Decoding (LFCHD)."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from mujic.lfchd import (
    LABEL_ORDER,
    apply_lfchd_to_ensemble_csv,
    assert_lfchd_consistency,
    leaf_first_hierarchy,
    renormalize_leaf_probs,
)

ROOT = Path(__file__).resolve().parents[1]
DEV94 = (
    ROOT
    / "mujic/gate_runs/phase2_dev94_readonly"
)
ENSEMBLE_CSV = DEV94 / "ensemble_patient_probs_b0.csv"


class TestLFCHDCore(unittest.TestCase):
    def test_label_order(self) -> None:
        self.assertEqual(
            LABEL_ORDER,
            (
                "negative",
                "EGFR19",
                "EGFR21",
                "EGFR19_TP53",
                "EGFR21_TP53",
            ),
        )

    def test_hierarchy_formulas_on_simplex(self) -> None:
        p = np.array([0.1, 0.2, 0.3, 0.25, 0.15], dtype=np.float64)
        out = leaf_first_hierarchy(p)
        p_pos = 1.0 - p[0]
        self.assertAlmostEqual(float(out["p_positive"][0]), p_pos)
        self.assertAlmostEqual(
            float(out["p_EGFR19_subtype_given_positive"][0]), (p[1] + p[3]) / p_pos
        )
        self.assertAlmostEqual(
            float(out["p_EGFR21_subtype_given_positive"][0]), (p[2] + p[4]) / p_pos
        )
        self.assertAlmostEqual(
            float(out["p_TP53_positive_given_positive"][0]), (p[3] + p[4]) / p_pos
        )
        self.assertAlmostEqual(
            float(out["p_TP53_negative_given_positive"][0]), (p[1] + p[2]) / p_pos
        )

    def test_reconstruction_identity(self) -> None:
        rng = np.random.default_rng(0)
        raw = rng.random((64, 5))
        leaf = renormalize_leaf_probs(raw)
        info = assert_lfchd_consistency(leaf, atol=1e-12)
        self.assertTrue(info["passed"])
        self.assertEqual(info["n_pred_changed"], 0)

    def test_pure_negative_row(self) -> None:
        p = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
        out = leaf_first_hierarchy(p)
        self.assertAlmostEqual(float(out["p_positive"][0]), 0.0)
        self.assertEqual(int(out["leaf_pred"][0]), 0)
        self.assertTrue(bool(out["prediction_unchanged"][0]))
        np.testing.assert_allclose(out["reconstructed"][0], p, atol=1e-15)

    def test_does_not_claim_metric_change(self) -> None:
        """LFCHD must not alter five-class argmax — no accuracy 'gain'."""
        rng = np.random.default_rng(1)
        leaf = renormalize_leaf_probs(rng.random((32, 5)))
        out = leaf_first_hierarchy(leaf)
        self.assertTrue(np.all(out["prediction_unchanged"]))
        self.assertEqual(
            int((out["leaf_pred"] != out["reconstructed_pred"]).sum()), 0
        )


@unittest.skipUnless(ENSEMBLE_CSV.is_file(), "dev94 ensemble CSV missing")
class TestLFCHDDev94Ensemble(unittest.TestCase):
    def test_dev94_ensemble_consistency_and_macro_f1(self) -> None:
        df = pd.read_csv(ENSEMBLE_CSV)
        self.assertEqual(len(df), 94)
        probs = df[[f"prob_{i}" for i in range(5)]].to_numpy(dtype=np.float64)
        info = assert_lfchd_consistency(probs, atol=1e-12)
        y = df["true_label"].to_numpy()
        pred = probs.argmax(axis=1)
        f1 = float(
            f1_score(y, pred, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0)
        )
        self.assertEqual(info["n"], 94)
        self.assertEqual(info["n_pred_changed"], 0)
        self.assertLessEqual(info["max_abs_diff"], 1e-12)
        self.assertAlmostEqual(f1, 0.91135, places=5)

    def test_write_full_lfchd_csv(self) -> None:
        out = DEV94 / "patient_probs_b0_ensemble_leaf_first_hierarchy.csv"
        summary = apply_lfchd_to_ensemble_csv(str(ENSEMBLE_CSV), str(out))
        self.assertEqual(summary["n_patients"], 94)
        self.assertEqual(summary["n_prediction_unchanged"], 94)
        self.assertLessEqual(summary["max_reconstruction_abs_diff"], 1e-12)
        self.assertAlmostEqual(summary["macro_f1"], 0.91135, places=5)
        df = pd.read_csv(out)
        self.assertEqual(len(df), 94)
        self.assertTrue(bool(df["prediction_unchanged"].all()))


if __name__ == "__main__":
    unittest.main()
