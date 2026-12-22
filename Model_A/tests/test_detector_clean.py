"""Unit tests for Model A's final clean principled OOD scorer (`clean_conformal_iut_v3` + Bonferroni FWER)."""

from __future__ import annotations

import ast
import math
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ood_scoring import (
    NUM_HYPOTHESES,
    PrincipledOODScorer,
    bonferroni_threshold,
    ecdf_lower_tail,
    l2_normalize,
    logsumexp,
    mahalanobis_distance,
    mean_top_k,
)


def _make_synthetic_scorer(
    *,
    n_tr: int = 20,
    n_bg: int = 20,
    dim: int = 16,
    num_classes: int = 10,
    swine_ids: list[int] | None = None,
    k: int = 5,
    temperature: float = 1.0,
    percentile: float = 5.0,
    seed: int = 0,
) -> PrincipledOODScorer:
    rng = np.random.default_rng(seed)
    swine_ids = swine_ids or [2, 3, 4]
    U_tr = l2_normalize(rng.normal(loc=1.0, scale=0.3, size=(n_tr, dim)))
    U_bg = l2_normalize(rng.normal(loc=-1.0, scale=0.3, size=(n_bg, dim)))
    mu_boar = np.mean(U_tr, axis=0, keepdims=True)
    mu_bg = np.mean(U_bg, axis=0, keepdims=True)
    prec_boar = np.eye(dim, dtype=np.float64) * 2.0
    prec_bg = np.eye(dim, dtype=np.float64) * 1.5
    W_fc = rng.normal(scale=0.5, size=(num_classes, dim))
    b_fc = rng.normal(scale=0.1, size=(num_classes,))
    ref = np.linspace(-2.0, 2.0, 40, dtype=np.float64)
    s_va = np.linspace(0.05, 0.95, 100)
    return PrincipledOODScorer(
        U_tr=U_tr,
        U_bg=U_bg,
        mu_boar=mu_boar,
        mu_bg=mu_bg,
        prec_boar=prec_boar,
        prec_bg=prec_bg,
        db_mu=-1.0,
        db_std=1.0,
        kb_mu=0.5,
        kb_std=0.2,
        rm_mu=0.0,
        rm_std=1.0,
        kg_mu=0.0,
        kg_std=0.5,
        sem_mu=0.0,
        sem_std=2.0,
        ref_open_sorted=ref,
        ref_fg_sorted=ref,
        ref_sem_sorted=ref,
        ref_open_scale=1.0,
        ref_fg_scale=1.0,
        ref_sem_scale=1.0,
        swine_class_ids=np.array(swine_ids, dtype=np.int32),
        k=k,
        semantic_temperature=temperature,
        W_fc=W_fc,
        b_fc=b_fc,
        s_va=s_va,
        percentile=percentile,
    )


class TestMathPrimitives(unittest.TestCase):
    def test_l2_normalize_unit_length(self):
        x = np.array([[3.0, 4.0], [0.0, 0.0], [-1.0, 2.0]], dtype=np.float64)
        u = l2_normalize(x)
        self.assertAlmostEqual(float(np.linalg.norm(u[0])), 1.0, places=9)
        self.assertAlmostEqual(float(np.linalg.norm(u[1])), 0.0, places=9)
        self.assertAlmostEqual(float(np.linalg.norm(u[2])), 1.0, places=9)

    def test_logsumexp_stability(self):
        x = np.array([[1000.0, 1000.0, 1000.0], [-1000.0, -1000.0, -1000.0]])
        out = logsumexp(x, axis=1)
        self.assertAlmostEqual(float(out[0]), 1000.0 + math.log(3.0), places=9)
        self.assertAlmostEqual(float(out[1]), -1000.0 + math.log(3.0), places=9)

    def test_ecdf_lower_tail_bounds_and_monotonicity(self):
        ref = np.linspace(-2.0, 2.0, 50)
        xs = np.array([-20.0, -5.0, -2.1, -2.0, 0.0, 2.0, 10.0])
        ps = ecdf_lower_tail(xs, ref, 0.5)
        self.assertTrue(np.all(np.isfinite(ps)))
        self.assertTrue(np.all((ps > 0.0) & (ps <= 1.0)))
        for i in range(len(xs) - 1):
            self.assertLessEqual(float(ps[i]), float(ps[i + 1]))
        self.assertLess(float(ps[-1]), 1.0)

    def test_mahalanobis_identity(self):
        X = np.array([[3.0, 4.0], [0.0, 0.0]])
        mu = np.zeros((1, 2))
        prec = np.eye(2)
        d = mahalanobis_distance(X, mu, prec)
        np.testing.assert_allclose(d, np.array([5.0, 0.0]), atol=1e-6)

    def test_mean_top_k_clamps_to_bank_size(self):
        sim = np.array([[0.1, 0.9, 0.5]])
        self.assertAlmostEqual(float(mean_top_k(sim, 2)[0]), 0.7, places=12)
        self.assertAlmostEqual(float(mean_top_k(sim, 10)[0]), 0.5, places=12)

    def test_bonferroni_threshold_formula(self):
        self.assertAlmostEqual(bonferroni_threshold(5.0, NUM_HYPOTHESES), 0.05 / 3.0, places=12)
        self.assertAlmostEqual(bonferroni_threshold(10.0, NUM_HYPOTHESES), 0.10 / 3.0, places=12)
        self.assertEqual(bonferroni_threshold(0.0, NUM_HYPOTHESES), 0.0)


class TestPrincipledOODScorer(unittest.TestCase):
    def test_score_bounds_and_single_batch_parity(self):
        scorer = _make_synthetic_scorer(seed=7)
        rng = np.random.default_rng(11)
        batch = rng.normal(size=(12, 16)).astype(np.float32)
        batch_scores = scorer.score(batch)
        self.assertIsInstance(batch_scores, np.ndarray)
        self.assertEqual(batch_scores.shape, (12,))
        self.assertEqual(batch_scores.dtype, np.float32)
        self.assertTrue(np.all((batch_scores >= 0.0) & (batch_scores <= 1.0)))
        self.assertTrue(np.all(np.isfinite(batch_scores)))

        for i in range(len(batch)):
            single = scorer.score(batch[i])
            self.assertIsInstance(single, float)
            self.assertAlmostEqual(single, float(batch_scores[i]), places=6)

    def test_empty_input_returns_empty_array(self):
        scorer = _make_synthetic_scorer()
        out = scorer.score(np.empty((0, 16), dtype=np.float32))
        self.assertEqual(out.shape, (0,))
        self.assertEqual(out.dtype, np.float32)

    def test_boar_like_beats_bg_like_and_non_swine(self):
        scorer = _make_synthetic_scorer(seed=3, swine_ids=[0, 1, 2])
        boar_vec = scorer.mu_boar[0] + 0.5 * np.mean(scorer.W_fc[scorer.swine_class_ids], axis=0)
        bg_vec = scorer.mu_bg[0] + 0.5 * np.mean(scorer.W_fc[scorer.other_class_ids], axis=0)
        self.assertGreater(scorer.score(boar_vec), scorer.score(bg_vec))

    def test_far_from_bg_cannot_boost_p_fg_above_one(self):
        """A point far from BG gets bounded p_fg <= 1.0 and score == min(p_open, p_fg, p_sem)."""
        scorer = _make_synthetic_scorer(seed=5)
        comps = scorer.score_components(np.array([10.0] + [-10.0] * 15, dtype=np.float32))
        self.assertLessEqual(float(comps["p_fg"][0]), 1.0)
        self.assertGreater(float(comps["p_fg"][0]), 0.0)
        self.assertLessEqual(float(comps["p_open"][0]), 1.0)
        self.assertLessEqual(float(comps["p_sem"][0]), 1.0)
        expected = min(float(comps["p_open"][0]), float(comps["p_fg"][0]), float(comps["p_sem"][0]))
        self.assertAlmostEqual(float(comps["score"][0]), expected, places=12)

    def test_zero_vector_handled_gracefully(self):
        scorer = _make_synthetic_scorer()
        s = scorer.score(np.zeros(16, dtype=np.float32))
        self.assertTrue(math.isfinite(s))
        self.assertGreaterEqual(s, 0.0)
        self.assertLessEqual(s, 1.0)

    def test_threshold_monotonicity_with_percentile(self):
        s_low = _make_synthetic_scorer(percentile=1.0)
        s_mid = _make_synthetic_scorer(percentile=5.0)
        s_high = _make_synthetic_scorer(percentile=20.0)
        self.assertLess(s_low.auto_threshold, s_mid.auto_threshold)
        self.assertLess(s_mid.auto_threshold, s_high.auto_threshold)
        self.assertAlmostEqual(s_mid.auto_threshold, 0.05 / 3.0, places=12)

    def test_universal_class_symmetry_no_special_ood_class(self):
        """Non-swine classes are treated strictly symmetrically under the same W_fc/b_fc structure."""
        dim = 8
        U_tr = l2_normalize(np.ones((6, dim)))
        U_bg = l2_normalize(-np.ones((6, dim)))
        W_fc = np.zeros((5, dim))
        W_fc[0, 0] = 5.0
        for c in range(1, 5):
            W_fc[c, c] = 5.0
        b_fc = np.zeros(5)
        ref = np.linspace(-2.0, 2.0, 20)
        scorer = PrincipledOODScorer(
            U_tr=U_tr,
            U_bg=U_bg,
            mu_boar=np.mean(U_tr, axis=0, keepdims=True),
            mu_bg=np.mean(U_bg, axis=0, keepdims=True),
            prec_boar=np.eye(dim),
            prec_bg=np.eye(dim),
            db_mu=0.0,
            db_std=1.0,
            kb_mu=0.0,
            kb_std=1.0,
            rm_mu=0.0,
            rm_std=1.0,
            kg_mu=0.0,
            kg_std=1.0,
            sem_mu=0.0,
            sem_std=1.0,
            ref_open_sorted=ref,
            ref_fg_sorted=ref,
            ref_sem_sorted=ref,
            ref_open_scale=1.0,
            ref_fg_scale=1.0,
            ref_sem_scale=1.0,
            swine_class_ids=np.array([0], dtype=np.int32),
            k=3,
            semantic_temperature=1.0,
            W_fc=W_fc,
            b_fc=b_fc,
            s_va=np.array([0.2, 0.5, 0.8]),
        )
        scores_other = []
        for c in range(1, 5):
            v = np.zeros(dim)
            v[c] = 1.0
            scores_other.append(scorer.score(v))
        for s in scores_other[1:]:
            self.assertAlmostEqual(s, scores_other[0], places=12)

    def test_invalid_inputs_rejected(self):
        scorer = _make_synthetic_scorer()
        with self.assertRaises(ValueError):
            scorer.score(np.zeros((2, 2, 16)))
        with self.assertRaises(ValueError):
            scorer.score(np.zeros(12))
        with self.assertRaises(ValueError):
            _make_synthetic_scorer(percentile=150.0)
        with self.assertRaises(ValueError):
            _make_synthetic_scorer(k=0)
        with self.assertRaises(ValueError):
            _make_synthetic_scorer(temperature=0.0)


class TestCleanCodeAudit(unittest.TestCase):
    def test_no_hardcoded_predator_species_lists_or_magic_bonuses(self):
        """Static AST check: ood_scoring.py and detector.py contain no OOD ImageNet ID lists or step bonuses."""
        forbidden_ids = {101, 269, 270, 271, 272, 273, 274, 275, 294, 295, 296, 297, 385, 386}
        forbidden_names = {"ood_predator_mask", "ood_penalty", "top3_swine_bonus", "has_confirmed_lead_boar"}

        for filename in ("ood_scoring.py", "detector.py"):
            src = (PROJECT_ROOT / "src" / filename).read_text(encoding="utf-8")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    self.assertNotIn(node.id, forbidden_names, f"Found forbidden name {node.id} in {filename}")
                if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
                    ints = {
                        el.value
                        for el in node.elts
                        if isinstance(el, ast.Constant) and isinstance(el.value, int)
                    }
                    overlap = ints & forbidden_ids
                    self.assertEqual(overlap, set(), f"Found hardcoded OOD ImageNet IDs {overlap} in {filename}")


class TestRealCleanBankIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank_path = PROJECT_ROOT / "model" / "clean_bank.npz"
        cls.has_bank = cls.bank_path.exists()

    def test_clean_bank_loads_and_matches_bonferroni_threshold(self):
        if not self.has_bank:
            self.skipTest("clean_bank.npz not present")
        with np.load(str(self.bank_path), allow_pickle=True) as d:
            self.assertEqual(str(d["schema_version"].item()), "clean_conformal_iut_v3")
            for forbidden in ("s_te", "s_ch", "chal_fnames", "chal_species", "chal_confs"):
                self.assertNotIn(forbidden, d.files)
            s_va = d["s_va"]
            tau_bonf = 0.05 / 3.0
            self.assertAlmostEqual(float(d["tau_95"]), tau_bonf, places=5)
            self.assertEqual(int(d["n_test_imgs"]), 0)
            self.assertEqual(int(d["n_test_boxes"]), 0)

            from detector import ModelAKNNFilter

            det = ModelAKNNFilter(bank_path=self.bank_path, device="cpu")
            summary = det.get_calibration_summary()
            expected_keys = {
                "model_path",
                "bank_path",
                "n_train_imgs",
                "n_train_boxes",
                "n_bg_patches",
                "n_val_imgs",
                "n_val_boxes",
                "n_test_imgs",
                "n_test_boxes",
                "percentile",
                "target_val_tpr",
                "calibrated_tau",
                "train_mean",
                "train_median",
                "val_mean",
                "val_median",
                "val_p01",
                "val_p05",
                "val_p10",
                "val_tpr_count",
                "val_tpr_pct",
                "test_mean",
                "test_median",
                "test_tpr_count",
                "test_tpr_pct",
                "bg_reject_pct",
            }
            self.assertTrue(expected_keys.issubset(summary.keys()))
            self.assertAlmostEqual(summary["calibrated_tau"], tau_bonf, places=6)
            self.assertAlmostEqual(summary["val_p05"], float(np.percentile(s_va, 5.0)), places=5)
            self.assertGreaterEqual(summary["val_tpr_pct"], 93.0)
            self.assertGreaterEqual(summary["val_bg_reject_pct"], 98.5)
            rng = np.random.default_rng(42)
            sample_batch = rng.normal(size=(5, 2048)).astype(np.float32)
            scores_batch = det.compute_calibrated_similarity(sample_batch)
            self.assertEqual(scores_batch.shape, (5,))
            for i in range(5):
                s_single = det.compute_calibrated_similarity(sample_batch[i])
                self.assertAlmostEqual(s_single, float(scores_batch[i]), places=6)


if __name__ == "__main__":
    unittest.main()
