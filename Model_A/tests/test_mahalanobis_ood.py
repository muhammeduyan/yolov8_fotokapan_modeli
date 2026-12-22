"""Unit tests for Model A's standalone Mahalanobis OOD scorers."""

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

from mahalanobis_ood import ResNetMahalanobisScorer, YoloMahalanobisScorer
from ood_scoring import l2_normalize


def _make_resnet_maha(dim: int = 16, percentile: float = 5.0) -> ResNetMahalanobisScorer:
    rng = np.random.default_rng(7)
    mu = l2_normalize(rng.normal(loc=1.0, size=(1, dim)))
    prec = np.eye(dim, dtype=np.float32) * 3.0
    ref = np.linspace(-5.0, -0.5, 50)
    s_va = np.linspace(0.02, 0.98, 100)
    return ResNetMahalanobisScorer(
        mu_boar=mu,
        prec_boar=prec,
        ref_maha_sorted=ref,
        ref_maha_scale=0.5,
        s_va=s_va,
        percentile=percentile,
    )


def _make_yolo_maha(dim: int = 8, nl: int = 3, percentile: float = 5.0) -> YoloMahalanobisScorer:
    rng = np.random.default_rng(11)
    means = [l2_normalize(rng.normal(loc=1.0, size=(1, dim))) for _ in range(nl)]
    precs = [np.eye(dim, dtype=np.float32) * (2.0 + s) for s in range(nl)]
    refs = [np.linspace(-4.0, -0.2, 40) for _ in range(nl)]
    scales = [0.5 for _ in range(nl)]
    return YoloMahalanobisScorer(
        means=means,
        precs=precs,
        refs_sorted=refs,
        scales=scales,
        strides=np.array([8.0, 16.0, 32.0], dtype=np.float32),
        use_l2=True,
        s_va=np.linspace(0.01, 0.99, 100),
        percentile=percentile,
    )


class TestMahalanobisMathAndParity(unittest.TestCase):
    def test_resnet_maha_bounds_monotonicity_and_parity(self):
        sc = _make_resnet_maha()
        v_id = sc.mu_boar[0].copy()
        v_ood = -sc.mu_boar[0].copy()
        self.assertGreater(sc.score(v_id), sc.score(v_ood))

        batch = np.stack([v_id, v_ood, v_id * 0.5 + 0.1], axis=0).astype(np.float32)
        bs = sc.score(batch)
        self.assertEqual(bs.shape, (3,))
        self.assertTrue(np.all((bs >= 0.0) & (bs <= 1.0)))
        self.assertTrue(np.all(np.isfinite(bs)))
        for i in range(3):
            self.assertAlmostEqual(sc.score(batch[i]), float(bs[i]), places=6)

        empty = sc.score(np.empty((0, 16), dtype=np.float32))
        self.assertEqual(empty.shape, (0,))

    def test_yolo_maha_per_scale_parity_and_validation(self):
        sc = _make_yolo_maha()
        feats = np.stack([sc.means[0][0], -sc.means[1][0], sc.means[2][0]], axis=0).astype(np.float32)
        scales = np.array([0, 1, 2], dtype=np.int32)
        bs = sc.score_batch(feats, scales)
        self.assertEqual(bs.shape, (3,))
        self.assertTrue(np.all((bs >= 0.0) & (bs <= 1.0)))
        self.assertGreater(float(bs[0]), float(bs[1]))
        for i in range(3):
            self.assertAlmostEqual(sc.score(feats[i], int(scales[i])), float(bs[i]), places=6)

        with self.assertRaises(ValueError):
            sc.score_batch(feats[:1], np.array([5], dtype=np.int32))
        self.assertEqual(sc.score_batch(np.empty((0, 8), dtype=np.float32), np.empty((0,), dtype=np.int32)).shape, (0,))

    def test_threshold_monotonicity(self):
        self.assertLess(_make_resnet_maha(percentile=1.0).auto_threshold, _make_resnet_maha(percentile=10.0).auto_threshold)
        self.assertLess(_make_yolo_maha(percentile=1.0).auto_threshold, _make_yolo_maha(percentile=10.0).auto_threshold)


class TestMahalanobisCleanCodeAudit(unittest.TestCase):
    def test_no_hardcoded_predator_ids_or_magic_bonuses(self):
        forbidden_ids = {101, 269, 270, 271, 272, 273, 274, 275, 294, 295, 296, 297, 385, 386}
        forbidden_names = {"ood_predator_mask", "ood_penalty", "top3_swine_bonus", "has_confirmed_lead_boar"}
        for filename in ("mahalanobis_ood.py", "detector.py", "predict.py"):
            src = (PROJECT_ROOT / "src" / filename).read_text(encoding="utf-8")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    self.assertNotIn(node.id, forbidden_names, f"Found {node.id} in {filename}")
                if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
                    ints = {
                        el.value
                        for el in node.elts
                        if isinstance(el, ast.Constant) and isinstance(el.value, int)
                    }
                    self.assertEqual(ints & forbidden_ids, set(), f"Found OOD IDs in {filename}")


class TestRealMahalanobisBankIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank_path = PROJECT_ROOT / "model" / "mahalanobis_bank.npz"
        cls.has_bank = cls.bank_path.exists()

    def test_bank_zero_leakage_zero_knn_and_pd_matrices(self):
        if not self.has_bank:
            self.skipTest("mahalanobis_bank.npz not present")
        with np.load(str(self.bank_path), allow_pickle=True) as d:
            self.assertEqual(str(d["schema_version"].item()), "mahalanobis_bank_v1")
            for forbidden in ("U_tr", "U_bg", "prec_bg", "s_te", "s_ch", "chal_fnames", "chal_species", "chal_confs"):
                self.assertNotIn(forbidden, d.files)
            self.assertEqual(int(d["n_test_imgs"]), 0)
            self.assertEqual(int(d["n_test_boxes"]), 0)
            # Check positive-definiteness of YOLO 80x80 precision matrices
            for s in range(int(d["yolo_nl"])):
                p = d[f"yolo_prec_s{s}"].astype(np.float64)
                min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (p + p.T))))
                self.assertGreater(min_eig, 0.0, f"yolo_prec_s{s} not PD: min_eig={min_eig}")

    def test_detector_loads_and_scores_both_mahalanobis_modes(self):
        if not self.has_bank:
            self.skipTest("mahalanobis_bank.npz not present")
        from detector import ModelAKNNFilter

        det_r = ModelAKNNFilter(ood_mode="mahalanobis", device="cpu")
        self.assertIsNotNone(det_r.resnet_backbone)
        sr = det_r.get_calibration_summary()
        self.assertEqual(sr["ood_mode"], "mahalanobis")
        rng = np.random.default_rng(42)
        rv = rng.normal(size=(3, 2048)).astype(np.float32)
        br = det_r.compute_calibrated_similarity(rv)
        self.assertEqual(br.shape, (3,))
        self.assertAlmostEqual(det_r.compute_calibrated_similarity(rv[0]), float(br[0]), places=6)

        det_y = ModelAKNNFilter(ood_mode="mahalanobis_yolo", device="cpu")
        self.assertIsNone(det_y.resnet_backbone)
        sy = det_y.get_calibration_summary()
        self.assertEqual(sy["ood_mode"], "mahalanobis_yolo")
        yv = rng.normal(size=(3, 80)).astype(np.float32)
        ys = np.array([0, 1, 2], dtype=np.int32)
        by = det_y.compute_calibrated_similarity(yv, scale_indices=ys)
        self.assertEqual(by.shape, (3,))
        self.assertAlmostEqual(det_y.compute_calibrated_similarity(yv[0], scale_indices=0), float(by[0]), places=6)


if __name__ == "__main__":
    unittest.main()
