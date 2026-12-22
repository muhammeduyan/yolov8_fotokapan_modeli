"""Unit tests for Model A's ViM (Wang et al., CVPR 2022) & IUT-ViM scorers."""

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

from ood_scoring import NUM_HYPOTHESES, bonferroni_threshold
from vim_ood import BoarViMScorer, IUTViMScorer, sigmoid, vim_residual


def _make_synthetic_vim(
    *,
    variant: str = "vim",
    dim: int = 16,
    subspace_dim: int = 4,
    num_classes: int = 10,
    swine_ids: list[int] | None = None,
    react_clip_c: float | None = 1.0,
    percentile: float = 5.0,
    seed: int = 0,
) -> tuple[BoarViMScorer, np.ndarray]:
    rng = np.random.default_rng(seed)
    swine_ids = swine_ids or [2, 3, 4]
    W_fc = rng.normal(scale=0.5, size=(num_classes, dim))
    b_fc = rng.normal(scale=0.2, size=(num_classes,))
    origin = -np.linalg.pinv(W_fc) @ b_fc
    Q, _ = np.linalg.qr(rng.normal(size=(dim, subspace_dim)))
    P = Q.T
    s_va = np.linspace(0.01, 0.99, 100) if variant != "vim_vanilla" else np.linspace(-5.0, 5.0, 100)
    scorer = BoarViMScorer(
        origin=origin,
        P=P,
        alpha=0.8,
        swine_class_ids=np.array(swine_ids, dtype=np.int32),
        temperature=1.0,
        W_fc=W_fc,
        b_fc=b_fc,
        s_va=s_va,
        variant=variant,
        react_clip_c=react_clip_c if variant == "vim_react" else None,
        percentile=percentile,
    )
    return scorer, Q


class TestViMMath(unittest.TestCase):
    def test_origin_identity_exact(self):
        rng = np.random.default_rng(1)
        W_fc = rng.normal(scale=0.3, size=(10, 20))
        b_fc = rng.normal(scale=0.5, size=(10,))
        u = -np.linalg.pinv(W_fc) @ b_fc
        X = rng.normal(size=(15, 20))
        lhs = (X - u[None, :]) @ W_fc.T
        rhs = X @ W_fc.T + b_fc[None, :]
        np.testing.assert_allclose(lhs, rhs, atol=1e-12)

    def test_residual_orthogonality_and_invariance(self):
        scorer, Q = _make_synthetic_vim(dim=16, subspace_dim=4, seed=42)
        rng = np.random.default_rng(9)
        # Point strictly inside affine subspace origin + span(P) -> residual == 0
        coeffs = rng.normal(size=(5, 4))
        in_subspace = scorer.origin[None, :] + coeffs @ scorer.P
        r_zero = vim_residual(in_subspace, scorer.origin, scorer.P)
        np.testing.assert_allclose(r_zero, np.zeros(5), atol=1e-12)

        # Adding an orthogonal component increases residual exactly by its norm
        raw = rng.normal(size=(3, 16))
        v_perp = raw - (raw @ Q) @ Q.T
        r_perp = vim_residual(in_subspace[:3] + v_perp, scorer.origin, scorer.P)
        np.testing.assert_allclose(r_perp, np.linalg.norm(v_perp, axis=1), atol=1e-12)

    def test_sigmoid_stability(self):
        vals = sigmoid(np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0]))
        self.assertTrue(np.all(np.isfinite(vals)))
        self.assertGreaterEqual(float(vals[0]), 0.0)
        self.assertLess(float(vals[0]), 1e-100)
        self.assertLess(float(vals[0]), float(vals[1]))
        self.assertAlmostEqual(float(vals[2]), 0.5, places=12)
        self.assertEqual(float(vals[-1]), 1.0)


class TestViMScorers(unittest.TestCase):
    def test_single_batch_parity_and_bounds_all_variants(self):
        rng = np.random.default_rng(13)
        batch = rng.normal(size=(10, 16)).astype(np.float32)
        for variant in ("vim", "vim_react", "vim_vanilla"):
            scorer, _ = _make_synthetic_vim(variant=variant, seed=7)
            bs = scorer.score(batch)
            self.assertEqual(bs.shape, (10,))
            self.assertEqual(bs.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(bs)))
            if variant != "vim_vanilla":
                self.assertTrue(np.all((bs >= 0.0) & (bs <= 1.0)))
            for i in range(len(batch)):
                s = scorer.score(batch[i])
                self.assertIsInstance(s, float)
                self.assertAlmostEqual(s, float(bs[i]), places=5)

    def test_empty_input_and_invalid_args(self):
        scorer, _ = _make_synthetic_vim(variant="vim")
        out = scorer.score(np.empty((0, 16), dtype=np.float32))
        self.assertEqual(out.shape, (0,))
        self.assertEqual(out.dtype, np.float32)
        with self.assertRaises(ValueError):
            scorer.score(np.zeros((2, 2, 16)))
        with self.assertRaises(ValueError):
            scorer.score(np.zeros(8))
        with self.assertRaises(ValueError):
            _make_synthetic_vim(variant="unknown_variant")
        with self.assertRaises(ValueError):
            _make_synthetic_vim(variant="vim_react", react_clip_c=None)

    def test_react_clipping_is_applied(self):
        scorer, _ = _make_synthetic_vim(variant="vim_react", react_clip_c=0.5, seed=3)
        v_big = np.full(16, 10.0, dtype=np.float64)
        v_clipped = np.full(16, 0.5, dtype=np.float64)
        self.assertAlmostEqual(scorer.score(v_big), scorer.score(v_clipped), places=6)

    def test_universal_class_symmetry_boar_vim(self):
        dim = 8
        W_fc = np.zeros((5, dim))
        W_fc[0, 0] = 4.0
        for c in range(1, 5):
            W_fc[c, c] = 4.0
        b_fc = np.zeros(5)
        P = np.zeros((1, dim))
        P[0, 0] = 1.0
        scorer = BoarViMScorer(
            origin=np.zeros(dim),
            P=P,
            alpha=0.5,
            swine_class_ids=np.array([0], dtype=np.int32),
            temperature=1.0,
            W_fc=W_fc,
            b_fc=b_fc,
            s_va=np.linspace(0.1, 0.9, 10),
            variant="vim",
        )
        scores_other = []
        for c in range(1, 5):
            v = np.zeros(dim)
            v[c] = 1.0
            scores_other.append(scorer.score(v))
        for s in scores_other[1:]:
            self.assertAlmostEqual(s, scores_other[0], places=12)

    def test_threshold_monotonicity_with_percentile(self):
        s_low, _ = _make_synthetic_vim(percentile=1.0)
        s_mid, _ = _make_synthetic_vim(percentile=5.0)
        s_high, _ = _make_synthetic_vim(percentile=20.0)
        self.assertLess(s_low.auto_threshold, s_mid.auto_threshold)
        self.assertLess(s_mid.auto_threshold, s_high.auto_threshold)


class TestViMCleanCodeAudit(unittest.TestCase):
    def test_no_hardcoded_predator_ids_or_magic_bonuses(self):
        forbidden_ids = {101, 269, 270, 271, 272, 273, 274, 275, 294, 295, 296, 297, 385, 386}
        forbidden_names = {"ood_predator_mask", "ood_penalty", "top3_swine_bonus", "has_confirmed_lead_boar"}
        for filename in ("vim_ood.py", "detector.py", "predict.py"):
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


class TestRealViMBankIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vim_bank = PROJECT_ROOT / "model" / "vim_bank.npz"
        cls.clean_bank = PROJECT_ROOT / "model" / "clean_bank.npz"
        cls.has_banks = cls.vim_bank.exists() and cls.clean_bank.exists()

    def test_vim_bank_zero_leakage_and_compact(self):
        if not self.has_banks:
            self.skipTest("vim_bank.npz not present")
        size_mb = self.vim_bank.stat().st_size / (1024.0 * 1024.0)
        self.assertLess(size_mb, 2.0, f"Expected compact vim_bank.npz (<2 MB), got {size_mb:.3f} MB")
        with np.load(str(self.vim_bank), allow_pickle=True) as d:
            self.assertEqual(str(d["schema_version"].item()), "vim_bank_v1")
            for forbidden in ("s_te", "s_ch", "chal_fnames", "chal_species", "chal_confs"):
                self.assertNotIn(forbidden, d.files)
            self.assertEqual(int(d["n_test_imgs"]), 0)
            self.assertEqual(int(d["n_test_boxes"]), 0)

    def test_detector_all_ood_modes_load_and_score(self):
        if not self.has_banks:
            self.skipTest("vim_bank.npz / clean_bank.npz not present")
        from detector import ModelAKNNFilter

        rng = np.random.default_rng(123)
        vecs = rng.normal(size=(4, 2048)).astype(np.float32)

        for mode in ("clean", "vim", "vim_react", "vim_vanilla", "iut_vim", "legacy"):
            det = ModelAKNNFilter(ood_mode=mode, device="cpu")
            summary = det.get_calibration_summary()
            self.assertEqual(summary["ood_mode"], mode)
            self.assertGreater(summary["bank_size_mb"], 0.0)
            batch = det.compute_calibrated_similarity(vecs)
            self.assertEqual(batch.shape, (4,))
            self.assertTrue(np.all(np.isfinite(batch)))
            for i in range(4):
                single = det.compute_calibrated_similarity(vecs[i])
                self.assertAlmostEqual(single, float(batch[i]), places=5)
            if mode in ("clean", "iut_vim"):
                self.assertAlmostEqual(summary["calibrated_tau"], bonferroni_threshold(5.0, NUM_HYPOTHESES), places=6)

        # Verify exact Wang et al. origin identity on real ResNet-50 head + real vim_bank.npz
        det_vim = ModelAKNNFilter(ood_mode="vim", device="cpu")
        u = det_vim.scorer.origin
        W = det_vim.scorer.W_fc
        b = det_vim.scorer.b_fc
        lhs = (vecs.astype(np.float64) - u[None, :]) @ W.T
        rhs = vecs.astype(np.float64) @ W.T + b[None, :]
        np.testing.assert_allclose(lhs, rhs, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
