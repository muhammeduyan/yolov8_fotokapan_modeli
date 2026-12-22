"""Unit tests for Model A's 100% YOLO-internal Energy, ViM, and ReAct+DICE OOD scorers."""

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

from yolo_logit_ood import (
    YOLO_INTERNAL_MODES,
    YoloEnergyScorer,
    YoloReactDiceScorer,
    YoloViMScorer,
)


def _make_shared(dim: int = 8, nl: int = 3):
    rng = np.random.default_rng(5)
    W_list = [rng.normal(scale=0.4, size=(dim,)) for _ in range(nl)]
    b_list = [float(rng.normal(scale=0.2)) for _ in range(nl)]
    strides = np.array([8.0, 16.0, 32.0], dtype=np.float32)
    return W_list, b_list, strides, rng


class TestYoloLogitMath(unittest.TestCase):
    def test_energy_exact_softplus_and_parity(self):
        W_list, b_list, strides, rng = _make_shared()
        sc = YoloEnergyScorer(
            W_list=W_list, b_list=b_list, strides=strides, temperature=1.0,
            s_va=np.linspace(0.2, 4.0, 50),
        )
        feats = rng.normal(size=(6, 8)).astype(np.float32)
        scales = np.array([0, 1, 2, 0, 1, 2], dtype=np.int32)
        bs = sc.score_batch(feats, scales)
        for i in range(6):
            s = int(scales[i])
            z = float(feats[i].astype(np.float64) @ W_list[s] + b_list[s])
            expected = math.log(1.0 + math.exp(z))
            self.assertAlmostEqual(float(bs[i]), expected, places=5)
            self.assertAlmostEqual(sc.score(feats[i], s), float(bs[i]), places=6)
        self.assertEqual(sc.score_batch(np.empty((0, 8)), np.empty((0,), dtype=np.int32)).shape, (0,))

    def test_vim_yolo_residual_orthogonality_and_raw_match(self):
        W_list, b_list, strides, rng = _make_shared(dim=8, nl=3)
        origins, subspaces = [], []
        for s in range(3):
            W = W_list[s].reshape(1, -1)
            u = -np.linalg.pinv(W) @ np.array([b_list[s]])
            Q, _ = np.linalg.qr(rng.normal(size=(8, 4)))
            origins.append(u)
            subspaces.append(Q.T)
        sc = YoloViMScorer(
            W_list=W_list, b_list=b_list, origins=origins, subspaces=subspaces,
            alphas=[0.5, 0.5, 0.5],
            refs_sorted=[np.linspace(-2, 2, 20) for _ in range(3)],
            scales=[0.5, 0.5, 0.5],
            strides=strides, s_va=np.linspace(0.01, 0.99, 50),
            use_ecdf=False,
        )
        # Point inside affine subspace origin + span(P) has residual == 0 -> v_raw == z
        c = rng.normal(size=(4,))
        h_in = origins[0] + c @ subspaces[0]
        expected_z = float(h_in @ W_list[0] + b_list[0])
        self.assertAlmostEqual(sc.score(h_in, 0), expected_z, places=5)

    def test_react_dice_clipping_and_sparsity_mask(self):
        W_list, b_list, strides, rng = _make_shared(dim=8, nl=3)
        clips = [np.full(8, 0.5) for _ in range(3)]
        masks = [np.array([1, 1, 0, 0, 0, 0, 0, 0], dtype=np.float64) for _ in range(3)]
        sc = YoloReactDiceScorer(
            W_list=W_list, b_list=b_list, clips=clips, masks=masks,
            strides=strides, temperature=1.0, s_va=np.linspace(0.1, 3.0, 50),
        )
        # Upper clipping idempotence
        v_big = np.full(8, 10.0, dtype=np.float32)
        v_clip = np.full(8, 0.5, dtype=np.float32)
        self.assertAlmostEqual(sc.score(v_big, 1), sc.score(v_clip, 1), places=6)
        # Zeroed DICE channels have zero effect on score
        v_other = v_clip.copy()
        v_other[2:] = -99.0
        self.assertAlmostEqual(sc.score(v_clip, 1), sc.score(v_other, 1), places=6)

    def test_threshold_monotonicity(self):
        W_list, b_list, strides, _ = _make_shared()
        s_lo = YoloEnergyScorer(W_list=W_list, b_list=b_list, strides=strides, temperature=1.0, s_va=np.linspace(0, 5, 100), percentile=1.0)
        s_hi = YoloEnergyScorer(W_list=W_list, b_list=b_list, strides=strides, temperature=1.0, s_va=np.linspace(0, 5, 100), percentile=20.0)
        self.assertLess(s_lo.auto_threshold, s_hi.auto_threshold)


class TestYoloLogitCleanCodeAudit(unittest.TestCase):
    def test_no_hardcoded_predator_ids_or_magic_bonuses(self):
        forbidden_ids = {101, 269, 270, 271, 272, 273, 274, 275, 294, 295, 296, 297, 385, 386}
        forbidden_names = {"ood_predator_mask", "ood_penalty", "top3_swine_bonus", "has_confirmed_lead_boar"}
        for filename in ("yolo_logit_ood.py", "detector.py", "predict.py"):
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


class TestRealYoloLogitBankIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank_path = PROJECT_ROOT / "model" / "yolo_logit_ood_bank.npz"
        cls.has_bank = cls.bank_path.exists()

    def test_bank_zero_leakage_and_tiny_size(self):
        if not self.has_bank:
            self.skipTest("yolo_logit_ood_bank.npz not present")
        size_mb = self.bank_path.stat().st_size / (1024.0 * 1024.0)
        self.assertLess(size_mb, 0.2, f"Expected tiny yolo_logit_ood_bank.npz (<0.2 MB), got {size_mb:.3f} MB")
        with np.load(str(self.bank_path), allow_pickle=True) as d:
            self.assertEqual(str(d["schema_version"].item()), "yolo_logit_ood_bank_v1")
            for forbidden in ("U_tr", "U_bg", "s_te", "s_ch", "chal_fnames", "chal_species", "chal_confs"):
                self.assertNotIn(forbidden, d.files)
            self.assertEqual(int(d["n_test_imgs"]), 0)
            self.assertEqual(int(d["n_test_boxes"]), 0)
            for s in range(int(d["nl"])):
                m = np.asarray(d[f"rd_mask_s{s}"])
                self.assertTrue(np.all((m == 0.0) | (m == 1.0)))

    def test_all_yolo_internal_modes_skip_resnet50(self):
        if not self.has_bank:
            self.skipTest("yolo_logit_ood_bank.npz not present")
        from detector import ModelAKNNFilter

        rng = np.random.default_rng(9)
        feats = rng.normal(size=(3, 80)).astype(np.float32)
        scales = np.array([0, 1, 2], dtype=np.int32)

        for mode in YOLO_INTERNAL_MODES:
            det = ModelAKNNFilter(ood_mode=mode, device="cpu")
            self.assertIsNone(det.resnet_backbone, f"ResNet-50 must NOT load in {mode}")
            summary = det.get_calibration_summary()
            self.assertEqual(summary["ood_mode"], mode)
            self.assertGreater(summary["bank_size_mb"], 0.0)
            bs = det.compute_calibrated_similarity(feats, scale_indices=scales)
            self.assertEqual(bs.shape, (3,))
            self.assertTrue(np.all(np.isfinite(bs)))
            self.assertAlmostEqual(det.compute_calibrated_similarity(feats[0], scale_indices=0), float(bs[0]), places=6)


if __name__ == "__main__":
    unittest.main()
