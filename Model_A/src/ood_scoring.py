"""
Principled zero-leakage OOD scoring engine for Model A (`clean_conformal_iut_v3`).

Implements a 3-Hypothesis Conformal Intersection-Union Test (Berger 1982) with
exact textbook Bonferroni family-wise error control (alpha / 3) over frozen
2048-D ResNet-50 features (zero hardcoded OOD species lists, zero arbitrary
hand-tuned weights, zero step-function bonuses):

1. Hypothesis 1 — Open-Set One-Class Boar Manifold (`g_open` -> `p_open`):
   - Parametric: negative Ledoit-Wolf shrinkage Mahalanobis distance to the clean
     wild-boar distribution (`-d_boar`).
   - Non-parametric: cosine kNN similarity to the clean wild-boar bank (`knn_boar`).
   - Equal-weighted after train-only standardization: `g_open = 0.5 * (z_db + z_kb)`.

2. Hypothesis 2 — Bounded Local Forest Background Gate (`g_fg` -> `p_fg`):
   - Parametric: relative Ledoit-Wolf Mahalanobis (`d_bg - d_boar`).
   - Non-parametric: cosine kNN density gap (`knn_boar - knn_bg`).
   - Equal-weighted after train-only standardization: `g_fg = 0.5 * (z_rm + z_kg)`.
   - Mapped to a strictly bounded conformal p-value in `(0, 1]`, so being far
     from local forest background can never boost an OOD animal above 1.0 or
     compensate for failing `p_open` or `p_sem`.

3. Hypothesis 3 — Universal Semantic Swine Log-Odds (`g_sem` -> `p_sem`):
   - Computed over ALL 1,000 ImageNet classes using the pretrained linear head
     `(W_fc, b_fc)` at native temperature `T` (default `1.0`):
     `sem = T * (logsumexp(logits_swine / T) - logsumexp(logits_other / T))`,
     where `other = {0..999} \\ swine_class_ids`.
   - Standardized strictly using clean-train mean and std.

4. Joint Conformal Intersection-Union Score & Bonferroni Threshold:
   - Each statistic maps via lower-tail conformal ECDF p-value `ecdf_lower_tail(x, ref, scale)`
     with a smooth exponential lower tail below `ref[0]`.
   - `score = min(p_open, p_fg, p_sem)` ∈ [0, 1] (non-compensatory Berger 1982 IUT).
   - Default auto threshold: `tau = alpha / 3 = (percentile / 100.0) / 3.0`
     (`0.05 / 3 = 0.016667` at `percentile = 5.0`), controlling FWER <= alpha
     for true in-distribution wild boars without tuning on val/test/OOD.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SCHEMA_VERSION = "clean_conformal_iut_v3"
NUM_HYPOTHESES = 3
REQUIRED_BANK_KEYS = (
    "U_tr",
    "U_bg",
    "mu_boar",
    "mu_bg",
    "prec_boar",
    "prec_bg",
    "db_mu",
    "db_std",
    "kb_mu",
    "kb_std",
    "rm_mu",
    "rm_std",
    "kg_mu",
    "kg_std",
    "sem_mu",
    "sem_std",
    "ref_open_sorted",
    "ref_fg_sorted",
    "ref_sem_sorted",
    "ref_open_scale",
    "ref_fg_scale",
    "ref_sem_scale",
    "swine_class_ids",
    "k",
    "semantic_temperature",
    "s_va",
)


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize vectors along the last axis in float64."""
    arr = np.asarray(x, dtype=np.float64)
    return arr / (np.linalg.norm(arr, axis=-1, keepdims=True) + eps)


def logsumexp(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable log-sum-exp along the specified axis."""
    arr = np.asarray(x, dtype=np.float64)
    m = np.max(arr, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(arr - m), axis=axis, keepdims=True))).squeeze(axis)


def ecdf_lower_tail(x: np.ndarray, ref_sorted: np.ndarray, ref_scale: float) -> np.ndarray:
    """Conformal lower-tail ECDF p-value in (0, 1] with smooth exponential left tail."""
    x_arr = np.asarray(x, dtype=np.float64)
    ref = np.asarray(ref_sorted, dtype=np.float64)
    if ref.size == 0:
        raise ValueError("Reference ECDF array cannot be empty.")
    n = len(ref)
    base_p = 1.0 / (n + 2.0)
    p = (np.searchsorted(ref, x_arr, side="right") + 1.0) / (n + 2.0)
    below = x_arr < ref[0]
    if np.any(below):
        scale = max(float(ref_scale), 1e-8)
        tail = base_p * np.exp(np.clip((x_arr - ref[0]) / scale, -50.0, 0.0))
        p = np.where(below, tail, p)
    return np.clip(p, 1e-15, 1.0)


def mahalanobis_distance(X: np.ndarray, mu: np.ndarray, prec: np.ndarray) -> np.ndarray:
    """Compute Mahalanobis distance sqrt(max(0, (x - mu)^T prec (x - mu))) using float32 BLAS."""
    diff = np.asarray(X, dtype=np.float32) - np.asarray(mu, dtype=np.float32)
    proj = diff @ np.asarray(prec, dtype=np.float32)
    quad = np.sum(proj * diff, axis=1, dtype=np.float64)
    return np.sqrt(np.maximum(0.0, quad))


def mean_top_k(sim_matrix: np.ndarray, k: int) -> np.ndarray:
    """Return the row-wise mean of the k largest values in sim_matrix."""
    if sim_matrix.shape[1] == 0:
        raise ValueError("Reference bank cannot be empty for kNN scoring.")
    k_eff = min(int(k), sim_matrix.shape[1])
    top_k = np.partition(sim_matrix, -k_eff, axis=1)[:, -k_eff:]
    return np.mean(top_k, axis=1, dtype=np.float64)


def bonferroni_threshold(percentile: float, num_hypotheses: int = NUM_HYPOTHESES) -> float:
    """Compute exact Bonferroni FWER threshold alpha / m for alpha = percentile / 100."""
    if not (0.0 <= percentile <= 100.0):
        raise ValueError(f"percentile must be within [0, 100], got {percentile}")
    if num_hypotheses < 1:
        raise ValueError(f"num_hypotheses must be >= 1, got {num_hypotheses}")
    return float((float(percentile) / 100.0) / float(num_hypotheses))


class PrincipledOODScorer:
    """Pure-NumPy scorer implementing Model A's 3-hypothesis Conformal IUT OOD filter."""

    def __init__(
        self,
        *,
        U_tr: np.ndarray,
        U_bg: np.ndarray,
        mu_boar: np.ndarray,
        mu_bg: np.ndarray,
        prec_boar: np.ndarray,
        prec_bg: np.ndarray,
        db_mu: float,
        db_std: float,
        kb_mu: float,
        kb_std: float,
        rm_mu: float,
        rm_std: float,
        kg_mu: float,
        kg_std: float,
        sem_mu: float,
        sem_std: float,
        ref_open_sorted: np.ndarray,
        ref_fg_sorted: np.ndarray,
        ref_sem_sorted: np.ndarray,
        ref_open_scale: float,
        ref_fg_scale: float,
        ref_sem_scale: float,
        swine_class_ids: np.ndarray,
        k: int,
        semantic_temperature: float,
        W_fc: np.ndarray,
        b_fc: np.ndarray,
        s_va: np.ndarray,
        tau_95: float | None = None,
        tau_val_p05: float | None = None,
        percentile: float = 5.0,
        schema_version: str = DEFAULT_SCHEMA_VERSION,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not (0.0 <= percentile <= 100.0):
            raise ValueError(f"percentile must be within [0, 100], got {percentile}")

        # Keep float32 contiguous views for fast BLAS matmuls
        self.U_tr = np.ascontiguousarray(U_tr, dtype=np.float32)
        self.U_bg = np.ascontiguousarray(U_bg, dtype=np.float32)
        self.mu_boar = np.ascontiguousarray(mu_boar, dtype=np.float32).reshape(1, -1)
        self.mu_bg = np.ascontiguousarray(mu_bg, dtype=np.float32).reshape(1, -1)
        self.prec_boar = np.ascontiguousarray(prec_boar, dtype=np.float32)
        self.prec_bg = np.ascontiguousarray(prec_bg, dtype=np.float32)
        self.W_fc = np.ascontiguousarray(W_fc, dtype=np.float32)
        self.b_fc = np.asarray(b_fc, dtype=np.float64).reshape(-1)
        self.s_va = np.asarray(s_va, dtype=np.float64).reshape(-1)

        if self.U_tr.ndim != 2 or self.U_bg.ndim != 2:
            raise ValueError("Reference banks U_tr and U_bg must be 2-D arrays.")
        if self.U_tr.shape[0] == 0 or self.U_bg.shape[0] == 0:
            raise ValueError("Reference banks U_tr and U_bg cannot be empty.")
        if self.U_tr.shape[1] != self.U_bg.shape[1]:
            raise ValueError("Feature dimension mismatch between U_tr and U_bg.")

        self.feature_dim = int(self.U_tr.shape[1])
        if self.mu_boar.shape[1] != self.feature_dim or self.mu_bg.shape[1] != self.feature_dim:
            raise ValueError("Mean vector dimension mismatch with reference banks.")
        if self.prec_boar.shape != (self.feature_dim, self.feature_dim):
            raise ValueError(f"prec_boar must have shape ({self.feature_dim}, {self.feature_dim}).")
        if self.prec_bg.shape != (self.feature_dim, self.feature_dim):
            raise ValueError(f"prec_bg must have shape ({self.feature_dim}, {self.feature_dim}).")
        if self.W_fc.ndim != 2 or self.W_fc.shape[1] != self.feature_dim:
            raise ValueError("W_fc must be 2-D with columns matching feature_dim.")
        if self.b_fc.shape[0] != self.W_fc.shape[0]:
            raise ValueError("b_fc length must match W_fc row count.")
        if self.s_va.size == 0:
            raise ValueError("Validation score distribution s_va cannot be empty.")

        self.db_mu = float(db_mu)
        self.db_std = float(db_std)
        self.kb_mu = float(kb_mu)
        self.kb_std = float(kb_std)
        self.rm_mu = float(rm_mu)
        self.rm_std = float(rm_std)
        self.kg_mu = float(kg_mu)
        self.kg_std = float(kg_std)
        self.sem_mu = float(sem_mu)
        self.sem_std = float(sem_std)
        for name, std_val in (
            ("db_std", self.db_std),
            ("kb_std", self.kb_std),
            ("rm_std", self.rm_std),
            ("kg_std", self.kg_std),
            ("sem_std", self.sem_std),
        ):
            if not math.isfinite(std_val) or std_val <= 0.0:
                raise ValueError(f"{name} must be finite and strictly positive, got {std_val}")

        self.ref_open_sorted = np.asarray(ref_open_sorted, dtype=np.float64).reshape(-1)
        self.ref_fg_sorted = np.asarray(ref_fg_sorted, dtype=np.float64).reshape(-1)
        self.ref_sem_sorted = np.asarray(ref_sem_sorted, dtype=np.float64).reshape(-1)
        for name, arr in (
            ("ref_open_sorted", self.ref_open_sorted),
            ("ref_fg_sorted", self.ref_fg_sorted),
            ("ref_sem_sorted", self.ref_sem_sorted),
        ):
            if arr.size == 0:
                raise ValueError(f"{name} cannot be empty.")
            if not np.all(np.diff(arr) >= -1e-12):
                raise ValueError(f"{name} must be sorted in ascending order.")

        self.ref_open_scale = float(ref_open_scale)
        self.ref_fg_scale = float(ref_fg_scale)
        self.ref_sem_scale = float(ref_sem_scale)
        for name, scale_val in (
            ("ref_open_scale", self.ref_open_scale),
            ("ref_fg_scale", self.ref_fg_scale),
            ("ref_sem_scale", self.ref_sem_scale),
        ):
            if not math.isfinite(scale_val) or scale_val <= 0.0:
                raise ValueError(f"{name} must be finite and strictly positive, got {scale_val}")

        self.k = int(k)
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}")

        self.semantic_temperature = float(semantic_temperature)
        if not math.isfinite(self.semantic_temperature) or self.semantic_temperature <= 0.0:
            raise ValueError(
                f"semantic_temperature must be finite and strictly positive, got {self.semantic_temperature}"
            )

        self.swine_class_ids = np.asarray(swine_class_ids, dtype=np.int32).reshape(-1)
        num_classes = self.W_fc.shape[0]
        if self.swine_class_ids.size == 0:
            raise ValueError("swine_class_ids cannot be empty.")
        if np.any(self.swine_class_ids < 0) or np.any(self.swine_class_ids >= num_classes):
            raise ValueError(f"swine_class_ids out of valid range [0, {num_classes}).")

        all_ids = np.arange(num_classes, dtype=np.int32)
        other_mask = np.ones(num_classes, dtype=bool)
        other_mask[self.swine_class_ids] = False
        self.other_class_ids = all_ids[other_mask]
        if self.other_class_ids.size == 0:
            raise ValueError("At least one non-target class is required for log-odds.")

        self.percentile = float(percentile)
        self.tau_val_p05 = (
            float(tau_val_p05) if tau_val_p05 is not None else float(np.percentile(self.s_va, 5.0))
        )
        # Theoretical Bonferroni FWER threshold: alpha / 3 for alpha = percentile / 100
        self.auto_threshold = bonferroni_threshold(self.percentile, NUM_HYPOTHESES)
        self.tau_95 = float(tau_95) if tau_95 is not None else bonferroni_threshold(5.0, NUM_HYPOTHESES)

        self.schema_version = str(schema_version)
        self.metadata = metadata or {}

        # Precompute contiguous float32 transposed views for fast BLAS matmuls
        self._U_tr_T = np.ascontiguousarray(self.U_tr.T, dtype=np.float32)
        self._U_bg_T = np.ascontiguousarray(self.U_bg.T, dtype=np.float32)
        self._W_fc_T = np.ascontiguousarray(self.W_fc.T, dtype=np.float32)

    @classmethod
    def from_npz(
        cls,
        bank_path: str | Path,
        *,
        W_fc: np.ndarray,
        b_fc: np.ndarray,
        percentile: float = 5.0,
    ) -> "PrincipledOODScorer":
        """Load a PrincipledOODScorer from a clean_bank.npz artifact."""
        path = Path(bank_path)
        if not path.exists():
            raise FileNotFoundError(f"Clean reference bank not found: {path}")
        with np.load(str(path), allow_pickle=True) as data:
            missing = [key for key in REQUIRED_BANK_KEYS if key not in data.files]
            if missing:
                raise KeyError(
                    f"Bank {path} is missing required keys for {DEFAULT_SCHEMA_VERSION}: {missing}"
                )
            d = {key: data[key] for key in data.files}
        return cls.from_bank_dict(d, W_fc=W_fc, b_fc=b_fc, percentile=percentile)

    @classmethod
    def from_bank_dict(
        cls,
        bank: dict[str, Any],
        *,
        W_fc: np.ndarray,
        b_fc: np.ndarray,
        percentile: float = 5.0,
    ) -> "PrincipledOODScorer":
        """Construct a PrincipledOODScorer from an already-loaded bank dictionary."""
        missing = [key for key in REQUIRED_BANK_KEYS if key not in bank]
        if missing:
            raise KeyError(f"Bank dict is missing required keys: {missing}")

        schema_raw = bank.get("schema_version", DEFAULT_SCHEMA_VERSION)
        schema_version = str(schema_raw.item() if hasattr(schema_raw, "item") else schema_raw)

        meta_raw = bank.get("metadata_json")
        metadata: dict[str, Any] = {}
        if meta_raw is not None:
            meta_str = str(meta_raw.item() if hasattr(meta_raw, "item") else meta_raw)
            try:
                metadata = json.loads(meta_str)
            except json.JSONDecodeError:
                metadata = {"raw": meta_str}

        tau_95 = float(bank["tau_95"]) if "tau_95" in bank else None
        tau_val_p05 = float(bank["tau_val_p05"]) if "tau_val_p05" in bank else None
        return cls(
            U_tr=bank["U_tr"],
            U_bg=bank["U_bg"],
            mu_boar=bank["mu_boar"],
            mu_bg=bank["mu_bg"],
            prec_boar=bank["prec_boar"],
            prec_bg=bank["prec_bg"],
            db_mu=float(bank["db_mu"]),
            db_std=float(bank["db_std"]),
            kb_mu=float(bank["kb_mu"]),
            kb_std=float(bank["kb_std"]),
            rm_mu=float(bank["rm_mu"]),
            rm_std=float(bank["rm_std"]),
            kg_mu=float(bank["kg_mu"]),
            kg_std=float(bank["kg_std"]),
            sem_mu=float(bank["sem_mu"]),
            sem_std=float(bank["sem_std"]),
            ref_open_sorted=bank["ref_open_sorted"],
            ref_fg_sorted=bank["ref_fg_sorted"],
            ref_sem_sorted=bank["ref_sem_sorted"],
            ref_open_scale=float(bank["ref_open_scale"]),
            ref_fg_scale=float(bank["ref_fg_scale"]),
            ref_sem_scale=float(bank["ref_sem_scale"]),
            swine_class_ids=bank["swine_class_ids"],
            k=int(bank["k"]),
            semantic_temperature=float(bank["semantic_temperature"]),
            W_fc=W_fc,
            b_fc=b_fc,
            s_va=bank["s_va"],
            tau_95=tau_95,
            tau_val_p05=tau_val_p05,
            percentile=percentile,
            schema_version=schema_version,
            metadata=metadata,
        )

    def _validate_input(self, raw_vec: np.ndarray) -> tuple[np.ndarray, bool]:
        arr = np.asarray(raw_vec, dtype=np.float32)
        if arr.ndim == 1:
            is_single = True
            R = arr[np.newaxis, :]
        elif arr.ndim == 2:
            is_single = False
            R = arr
        else:
            raise ValueError(f"raw_vec must be 1-D or 2-D, got ndim={arr.ndim}")
        if R.shape[1] != self.feature_dim:
            raise ValueError(f"Expected feature dim {self.feature_dim}, got {R.shape[1]}")
        return R, is_single

    def score_components(self, raw_vec: np.ndarray) -> dict[str, np.ndarray]:
        """Compute all intermediate diagnostic quantities and final score for a 1-D or 2-D input."""
        R, _ = self._validate_input(raw_vec)
        n = R.shape[0]
        if n == 0:
            empty = np.empty((0,), dtype=np.float64)
            return {
                "d_boar": empty,
                "neg_db": empty,
                "d_bg": empty,
                "rm": empty,
                "kb": empty,
                "knn_bg": empty,
                "kg": empty,
                "sem": empty,
                "g_open": empty,
                "g_fg": empty,
                "g_sem": empty,
                "p_open": empty,
                "p_fg": empty,
                "p_sem": empty,
                "score": empty,
            }

        U = np.ascontiguousarray(l2_normalize(R), dtype=np.float32)

        # Raw geometric signals (float32 BLAS matmuls, float64 reductions)
        d_boar = mahalanobis_distance(U, self.mu_boar, self.prec_boar)
        neg_db = -d_boar
        d_bg = mahalanobis_distance(U, self.mu_bg, self.prec_bg)
        rm = d_bg - d_boar

        kb = mean_top_k(U @ self._U_tr_T, self.k)
        knn_bg = mean_top_k(U @ self._U_bg_T, self.k)
        kg = kb - knn_bg

        # Universal semantic swine log-odds over ALL 1,000 ImageNet classes
        logits = (R @ self._W_fc_T).astype(np.float64) + self.b_fc
        temp = self.semantic_temperature
        lse_swine = logsumexp(logits[:, self.swine_class_ids] / temp, axis=1)
        lse_other = logsumexp(logits[:, self.other_class_ids] / temp, axis=1)
        sem = temp * (lse_swine - lse_other)

        # Three standardized hypothesis statistics (train-only stats)
        g_open = 0.5 * ((neg_db - self.db_mu) / self.db_std + (kb - self.kb_mu) / self.kb_std)
        g_fg = 0.5 * ((rm - self.rm_mu) / self.rm_std + (kg - self.kg_mu) / self.kg_std)
        g_sem = (sem - self.sem_mu) / self.sem_std

        # Bounded conformal lower-tail ECDF p-values in (0, 1]
        p_open = ecdf_lower_tail(g_open, self.ref_open_sorted, self.ref_open_scale)
        p_fg = ecdf_lower_tail(g_fg, self.ref_fg_sorted, self.ref_fg_scale)
        p_sem = ecdf_lower_tail(g_sem, self.ref_sem_sorted, self.ref_sem_scale)

        # Berger (1982) 3-hypothesis Intersection-Union Test: non-compensatory min p-value
        score = np.clip(np.minimum.reduce([p_open, p_fg, p_sem]), 0.0, 1.0)

        return {
            "d_boar": d_boar,
            "neg_db": neg_db,
            "d_bg": d_bg,
            "rm": rm,
            "kb": kb,
            "knn_bg": knn_bg,
            "kg": kg,
            "sem": sem,
            "g_open": g_open,
            "g_fg": g_fg,
            "g_sem": g_sem,
            "p_open": p_open,
            "p_fg": p_fg,
            "p_sem": p_sem,
            "score": score,
        }

    def score(self, raw_vec: np.ndarray) -> float | np.ndarray:
        """Score raw 2048-D ResNet-50 features.

        Returns a Python float for 1-D input `(2048,)`, or a 1-D float32 ndarray
        for 2-D input `(N, 2048)` (including empty `(0, 2048)`).
        """
        R, is_single = self._validate_input(raw_vec)
        if R.shape[0] == 0:
            return np.empty((0,), dtype=np.float32)
        comps = self.score_components(R)
        scores = comps["score"].astype(np.float32)
        if is_single:
            return float(scores[0])
        return scores
