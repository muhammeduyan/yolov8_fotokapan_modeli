"""
Pure-NumPy ViM (Virtual-logit Matching — Wang et al., CVPR 2022) OOD scorers for Model A.

Supports four zero-leakage, zero-hardcoded-species, zero-magic-weight modes using
`Model_A/model/vim_bank.npz` (and `clean_bank.npz` for `iut_vim`):

1. `vim` (Boar-Targeted ViM — primary standalone ViM):
   - Residual: `X = R - origin`; `r = ||X - (X @ P.T) @ P||_2`
   - Logits: `l = R @ W_fc.T + b_fc`; virtual OOD logit: `v0 = alpha * r`
   - `logit_vim = T * (lse(l_swine / T) - lse(concat(l_other, v0) / T))`
   - `score = sigmoid(logit_vim / T)` in `(0, 1)`

2. `vim_react` (Boar-Targeted ViM + ReAct — Sun et al., NeurIPS 2021):
   - Clips raw features first: `R_c = np.minimum(R, react_clip_c)`
   - Applies exact Boar-Targeted ViM on `R_c` using `(P_react, alpha_react)`.

3. `vim_vanilla` (Standard ImageNet-1000 Wang et al. ViM ablation):
   - `score = T * lse(l_all / T) - alpha * r` (unbounded energy minus virtual logit).

4. `iut_vim` (Hybrid 3-Hypothesis Conformal IUT replacing `p_sem` with `p_vim`):
   - Reuses `p_open` and `p_fg` from `clean_bank.npz` (`PrincipledOODScorer`).
   - Computes `p_vim = ecdf_lower_tail((logit_vim - vim_mu) / vim_std, ref_vim_sorted, ref_vim_scale)`.
   - `score = min(p_open, p_fg, p_vim)` in `[0, 1]`, with exact Bonferroni FWER threshold `alpha / 3`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    from src.ood_scoring import (
        NUM_HYPOTHESES,
        PrincipledOODScorer,
        bonferroni_threshold,
        ecdf_lower_tail,
        logsumexp,
    )
except ImportError:
    from ood_scoring import (
        NUM_HYPOTHESES,
        PrincipledOODScorer,
        bonferroni_threshold,
        ecdf_lower_tail,
        logsumexp,
    )

VALID_VIM_VARIANTS = ("vim", "vim_react", "vim_vanilla")
DEFAULT_VIM_SCHEMA = "vim_bank_v1"

REQUIRED_VIM_BASE_KEYS = (
    "origin",
    "P",
    "alpha",
    "swine_class_ids",
    "temperature",
    "tau_95",
    "s_va",
)
REQUIRED_VIM_REACT_KEYS = (
    "react_clip_c",
    "P_react",
    "alpha_react",
    "tau_95_react",
    "s_va_react",
)
REQUIRED_VIM_VANILLA_KEYS = (
    "tau_95_vanilla",
    "s_va_vanilla",
)
REQUIRED_IUT_VIM_KEYS = (
    "vim_mu",
    "vim_std",
    "ref_vim_sorted",
    "ref_vim_scale",
    "s_va_iut_vim",
)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable elementwise sigmoid in float64."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    pos = arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-np.clip(arr[pos], -700.0, 700.0)))
    exp_x = np.exp(np.clip(arr[~pos], -700.0, 700.0))
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def vim_residual(R: np.ndarray, origin: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Compute orthogonal residual norm ||(R - origin) - ((R - origin) @ P.T) @ P||_2 in float64."""
    X = np.asarray(R, dtype=np.float64) - np.asarray(origin, dtype=np.float64).reshape(1, -1)
    P64 = np.asarray(P, dtype=np.float64)
    proj = (X @ P64.T) @ P64
    return np.linalg.norm(X - proj, axis=1)


def _parse_metadata(bank: dict[str, Any]) -> dict[str, Any]:
    meta_raw = bank.get("metadata_json")
    if meta_raw is None:
        return {}
    meta_str = str(meta_raw.item() if hasattr(meta_raw, "item") else meta_raw)
    try:
        return json.loads(meta_str)
    except json.JSONDecodeError:
        return {"raw": meta_str}


class BoarViMScorer:
    """Pure-NumPy standalone ViM scorer supporting `vim`, `vim_react`, and `vim_vanilla`."""

    def __init__(
        self,
        *,
        origin: np.ndarray,
        P: np.ndarray,
        alpha: float,
        swine_class_ids: np.ndarray,
        temperature: float,
        W_fc: np.ndarray,
        b_fc: np.ndarray,
        s_va: np.ndarray,
        variant: str = "vim",
        react_clip_c: float | None = None,
        tau_95: float | None = None,
        percentile: float = 5.0,
        schema_version: str = DEFAULT_VIM_SCHEMA,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if variant not in VALID_VIM_VARIANTS:
            raise ValueError(f"Unsupported ViM variant '{variant}', expected one of {VALID_VIM_VARIANTS}")
        if not (0.0 <= percentile <= 100.0):
            raise ValueError(f"percentile must be within [0, 100], got {percentile}")

        self.variant = variant
        self.origin = np.asarray(origin, dtype=np.float64).reshape(-1)
        self.P = np.asarray(P, dtype=np.float64)
        self.W_fc = np.asarray(W_fc, dtype=np.float64)
        self.b_fc = np.asarray(b_fc, dtype=np.float64).reshape(-1)
        self.s_va = np.asarray(s_va, dtype=np.float64).reshape(-1)

        self.feature_dim = int(self.origin.shape[0])
        if self.P.ndim != 2 or self.P.shape[1] != self.feature_dim:
            raise ValueError(f"P must have shape (D, {self.feature_dim}), got {self.P.shape}")
        if self.P.shape[0] == 0:
            raise ValueError("Principal subspace P cannot have 0 rows.")
        if self.W_fc.ndim != 2 or self.W_fc.shape[1] != self.feature_dim:
            raise ValueError(f"W_fc must have shape (C, {self.feature_dim}), got {self.W_fc.shape}")
        if self.b_fc.shape[0] != self.W_fc.shape[0]:
            raise ValueError("b_fc length must match W_fc row count.")
        if self.s_va.size == 0:
            raise ValueError("Validation score distribution s_va cannot be empty.")

        self.subspace_dim = int(self.P.shape[0])
        self.alpha = float(alpha)
        if not math.isfinite(self.alpha) or self.alpha < 0.0:
            raise ValueError(f"alpha must be finite and non-negative, got {self.alpha}")

        self.temperature = float(temperature)
        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(f"temperature must be finite and strictly positive, got {self.temperature}")

        if self.variant == "vim_react":
            if react_clip_c is None or not math.isfinite(float(react_clip_c)):
                raise ValueError("react_clip_c must be provided and finite for vim_react.")
            self.react_clip_c: float | None = float(react_clip_c)
        else:
            self.react_clip_c = None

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
            raise ValueError("At least one non-target class is required for Boar-Targeted ViM.")

        self.percentile = float(percentile)
        self.tau_95 = float(tau_95) if tau_95 is not None else float(np.percentile(self.s_va, 5.0))
        if math.isclose(self.percentile, 5.0) and tau_95 is not None:
            self.auto_threshold = self.tau_95
        else:
            self.auto_threshold = float(np.percentile(self.s_va, self.percentile))

        self.schema_version = str(schema_version)
        self.metadata = metadata or {}

        # Precompute contiguous transposed views
        self._P_T = np.ascontiguousarray(self.P.T, dtype=np.float64)
        self._W_fc_T = np.ascontiguousarray(self.W_fc.T, dtype=np.float64)

    @classmethod
    def from_npz(
        cls,
        bank_path: str | Path,
        *,
        W_fc: np.ndarray,
        b_fc: np.ndarray,
        variant: str = "vim",
        percentile: float = 5.0,
    ) -> "BoarViMScorer":
        """Load a BoarViMScorer from `vim_bank.npz`."""
        path = Path(bank_path)
        if not path.exists():
            raise FileNotFoundError(f"ViM reference bank not found: {path}")
        with np.load(str(path), allow_pickle=True) as data:
            bank = {k: data[k] for k in data.files}
        return cls.from_bank_dict(bank, W_fc=W_fc, b_fc=b_fc, variant=variant, percentile=percentile)

    @classmethod
    def from_bank_dict(
        cls,
        bank: dict[str, Any],
        *,
        W_fc: np.ndarray,
        b_fc: np.ndarray,
        variant: str = "vim",
        percentile: float = 5.0,
    ) -> "BoarViMScorer":
        if variant not in VALID_VIM_VARIANTS:
            raise ValueError(f"Unsupported ViM variant '{variant}', expected one of {VALID_VIM_VARIANTS}")

        missing = [k for k in REQUIRED_VIM_BASE_KEYS if k not in bank]
        if variant == "vim_react":
            missing.extend(k for k in REQUIRED_VIM_REACT_KEYS if k not in bank)
        elif variant == "vim_vanilla":
            missing.extend(k for k in REQUIRED_VIM_VANILLA_KEYS if k not in bank)
        if missing:
            raise KeyError(f"ViM bank is missing required keys for variant '{variant}': {missing}")

        schema_raw = bank.get("schema_version", DEFAULT_VIM_SCHEMA)
        schema_version = str(schema_raw.item() if hasattr(schema_raw, "item") else schema_raw)
        metadata = _parse_metadata(bank)

        if variant == "vim_react":
            P = bank["P_react"]
            alpha = float(bank["alpha_react"])
            tau_95 = float(bank["tau_95_react"])
            s_va = bank["s_va_react"]
            react_clip_c = float(bank["react_clip_c"])
        elif variant == "vim_vanilla":
            P = bank["P"]
            alpha = float(bank["alpha"])
            tau_95 = float(bank["tau_95_vanilla"])
            s_va = bank["s_va_vanilla"]
            react_clip_c = None
        else:
            P = bank["P"]
            alpha = float(bank["alpha"])
            tau_95 = float(bank["tau_95"])
            s_va = bank["s_va"]
            react_clip_c = None

        return cls(
            origin=bank["origin"],
            P=P,
            alpha=alpha,
            swine_class_ids=bank["swine_class_ids"],
            temperature=float(bank["temperature"]),
            W_fc=W_fc,
            b_fc=b_fc,
            s_va=s_va,
            variant=variant,
            react_clip_c=react_clip_c,
            tau_95=tau_95,
            percentile=percentile,
            schema_version=schema_version,
            metadata=metadata,
        )

    def _validate_input(self, raw_vec: np.ndarray) -> tuple[np.ndarray, bool]:
        arr = np.asarray(raw_vec, dtype=np.float64)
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
        """Compute ViM intermediate quantities and final score for a 1-D or 2-D input."""
        R, _ = self._validate_input(raw_vec)
        if R.shape[0] == 0:
            empty = np.empty((0,), dtype=np.float64)
            return {
                "residual": empty,
                "virtual_logit": empty,
                "logit_vim": empty,
                "energy": empty,
                "score": empty,
            }

        R_eff = np.minimum(R, self.react_clip_c) if self.react_clip_c is not None else R

        X = R_eff - self.origin[np.newaxis, :]
        residual = np.linalg.norm(X - (X @ self._P_T) @ self.P, axis=1)
        virtual_logit = self.alpha * residual

        logits = R_eff @ self._W_fc_T + self.b_fc
        temp = self.temperature

        energy = temp * logsumexp(logits / temp, axis=1)
        lse_swine = logsumexp(logits[:, self.swine_class_ids] / temp, axis=1)
        other_and_v0 = np.concatenate(
            [logits[:, self.other_class_ids], virtual_logit[:, np.newaxis]],
            axis=1,
        )
        lse_other_v0 = logsumexp(other_and_v0 / temp, axis=1)
        logit_vim = temp * (lse_swine - lse_other_v0)

        if self.variant == "vim_vanilla":
            score = energy - virtual_logit
        else:
            score = np.clip(sigmoid(logit_vim / temp), 0.0, 1.0)

        return {
            "residual": residual,
            "virtual_logit": virtual_logit,
            "logit_vim": logit_vim,
            "energy": energy,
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
        scores = self.score_components(R)["score"].astype(np.float32)
        if is_single:
            return float(scores[0])
        return scores


class IUTViMScorer:
    """Hybrid 3-Hypothesis Conformal IUT replacing `p_sem` with Boar-Targeted ViM (`p_vim`)."""

    def __init__(
        self,
        *,
        clean_scorer: PrincipledOODScorer,
        vim_scorer: BoarViMScorer,
        vim_mu: float,
        vim_std: float,
        ref_vim_sorted: np.ndarray,
        ref_vim_scale: float,
        s_va_iut_vim: np.ndarray,
        percentile: float = 5.0,
        tau_bonf_iut_vim: float | None = None,
    ) -> None:
        if not (0.0 <= percentile <= 100.0):
            raise ValueError(f"percentile must be within [0, 100], got {percentile}")
        if vim_scorer.variant != "vim":
            raise ValueError("IUTViMScorer requires a standalone 'vim' BoarViMScorer.")

        self.clean_scorer = clean_scorer
        self.vim_scorer = vim_scorer
        self.feature_dim = clean_scorer.feature_dim
        if vim_scorer.feature_dim != self.feature_dim:
            raise ValueError("Feature dimension mismatch between clean_scorer and vim_scorer.")

        self.vim_mu = float(vim_mu)
        self.vim_std = float(vim_std)
        if not math.isfinite(self.vim_std) or self.vim_std <= 0.0:
            raise ValueError(f"vim_std must be finite and strictly positive, got {self.vim_std}")

        self.ref_vim_sorted = np.asarray(ref_vim_sorted, dtype=np.float64).reshape(-1)
        if self.ref_vim_sorted.size == 0:
            raise ValueError("ref_vim_sorted cannot be empty.")
        if not np.all(np.diff(self.ref_vim_sorted) >= -1e-12):
            raise ValueError("ref_vim_sorted must be sorted in ascending order.")

        self.ref_vim_scale = float(ref_vim_scale)
        if not math.isfinite(self.ref_vim_scale) or self.ref_vim_scale <= 0.0:
            raise ValueError(
                f"ref_vim_scale must be finite and strictly positive, got {self.ref_vim_scale}"
            )

        self.s_va = np.asarray(s_va_iut_vim, dtype=np.float64).reshape(-1)
        if self.s_va.size == 0:
            raise ValueError("s_va_iut_vim cannot be empty.")

        self.percentile = float(percentile)
        self.auto_threshold = bonferroni_threshold(self.percentile, NUM_HYPOTHESES)
        self.tau_95 = (
            float(tau_bonf_iut_vim)
            if tau_bonf_iut_vim is not None
            else bonferroni_threshold(5.0, NUM_HYPOTHESES)
        )
        self.tau_val_p05 = float(np.percentile(self.s_va, 5.0))
        self.schema_version = f"{clean_scorer.schema_version}+{vim_scorer.schema_version}"
        self.subspace_dim = vim_scorer.subspace_dim
        self.alpha = vim_scorer.alpha

    @classmethod
    def from_npz(
        cls,
        *,
        clean_bank_path: str | Path,
        vim_bank_path: str | Path,
        W_fc: np.ndarray,
        b_fc: np.ndarray,
        percentile: float = 5.0,
    ) -> "IUTViMScorer":
        clean_scorer = PrincipledOODScorer.from_npz(
            clean_bank_path, W_fc=W_fc, b_fc=b_fc, percentile=percentile
        )
        with np.load(str(vim_bank_path), allow_pickle=True) as data:
            vbank = {k: data[k] for k in data.files}
        missing = [k for k in REQUIRED_IUT_VIM_KEYS if k not in vbank]
        if missing:
            raise KeyError(f"ViM bank {vim_bank_path} is missing required iut_vim keys: {missing}")
        vim_scorer = BoarViMScorer.from_bank_dict(
            vbank, W_fc=W_fc, b_fc=b_fc, variant="vim", percentile=percentile
        )
        return cls(
            clean_scorer=clean_scorer,
            vim_scorer=vim_scorer,
            vim_mu=float(vbank["vim_mu"]),
            vim_std=float(vbank["vim_std"]),
            ref_vim_sorted=vbank["ref_vim_sorted"],
            ref_vim_scale=float(vbank["ref_vim_scale"]),
            s_va_iut_vim=vbank["s_va_iut_vim"],
            percentile=percentile,
            tau_bonf_iut_vim=float(vbank["tau_bonf_iut_vim"]) if "tau_bonf_iut_vim" in vbank else None,
        )

    @classmethod
    def from_bank_dicts(
        cls,
        *,
        clean_bank: dict[str, Any],
        vim_bank: dict[str, Any],
        W_fc: np.ndarray,
        b_fc: np.ndarray,
        percentile: float = 5.0,
    ) -> "IUTViMScorer":
        missing = [k for k in REQUIRED_IUT_VIM_KEYS if k not in vim_bank]
        if missing:
            raise KeyError(f"ViM bank dict is missing required iut_vim keys: {missing}")
        clean_scorer = PrincipledOODScorer.from_bank_dict(
            clean_bank, W_fc=W_fc, b_fc=b_fc, percentile=percentile
        )
        vim_scorer = BoarViMScorer.from_bank_dict(
            vim_bank, W_fc=W_fc, b_fc=b_fc, variant="vim", percentile=percentile
        )
        return cls(
            clean_scorer=clean_scorer,
            vim_scorer=vim_scorer,
            vim_mu=float(vim_bank["vim_mu"]),
            vim_std=float(vim_bank["vim_std"]),
            ref_vim_sorted=vim_bank["ref_vim_sorted"],
            ref_vim_scale=float(vim_bank["ref_vim_scale"]),
            s_va_iut_vim=vim_bank["s_va_iut_vim"],
            percentile=percentile,
            tau_bonf_iut_vim=float(vim_bank["tau_bonf_iut_vim"]) if "tau_bonf_iut_vim" in vim_bank else None,
        )

    def score_components(self, raw_vec: np.ndarray) -> dict[str, np.ndarray]:
        clean_comps = self.clean_scorer.score_components(raw_vec)
        vim_comps = self.vim_scorer.score_components(raw_vec)
        if clean_comps["score"].size == 0:
            empty = np.empty((0,), dtype=np.float64)
            return {
                "p_open": empty,
                "p_fg": empty,
                "p_vim": empty,
                "g_vim": empty,
                "logit_vim": empty,
                "residual": empty,
                "score": empty,
            }
        g_vim = (vim_comps["logit_vim"] - self.vim_mu) / self.vim_std
        p_vim = ecdf_lower_tail(g_vim, self.ref_vim_sorted, self.ref_vim_scale)
        p_open = clean_comps["p_open"]
        p_fg = clean_comps["p_fg"]
        score = np.clip(np.minimum.reduce([p_open, p_fg, p_vim]), 0.0, 1.0)
        return {
            "p_open": p_open,
            "p_fg": p_fg,
            "p_vim": p_vim,
            "g_vim": g_vim,
            "logit_vim": vim_comps["logit_vim"],
            "residual": vim_comps["residual"],
            "score": score,
        }

    def score(self, raw_vec: np.ndarray) -> float | np.ndarray:
        arr = np.asarray(raw_vec, dtype=np.float64)
        if arr.ndim == 1:
            is_single = True
        elif arr.ndim == 2:
            is_single = False
            if arr.shape[0] == 0:
                return np.empty((0,), dtype=np.float32)
        else:
            raise ValueError(f"raw_vec must be 1-D or 2-D, got ndim={arr.ndim}")
        scores = self.score_components(arr)["score"].astype(np.float32)
        if is_single:
            return float(scores[0])
        return scores
