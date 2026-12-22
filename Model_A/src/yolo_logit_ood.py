"""
Pure-NumPy 100% YOLO-internal OOD scorers for Model A (`yolo_logit_ood_bank_v1`).

All three scorers operate directly on YOLOv8n's fused 80-D `Detect.cv3[s][-1]`
penultimate features and logits (`s in {0, 1, 2}`, strides `[8, 16, 32]`) with
ZERO ResNet-50 inference, ZERO KNN album, ZERO hardcoded species lists, and
ZERO arbitrary magic weights:

1. `YoloEnergyScorer` (`ood_mode="energy_yolo"`):
   - Binary free energy (Liu et al., NeurIPS 2020) for single-class sigmoid logit `z`:
     `score = T * logaddexp(0.0, z / T)` (`T = 1.0`, higher = more ID).

2. `YoloViMScorer` (`ood_mode="vim_yolo"`):
   - Per-scale ViM (Wang et al., CVPR 2022) on 80-D `cv3[s][-1]` features:
     `x = h - origin_s`; `r = ||x - (x @ P_s.T) @ P_s||_2`
     `v_raw = z - alpha_s * r`
     `score = ecdf_lower_tail(v_raw, ref_s, scale_s)` in `(0, 1]`.

3. `YoloReactDiceScorer` (`ood_mode="react_dice_yolo"`):
   - Per-scale ReAct (Sun et al., NeurIPS 2021) + DICE (Sun & Li, ECCV 2022):
     `z_rd = np.minimum(h, rd_clip_s) @ (W_s[0] * rd_mask_s) + b_s[0]`
     `score = T * logaddexp(0.0, z_rd / T)`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    from src.ood_scoring import ecdf_lower_tail
except ImportError:
    from ood_scoring import ecdf_lower_tail

DEFAULT_YOLO_LOGIT_SCHEMA = "yolo_logit_ood_bank_v1"
YOLO_INTERNAL_MODES = ("mahalanobis_yolo", "energy_yolo", "vim_yolo", "react_dice_yolo")


def _parse_metadata(bank: dict[str, Any]) -> dict[str, Any]:
    meta_raw = bank.get("metadata_json")
    if meta_raw is None:
        return {}
    meta_str = str(meta_raw.item() if hasattr(meta_raw, "item") else meta_raw)
    try:
        return json.loads(meta_str)
    except json.JSONDecodeError:
        return {"raw": meta_str}


def _load_shared_head(bank: dict[str, Any]) -> tuple[int, np.ndarray, float, list[np.ndarray], list[float], str]:
    for key in ("nl", "strides", "energy_temperature"):
        if key not in bank:
            raise KeyError(f"YOLO logit OOD bank is missing required key: {key}")
    nl = int(bank["nl"])
    strides = np.asarray(bank["strides"], dtype=np.float32).reshape(-1)
    temp = float(bank["energy_temperature"])
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"energy_temperature must be finite and positive, got {temp}")
    W_list, b_list = [], []
    for s in range(nl):
        for key in (f"W_s{s}", f"b_s{s}"):
            if key not in bank:
                raise KeyError(f"YOLO logit OOD bank is missing required key: {key}")
        W_list.append(np.asarray(bank[f"W_s{s}"], dtype=np.float64).reshape(-1))
        b_list.append(float(np.asarray(bank[f"b_s{s}"]).reshape(-1)[0]))
    schema_raw = bank.get("schema_version", DEFAULT_YOLO_LOGIT_SCHEMA)
    schema_version = str(schema_raw.item() if hasattr(schema_raw, "item") else schema_raw)
    return nl, strides, temp, W_list, b_list, schema_version


def _validate_batch_inputs(feats: np.ndarray, scale_indices: np.ndarray, feature_dim: int, nl: int) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(feats, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    elif arr.ndim != 2:
        raise ValueError(f"feats must be 1-D or 2-D, got ndim={arr.ndim}")
    if arr.shape[0] == 0:
        return np.empty((0, feature_dim), dtype=np.float64), np.empty((0,), dtype=np.int32)
    if arr.shape[1] != feature_dim:
        raise ValueError(f"Expected feature dim {feature_dim}, got {arr.shape[1]}")
    s_idx = np.asarray(scale_indices, dtype=np.int32).reshape(-1)
    if s_idx.shape[0] != arr.shape[0]:
        raise ValueError("scale_indices length must match number of features.")
    if np.any((s_idx < 0) | (s_idx >= nl)):
        raise ValueError(f"Invalid scale index outside [0, {nl}).")
    return arr, s_idx


class YoloEnergyScorer:
    """Binary free-energy scorer directly on YOLOv8n's fused Detect.cv3[s][-1] logit."""

    def __init__(
        self,
        *,
        W_list: list[np.ndarray],
        b_list: list[float],
        strides: np.ndarray,
        temperature: float,
        s_va: np.ndarray,
        tau_95: float | None = None,
        percentile: float = 5.0,
        schema_version: str = DEFAULT_YOLO_LOGIT_SCHEMA,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not (0.0 <= percentile <= 100.0):
            raise ValueError(f"percentile must be within [0, 100], got {percentile}")
        self.nl = len(W_list)
        if self.nl == 0 or len(b_list) != self.nl:
            raise ValueError("W_list and b_list must be non-empty and equal length.")
        self.W_list = [np.asarray(w, dtype=np.float64).reshape(-1) for w in W_list]
        self.b_list = [float(b) for b in b_list]
        self.feature_dim = int(self.W_list[0].shape[0])
        self.strides = np.asarray(strides, dtype=np.float32).reshape(-1)
        self.temperature = float(temperature)
        self.s_va = np.asarray(s_va, dtype=np.float64).reshape(-1)
        self.percentile = float(percentile)
        self.tau_95 = float(tau_95) if tau_95 is not None else float(np.percentile(self.s_va, 5.0))
        self.auto_threshold = (
            self.tau_95 if (math.isclose(self.percentile, 5.0) and tau_95 is not None) else float(np.percentile(self.s_va, self.percentile))
        )
        self.schema_version = str(schema_version)
        self.metadata = metadata or {}

    @classmethod
    def from_npz(cls, bank_path: str | Path, *, percentile: float = 5.0) -> "YoloEnergyScorer":
        with np.load(str(bank_path), allow_pickle=True) as data:
            bank = {k: data[k] for k in data.files}
        return cls.from_bank_dict(bank, percentile=percentile)

    @classmethod
    def from_bank_dict(cls, bank: dict[str, Any], *, percentile: float = 5.0) -> "YoloEnergyScorer":
        _, strides, temp, W_list, b_list, schema = _load_shared_head(bank)
        for key in ("tau_95_energy", "s_va_energy"):
            if key not in bank:
                raise KeyError(f"YOLO logit OOD bank is missing required key: {key}")
        return cls(
            W_list=W_list,
            b_list=b_list,
            strides=strides,
            temperature=temp,
            s_va=bank["s_va_energy"],
            tau_95=float(bank["tau_95_energy"]),
            percentile=percentile,
            schema_version=schema,
            metadata=_parse_metadata(bank),
        )

    def score_batch(self, feats: np.ndarray, scale_indices: np.ndarray) -> np.ndarray:
        arr, s_idx = _validate_batch_inputs(feats, scale_indices, self.feature_dim, self.nl)
        if arr.shape[0] == 0:
            return np.empty((0,), dtype=np.float32)
        out = np.empty((arr.shape[0],), dtype=np.float64)
        temp = self.temperature
        for s in range(self.nl):
            mask = s_idx == s
            if not np.any(mask):
                continue
            z = arr[mask] @ self.W_list[s] + self.b_list[s]
            out[mask] = temp * np.logaddexp(0.0, z / temp)
        return out.astype(np.float32)

    def score(self, feat: np.ndarray, scale_index: int) -> float:
        return float(self.score_batch(feat, np.array([scale_index], dtype=np.int32))[0])


class YoloViMScorer:
    """Per-scale ViM (Wang et al., CVPR 2022) on YOLOv8n's 80-D Detect.cv3[s][-1] features."""

    def __init__(
        self,
        *,
        W_list: list[np.ndarray],
        b_list: list[float],
        origins: list[np.ndarray],
        subspaces: list[np.ndarray],
        alphas: list[float],
        refs_sorted: list[np.ndarray],
        scales: list[float],
        strides: np.ndarray,
        s_va: np.ndarray,
        use_ecdf: bool = True,
        tau_95: float | None = None,
        percentile: float = 5.0,
        schema_version: str = DEFAULT_YOLO_LOGIT_SCHEMA,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not (0.0 <= percentile <= 100.0):
            raise ValueError(f"percentile must be within [0, 100], got {percentile}")
        self.nl = len(W_list)
        if self.nl == 0 or not (
            len(b_list) == len(origins) == len(subspaces) == len(alphas) == len(refs_sorted) == len(scales) == self.nl
        ):
            raise ValueError("All per-scale ViM parameter lists must have equal non-zero length.")
        self.W_list = [np.asarray(w, dtype=np.float64).reshape(-1) for w in W_list]
        self.b_list = [float(b) for b in b_list]
        self.origins = [np.asarray(o, dtype=np.float64).reshape(-1) for o in origins]
        self.subspaces = [np.asarray(p, dtype=np.float64) for p in subspaces]
        self.alphas = [float(a) for a in alphas]
        self.refs_sorted = [np.asarray(r, dtype=np.float64).reshape(-1) for r in refs_sorted]
        self.scales = [float(sc) for sc in scales]
        self.feature_dim = int(self.W_list[0].shape[0])
        self.subspace_dim = int(self.subspaces[0].shape[0])
        self.strides = np.asarray(strides, dtype=np.float32).reshape(-1)
        self.use_ecdf = bool(use_ecdf)
        self.s_va = np.asarray(s_va, dtype=np.float64).reshape(-1)
        self.percentile = float(percentile)
        self.tau_95 = float(tau_95) if tau_95 is not None else float(np.percentile(self.s_va, 5.0))
        self.auto_threshold = (
            self.tau_95 if (math.isclose(self.percentile, 5.0) and tau_95 is not None) else float(np.percentile(self.s_va, self.percentile))
        )
        self.schema_version = str(schema_version)
        self.metadata = metadata or {}

    @classmethod
    def from_npz(cls, bank_path: str | Path, *, percentile: float = 5.0) -> "YoloViMScorer":
        with np.load(str(bank_path), allow_pickle=True) as data:
            bank = {k: data[k] for k in data.files}
        return cls.from_bank_dict(bank, percentile=percentile)

    @classmethod
    def from_bank_dict(cls, bank: dict[str, Any], *, percentile: float = 5.0) -> "YoloViMScorer":
        nl, strides, _, W_list, b_list, schema = _load_shared_head(bank)
        for key in ("tau_95_vim", "s_va_vim", "vim_use_ecdf"):
            if key not in bank:
                raise KeyError(f"YOLO logit OOD bank is missing required key: {key}")
        origins, subspaces, alphas, refs, scales = [], [], [], [], []
        for s in range(nl):
            for key in (f"vim_origin_s{s}", f"vim_P_s{s}", f"vim_alpha_s{s}", f"vim_ref_s{s}", f"vim_scale_s{s}"):
                if key not in bank:
                    raise KeyError(f"YOLO logit OOD bank is missing required key: {key}")
            origins.append(bank[f"vim_origin_s{s}"])
            subspaces.append(bank[f"vim_P_s{s}"])
            alphas.append(float(bank[f"vim_alpha_s{s}"]))
            refs.append(bank[f"vim_ref_s{s}"])
            scales.append(float(bank[f"vim_scale_s{s}"]))
        return cls(
            W_list=W_list,
            b_list=b_list,
            origins=origins,
            subspaces=subspaces,
            alphas=alphas,
            refs_sorted=refs,
            scales=scales,
            strides=strides,
            s_va=bank["s_va_vim"],
            use_ecdf=bool(bank["vim_use_ecdf"]),
            tau_95=float(bank["tau_95_vim"]),
            percentile=percentile,
            schema_version=schema,
            metadata=_parse_metadata(bank),
        )

    def score_batch(self, feats: np.ndarray, scale_indices: np.ndarray) -> np.ndarray:
        arr, s_idx = _validate_batch_inputs(feats, scale_indices, self.feature_dim, self.nl)
        if arr.shape[0] == 0:
            return np.empty((0,), dtype=np.float32)
        out = np.empty((arr.shape[0],), dtype=np.float64)
        for s in range(self.nl):
            mask = s_idx == s
            if not np.any(mask):
                continue
            h = arr[mask]
            z = h @ self.W_list[s] + self.b_list[s]
            x = h - self.origins[s][np.newaxis, :]
            P = self.subspaces[s]
            r = np.linalg.norm(x - (x @ P.T) @ P, axis=1)
            v_raw = z - self.alphas[s] * r
            if self.use_ecdf:
                out[mask] = ecdf_lower_tail(v_raw, self.refs_sorted[s], self.scales[s])
            else:
                out[mask] = v_raw
        return out.astype(np.float32)

    def score(self, feat: np.ndarray, scale_index: int) -> float:
        return float(self.score_batch(feat, np.array([scale_index], dtype=np.int32))[0])


class YoloReactDiceScorer:
    """Per-scale ReAct + DICE energy scorer on YOLOv8n's 80-D Detect.cv3[s][-1] head."""

    def __init__(
        self,
        *,
        W_list: list[np.ndarray],
        b_list: list[float],
        clips: list[np.ndarray],
        masks: list[np.ndarray],
        strides: np.ndarray,
        temperature: float,
        s_va: np.ndarray,
        tau_95: float | None = None,
        p_react: float = 95.0,
        p_dice: float = 0.8,
        percentile: float = 5.0,
        schema_version: str = DEFAULT_YOLO_LOGIT_SCHEMA,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not (0.0 <= percentile <= 100.0):
            raise ValueError(f"percentile must be within [0, 100], got {percentile}")
        self.nl = len(W_list)
        if self.nl == 0 or not (len(b_list) == len(clips) == len(masks) == self.nl):
            raise ValueError("All per-scale ReAct+DICE parameter lists must have equal non-zero length.")
        self.W_list = [np.asarray(w, dtype=np.float64).reshape(-1) for w in W_list]
        self.b_list = [float(b) for b in b_list]
        self.clips = [np.asarray(c, dtype=np.float64).reshape(-1) for c in clips]
        self.masks = [np.asarray(m, dtype=np.float64).reshape(-1) for m in masks]
        self.masked_W = [w * m for w, m in zip(self.W_list, self.masks)]
        self.feature_dim = int(self.W_list[0].shape[0])
        self.strides = np.asarray(strides, dtype=np.float32).reshape(-1)
        self.temperature = float(temperature)
        self.p_react = float(p_react)
        self.p_dice = float(p_dice)
        self.s_va = np.asarray(s_va, dtype=np.float64).reshape(-1)
        self.percentile = float(percentile)
        self.tau_95 = float(tau_95) if tau_95 is not None else float(np.percentile(self.s_va, 5.0))
        self.auto_threshold = (
            self.tau_95 if (math.isclose(self.percentile, 5.0) and tau_95 is not None) else float(np.percentile(self.s_va, self.percentile))
        )
        self.schema_version = str(schema_version)
        self.metadata = metadata or {}

    @classmethod
    def from_npz(cls, bank_path: str | Path, *, percentile: float = 5.0) -> "YoloReactDiceScorer":
        with np.load(str(bank_path), allow_pickle=True) as data:
            bank = {k: data[k] for k in data.files}
        return cls.from_bank_dict(bank, percentile=percentile)

    @classmethod
    def from_bank_dict(cls, bank: dict[str, Any], *, percentile: float = 5.0) -> "YoloReactDiceScorer":
        nl, strides, temp, W_list, b_list, schema = _load_shared_head(bank)
        for key in ("tau_95_rd", "s_va_rd"):
            if key not in bank:
                raise KeyError(f"YOLO logit OOD bank is missing required key: {key}")
        clips, masks = [], []
        for s in range(nl):
            for key in (f"rd_clip_s{s}", f"rd_mask_s{s}"):
                if key not in bank:
                    raise KeyError(f"YOLO logit OOD bank is missing required key: {key}")
            clips.append(bank[f"rd_clip_s{s}"])
            masks.append(bank[f"rd_mask_s{s}"])
        return cls(
            W_list=W_list,
            b_list=b_list,
            clips=clips,
            masks=masks,
            strides=strides,
            temperature=temp,
            s_va=bank["s_va_rd"],
            tau_95=float(bank["tau_95_rd"]),
            p_react=float(bank["rd_p_react"]) if "rd_p_react" in bank else 95.0,
            p_dice=float(bank["rd_p_dice"]) if "rd_p_dice" in bank else 0.8,
            percentile=percentile,
            schema_version=schema,
            metadata=_parse_metadata(bank),
        )

    def score_batch(self, feats: np.ndarray, scale_indices: np.ndarray) -> np.ndarray:
        arr, s_idx = _validate_batch_inputs(feats, scale_indices, self.feature_dim, self.nl)
        if arr.shape[0] == 0:
            return np.empty((0,), dtype=np.float32)
        out = np.empty((arr.shape[0],), dtype=np.float64)
        temp = self.temperature
        for s in range(self.nl):
            mask = s_idx == s
            if not np.any(mask):
                continue
            h_clipped = np.minimum(arr[mask], self.clips[s][np.newaxis, :])
            z_rd = h_clipped @ self.masked_W[s] + self.b_list[s]
            out[mask] = temp * np.logaddexp(0.0, z_rd / temp)
        return out.astype(np.float32)

    def score(self, feat: np.ndarray, scale_index: int) -> float:
        return float(self.score_batch(feat, np.array([scale_index], dtype=np.int32))[0])
