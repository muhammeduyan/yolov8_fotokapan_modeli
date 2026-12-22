"""
Pure-NumPy standalone Ledoit-Wolf Shrinkage Mahalanobis OOD scorers for Model A.

Two clean, single-concept, zero-KNN, zero-hardcoded-species, zero-magic-weight modes
loaded from `Model_A/model/mahalanobis_bank.npz` (`mahalanobis_bank_v1`):

1. `ResNetMahalanobisScorer` (`ood_mode="mahalanobis"`):
   - Single one-class Ledoit-Wolf Gaussian `(mu_boar, prec_boar)` over L2-normalized
     2048-D ResNet-50 features of clean wild-boar crops.
   - NO KNN album (`U_tr`), NO background bank (`U_bg`), NO logit bonuses.
   - `d = sqrt(max(0, (u - mu_boar)^T prec_boar (u - mu_boar)))`
   - `score = ecdf_lower_tail(-d, ref_maha_sorted, ref_maha_scale)` in `(0, 1]`.

2. `YoloMahalanobisScorer` (`ood_mode="mahalanobis_yolo"`):
   - 100% YOLO-internal per-scale 80-D Ledoit-Wolf Mahalanobis on `Detect.cv3[s][-1]`
     penultimate classification features (`s in {0, 1, 2}`, strides `[8, 16, 32]`).
   - ZERO ResNet-50 inference, ZERO KNN album, ~78 KB of actual Gaussian parameters.
   - Exact full-box-window anchor matching (`YoloDetectFeatureHook`) aligns every
     post-NMS detection back to its originating `(scale, y, x)` grid cell.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from src.ood_scoring import ecdf_lower_tail, l2_normalize, mahalanobis_distance
except ImportError:
    from ood_scoring import ecdf_lower_tail, l2_normalize, mahalanobis_distance

DEFAULT_MAHA_SCHEMA = "mahalanobis_bank_v1"

REQUIRED_RESNET_MAHA_KEYS = (
    "mu_boar",
    "prec_boar",
    "ref_maha_sorted",
    "ref_maha_scale",
    "tau_95",
    "s_va",
)

REQUIRED_YOLO_MAHA_BASE_KEYS = (
    "yolo_use_l2",
    "yolo_nl",
    "yolo_strides",
    "tau_95_yolo",
    "s_va_yolo",
)


def _parse_metadata(bank: dict[str, Any]) -> dict[str, Any]:
    meta_raw = bank.get("metadata_json")
    if meta_raw is None:
        return {}
    meta_str = str(meta_raw.item() if hasattr(meta_raw, "item") else meta_raw)
    try:
        return json.loads(meta_str)
    except json.JSONDecodeError:
        return {"raw": meta_str}


class ResNetMahalanobisScorer:
    """Standalone one-class Ledoit-Wolf Mahalanobis scorer on L2-normalized ResNet-50 features."""

    def __init__(
        self,
        *,
        mu_boar: np.ndarray,
        prec_boar: np.ndarray,
        ref_maha_sorted: np.ndarray,
        ref_maha_scale: float,
        s_va: np.ndarray,
        tau_95: float | None = None,
        percentile: float = 5.0,
        schema_version: str = DEFAULT_MAHA_SCHEMA,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not (0.0 <= percentile <= 100.0):
            raise ValueError(f"percentile must be within [0, 100], got {percentile}")

        self.mu_boar = np.ascontiguousarray(mu_boar, dtype=np.float32).reshape(1, -1)
        self.prec_boar = np.ascontiguousarray(prec_boar, dtype=np.float32)
        self.ref_maha_sorted = np.asarray(ref_maha_sorted, dtype=np.float64).reshape(-1)
        self.ref_maha_scale = float(ref_maha_scale)
        self.s_va = np.asarray(s_va, dtype=np.float64).reshape(-1)

        self.feature_dim = int(self.mu_boar.shape[1])
        if self.prec_boar.shape != (self.feature_dim, self.feature_dim):
            raise ValueError(f"prec_boar must have shape ({self.feature_dim}, {self.feature_dim}).")
        if self.ref_maha_sorted.size == 0:
            raise ValueError("ref_maha_sorted cannot be empty.")
        if not np.all(np.diff(self.ref_maha_sorted) >= -1e-12):
            raise ValueError("ref_maha_sorted must be sorted in ascending order.")
        if not math.isfinite(self.ref_maha_scale) or self.ref_maha_scale <= 0.0:
            raise ValueError(f"ref_maha_scale must be finite and positive, got {self.ref_maha_scale}")
        if self.s_va.size == 0:
            raise ValueError("s_va cannot be empty.")

        self.percentile = float(percentile)
        self.tau_95 = float(tau_95) if tau_95 is not None else float(np.percentile(self.s_va, 5.0))
        if math.isclose(self.percentile, 5.0) and tau_95 is not None:
            self.auto_threshold = self.tau_95
        else:
            self.auto_threshold = float(np.percentile(self.s_va, self.percentile))

        self.schema_version = str(schema_version)
        self.metadata = metadata or {}

    @classmethod
    def from_npz(cls, bank_path: str | Path, *, percentile: float = 5.0) -> "ResNetMahalanobisScorer":
        path = Path(bank_path)
        if not path.exists():
            raise FileNotFoundError(f"Mahalanobis bank not found: {path}")
        with np.load(str(path), allow_pickle=True) as data:
            bank = {k: data[k] for k in data.files}
        return cls.from_bank_dict(bank, percentile=percentile)

    @classmethod
    def from_bank_dict(cls, bank: dict[str, Any], *, percentile: float = 5.0) -> "ResNetMahalanobisScorer":
        missing = [k for k in REQUIRED_RESNET_MAHA_KEYS if k not in bank]
        if missing:
            raise KeyError(f"Mahalanobis bank is missing required ResNet keys: {missing}")
        schema_raw = bank.get("schema_version", DEFAULT_MAHA_SCHEMA)
        schema_version = str(schema_raw.item() if hasattr(schema_raw, "item") else schema_raw)
        return cls(
            mu_boar=bank["mu_boar"],
            prec_boar=bank["prec_boar"],
            ref_maha_sorted=bank["ref_maha_sorted"],
            ref_maha_scale=float(bank["ref_maha_scale"]),
            s_va=bank["s_va"],
            tau_95=float(bank["tau_95"]),
            percentile=percentile,
            schema_version=schema_version,
            metadata=_parse_metadata(bank),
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
        R, _ = self._validate_input(raw_vec)
        if R.shape[0] == 0:
            empty = np.empty((0,), dtype=np.float64)
            return {"distance": empty, "neg_distance": empty, "score": empty}
        U = np.ascontiguousarray(l2_normalize(R), dtype=np.float32)
        d = mahalanobis_distance(U, self.mu_boar, self.prec_boar)
        neg_d = -d
        score = ecdf_lower_tail(neg_d, self.ref_maha_sorted, self.ref_maha_scale)
        return {"distance": d, "neg_distance": neg_d, "score": score}

    def score(self, raw_vec: np.ndarray) -> float | np.ndarray:
        R, is_single = self._validate_input(raw_vec)
        if R.shape[0] == 0:
            return np.empty((0,), dtype=np.float32)
        scores = self.score_components(R)["score"].astype(np.float32)
        return float(scores[0]) if is_single else scores


class YoloMahalanobisScorer:
    """100% YOLO-internal per-scale 80-D Ledoit-Wolf Mahalanobis scorer."""

    def __init__(
        self,
        *,
        means: list[np.ndarray],
        precs: list[np.ndarray],
        refs_sorted: list[np.ndarray],
        scales: list[float],
        strides: np.ndarray,
        use_l2: bool,
        s_va: np.ndarray,
        tau_95: float | None = None,
        percentile: float = 5.0,
        schema_version: str = DEFAULT_MAHA_SCHEMA,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not (0.0 <= percentile <= 100.0):
            raise ValueError(f"percentile must be within [0, 100], got {percentile}")

        self.nl = len(means)
        if self.nl == 0 or not (len(precs) == len(refs_sorted) == len(scales) == self.nl):
            raise ValueError("All per-scale parameter lists must be non-empty and equal length.")

        self.means = [np.ascontiguousarray(m, dtype=np.float32).reshape(1, -1) for m in means]
        self.precs = [np.ascontiguousarray(p, dtype=np.float32) for p in precs]
        self.refs_sorted = [np.asarray(r, dtype=np.float64).reshape(-1) for r in refs_sorted]
        self.scales = [float(sc) for sc in scales]
        self.strides = np.asarray(strides, dtype=np.float32).reshape(-1)
        if self.strides.shape[0] != self.nl:
            raise ValueError("strides length must match number of scales.")

        self.feature_dim = int(self.means[0].shape[1])
        for s in range(self.nl):
            if self.means[s].shape[1] != self.feature_dim:
                raise ValueError(f"Scale {s} mean dim mismatch.")
            if self.precs[s].shape != (self.feature_dim, self.feature_dim):
                raise ValueError(f"Scale {s} precision matrix shape mismatch.")
            if self.refs_sorted[s].size == 0:
                raise ValueError(f"Scale {s} reference ECDF cannot be empty.")
            if not np.all(np.diff(self.refs_sorted[s]) >= -1e-12):
                raise ValueError(f"Scale {s} reference ECDF must be sorted ascending.")
            if not math.isfinite(self.scales[s]) or self.scales[s] <= 0.0:
                raise ValueError(f"Scale {s} tail scale must be finite and positive.")

        self.use_l2 = bool(use_l2)
        self.s_va = np.asarray(s_va, dtype=np.float64).reshape(-1)
        if self.s_va.size == 0:
            raise ValueError("s_va_yolo cannot be empty.")

        self.percentile = float(percentile)
        self.tau_95 = float(tau_95) if tau_95 is not None else float(np.percentile(self.s_va, 5.0))
        if math.isclose(self.percentile, 5.0) and tau_95 is not None:
            self.auto_threshold = self.tau_95
        else:
            self.auto_threshold = float(np.percentile(self.s_va, self.percentile))

        self.schema_version = str(schema_version)
        self.metadata = metadata or {}

    @classmethod
    def from_npz(cls, bank_path: str | Path, *, percentile: float = 5.0) -> "YoloMahalanobisScorer":
        path = Path(bank_path)
        if not path.exists():
            raise FileNotFoundError(f"Mahalanobis bank not found: {path}")
        with np.load(str(path), allow_pickle=True) as data:
            bank = {k: data[k] for k in data.files}
        return cls.from_bank_dict(bank, percentile=percentile)

    @classmethod
    def from_bank_dict(cls, bank: dict[str, Any], *, percentile: float = 5.0) -> "YoloMahalanobisScorer":
        missing = [k for k in REQUIRED_YOLO_MAHA_BASE_KEYS if k not in bank]
        if missing:
            raise KeyError(f"Mahalanobis bank is missing required YOLO keys: {missing}")
        nl = int(bank["yolo_nl"])
        means, precs, refs, scales = [], [], [], []
        for s in range(nl):
            for key in (f"yolo_mu_s{s}", f"yolo_prec_s{s}", f"yolo_ref_s{s}", f"yolo_scale_s{s}"):
                if key not in bank:
                    raise KeyError(f"Mahalanobis bank is missing required key: {key}")
            means.append(bank[f"yolo_mu_s{s}"])
            precs.append(bank[f"yolo_prec_s{s}"])
            refs.append(bank[f"yolo_ref_s{s}"])
            scales.append(float(bank[f"yolo_scale_s{s}"]))
        schema_raw = bank.get("schema_version", DEFAULT_MAHA_SCHEMA)
        schema_version = str(schema_raw.item() if hasattr(schema_raw, "item") else schema_raw)
        return cls(
            means=means,
            precs=precs,
            refs_sorted=refs,
            scales=scales,
            strides=bank["yolo_strides"],
            use_l2=bool(bank["yolo_use_l2"]),
            s_va=bank["s_va_yolo"],
            tau_95=float(bank["tau_95_yolo"]),
            percentile=percentile,
            schema_version=schema_version,
            metadata=_parse_metadata(bank),
        )

    def score_batch(self, feats: np.ndarray, scale_indices: np.ndarray) -> np.ndarray:
        """Score a batch of (N, 80) YOLO features with their corresponding scale indices (N,)."""
        arr = np.asarray(feats, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        if arr.shape[0] == 0:
            return np.empty((0,), dtype=np.float32)
        if arr.shape[1] != self.feature_dim:
            raise ValueError(f"Expected feature dim {self.feature_dim}, got {arr.shape[1]}")
        s_idx = np.asarray(scale_indices, dtype=np.int32).reshape(-1)
        if s_idx.shape[0] != arr.shape[0]:
            raise ValueError("scale_indices length must match number of features.")

        if self.use_l2:
            arr = np.ascontiguousarray(l2_normalize(arr), dtype=np.float32)

        scores = np.empty((arr.shape[0],), dtype=np.float32)
        for s in range(self.nl):
            mask = s_idx == s
            if not np.any(mask):
                continue
            d = mahalanobis_distance(arr[mask], self.means[s], self.precs[s])
            scores[mask] = ecdf_lower_tail(-d, self.refs_sorted[s], self.scales[s]).astype(np.float32)
        unknown = (s_idx < 0) | (s_idx >= self.nl)
        if np.any(unknown):
            raise ValueError(f"Invalid scale index outside [0, {self.nl}).")
        return scores

    def score(self, feat: np.ndarray, scale_index: int) -> float:
        return float(self.score_batch(np.asarray(feat, dtype=np.float32), np.array([scale_index], dtype=np.int32))[0])


class YoloDetectFeatureHook:
    """Context manager capturing YOLOv8n `Detect.cv3[s][-1]` (input features, class logits).

    Uses full-box-window anchor matching against post-NMS confidence for exact
    grid-cell recovery (`max_err ~ 1e-7`).
    """

    def __init__(self, yolo_model: Any, strides: np.ndarray | None = None, device: str | None = None) -> None:
        self.yolo_model = yolo_model
        # Ultralytics lazily builds a separate fused AutoBackend model on first call;
        # initialize it once so hooks attach to the actual inference module.
        if getattr(yolo_model, "predictor", None) is None:
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            kwargs = {"conf": 0.25, "verbose": False}
            if device is not None:
                kwargs["device"] = device
            yolo_model(dummy, **kwargs)
        predictor = getattr(yolo_model, "predictor", None)
        if predictor is not None and hasattr(predictor, "model"):
            backend = predictor.model
            inner = backend.model if hasattr(backend, "model") else backend
        else:
            inner = yolo_model.model
        head = inner.model[-1]
        self.head = head
        self.nl = int(head.nl)
        if strides is not None:
            self.strides = [float(s) for s in strides]
        else:
            self.strides = [float(s) for s in head.stride.tolist()]
        self._handles: list[Any] = []
        self._feat_in: dict[int, torch.Tensor] = {}
        self._cls_out: dict[int, torch.Tensor] = {}

    def __enter__(self) -> "YoloDetectFeatureHook":
        self._feat_in.clear()
        self._cls_out.clear()
        for s in range(self.nl):
            def _make_hook(scale_idx: int):
                def _hook(_module, inputs, output):
                    self._feat_in[scale_idx] = inputs[0].detach()
                    self._cls_out[scale_idx] = output.detach()
                return _hook
            self._handles.append(self.head.cv3[s][-1].register_forward_hook(_make_hook(s)))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def extract_box_features(
        self,
        boxes_xyxy: np.ndarray,
        confs: np.ndarray,
        orig_shape: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Match post-NMS boxes to their originating `(scale, y, x)` penultimate 80-D feature.

        Returns `(features (N, 80) f32, scale_indices (N,) i32, anchor_errors (N,) f32)`.
        """
        n = len(boxes_xyxy)
        if n == 0:
            return (
                np.empty((0, 80), dtype=np.float32),
                np.empty((0,), dtype=np.int32),
                np.empty((0,), dtype=np.float32),
            )
        if len(self._feat_in) != self.nl:
            raise RuntimeError("YOLO forward pass did not populate all Detect.cv3 scale hooks.")

        orig_h, orig_w = int(orig_shape[0]), int(orig_shape[1])
        h0, w0 = self._feat_in[0].shape[-2:]
        s0 = self.strides[0]
        h_lb = h0 * s0
        w_lb = w0 * s0
        gain = min(h_lb / float(orig_h), w_lb / float(orig_w))
        pad_w = (w_lb - orig_w * gain) * 0.5
        pad_h = (h_lb - orig_h * gain) * 0.5

        feat_dim = int(self._feat_in[0].shape[1])
        feats_cpu = [self._feat_in[s][0].float().cpu().numpy() for s in range(self.nl)]
        probs_cpu = [torch.sigmoid(self._cls_out[s][0, 0]).float().cpu().numpy() for s in range(self.nl)]

        out_feats = np.zeros((n, feat_dim), dtype=np.float32)
        out_scales = np.zeros((n,), dtype=np.int32)
        out_errs = np.zeros((n,), dtype=np.float32)

        for bi in range(n):
            x1, y1, x2, y2 = boxes_xyxy[bi]
            conf = float(confs[bi])
            x1_lb = float(x1) * gain + pad_w
            y1_lb = float(y1) * gain + pad_h
            x2_lb = float(x2) * gain + pad_w
            y2_lb = float(y2) * gain + pad_h

            best_err = float("inf")
            best_s, best_y, best_x = 0, 0, 0

            for s in range(self.nl):
                st = self.strides[s]
                prob_map = probs_cpu[s]
                hs, ws = prob_map.shape
                gx1 = max(0, int(math.floor(x1_lb / st)) - 1)
                gy1 = max(0, int(math.floor(y1_lb / st)) - 1)
                gx2 = min(ws - 1, int(math.ceil(x2_lb / st)) + 1)
                gy2 = min(hs - 1, int(math.ceil(y2_lb / st)) + 1)
                if gx2 < gx1 or gy2 < gy1:
                    continue
                window = prob_map[gy1 : gy2 + 1, gx1 : gx2 + 1]
                diffs = np.abs(window - conf)
                flat_idx = int(np.argmin(diffs))
                err = float(diffs.ravel()[flat_idx])
                if err < best_err:
                    best_err = err
                    dy, dx = divmod(flat_idx, window.shape[1])
                    best_s = s
                    best_y = gy1 + dy
                    best_x = gx1 + dx

            out_feats[bi] = feats_cpu[best_s][:, best_y, best_x]
            out_scales[bi] = best_s
            out_errs[bi] = best_err

        return out_feats, out_scales, out_errs
