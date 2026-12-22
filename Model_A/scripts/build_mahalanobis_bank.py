#!/usr/bin/env python3
"""
build_mahalanobis_bank.py
=========================
Reproducible, zero-leakage builder for standalone **One-Class Ledoit-Wolf
Shrinkage Mahalanobis** OOD detection (`Model_A/model/mahalanobis_bank.npz`).

ZERO KNN ALBUM. ZERO BACKGROUND BANK. ZERO HARDCODED SPECIES LISTS.
ZERO ARBITRARY MAGIC WEIGHTS. ZERO TEST/OOD LEAKAGE.

Builds TWO clean, standalone one-class Mahalanobis models in one compact file
(~15 MB compressed float32, NO `U_tr` / `U_bg` KNN banks):

1. `mahalanobis` (Standalone One-Class ResNet-50 Mahalanobis):
   - Single Gaussian `(mu_boar, prec_boar)` fitted with analytic Ledoit-Wolf
     shrinkage on the 1,713 clean original `train` wild boar L2-normalized
     2048-D ResNet-50 features (exact same 98 dirty boxes excluded as
     `build_clean_bank.py`).
   - Distance:
         d(u) = sqrt((u - mu_boar)^T @ prec_boar @ (u - mu_boar))
   - Monotonic `[0, 1]` conformal p-value from clean-train 5-fold CV `-d`:
         score(u) = ecdf_lower_tail(-d(u); ref_maha_sorted, ref_maha_scale)
   - Threshold:
         tau_95 = percentile(score(val), 5.0)  (exact 95% Val TPR)
   - (Also logs raw-feature `R` vs L2-normalized `U` diagnostics in `metadata_json`.)

2. `mahalanobis_yolo` (100% YOLO-Internal — ZERO ResNet-50, ZERO KNN):
   - Hooks `best.pt` `Detect.cv3[s][-1]` input (80-D penultimate classification
     feature map) and output logit at scales `s = 0, 1, 2` (strides 8, 16, 32).
   - Matches each positive `train` detection (`IoU >= 0.50` to clean GT boxes,
     excluding the same 98 dirty boxes) to its exact winning anchor cell `(s, y, x)`
     via minimal `|sigmoid(cls_logit[s, 0, y, x]) - conf|` inside the box window.
   - Fits per-scale Ledoit-Wolf shrinkage Mahalanobis `(mu_s, prec_s)` on 80-D
     features (evaluating raw vs L2-normalized strictly on train_cv / val / val_bg).
   - Maps each scale's `-d_s(x)` to its clean-train 5-fold CV conformal p-value
     `p_s in (0, 1]` so all 3 scales share one exact threshold `tau_95 = val p05`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import build_clean_bank as bcb  # reuse exact zero-leakage extraction & cleaning rules

DEFAULT_DATASET = bcb.DEFAULT_DATASET
DEFAULT_YOLO = PROJECT_ROOT / "model" / "best.pt"
DEFAULT_OUT = PROJECT_ROOT / "model" / "mahalanobis_bank.npz"

N_CV_FOLDS = 5
SEED = 42


def box_iou_max(box_xyxy: tuple[float, float, float, float], gt_boxes: list[tuple[float, float, float, float]]) -> tuple[float, int]:
    if not gt_boxes:
        return 0.0, -1
    x1, y1, x2, y2 = box_xyxy
    a1 = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    best_iou, best_idx = 0.0, -1
    for idx, (gx1, gy1, gx2, gy2) in enumerate(gt_boxes):
        ix1, iy1 = max(x1, gx1), max(y1, gy1)
        ix2, iy2 = min(x2, gx2), min(y2, gy2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        a2 = max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1)
        union = a1 + a2 - inter
        if union > 0.0:
            iou = inter / union
            if iou > best_iou:
                best_iou, best_idx = iou, idx
    return best_iou, best_idx


class YoloCv3Hook:
    """Forward hook capturing 80-D penultimate features & logits at Detect.cv3[i][-1]."""

    def __init__(self, yolo_model: YOLO):
        self.det = yolo_model.model.model[-1]
        self.strides = [float(s) for s in self.det.stride.tolist()]
        self.nl = int(self.det.nl)
        self.feats: list[np.ndarray | None] = [None] * self.nl
        self.logits: list[np.ndarray | None] = [None] * self.nl
        self._handles = []
        for s in range(self.nl):
            def _make_hook(scale_idx: int):
                def _hook(_mod, inp, out):
                    self.feats[scale_idx] = inp[0].detach().cpu().numpy()
                    self.logits[scale_idx] = out.detach().cpu().numpy()
                return _hook
            self._handles.append(self.det.cv3[s][-1].register_forward_hook(_make_hook(s)))

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def extract_anchor_feature(
        self,
        box_xyxy: tuple[float, float, float, float],
        conf: float,
        orig_h: int,
        orig_w: int,
    ) -> tuple[int, np.ndarray, float]:
        """Match a predicted box to its exact winning (scale, y, x) anchor cell."""
        h0, w0 = self.feats[0].shape[2], self.feats[0].shape[3]
        h_lb = h0 * self.strides[0]
        w_lb = w0 * self.strides[0]
        gain = min(h_lb / orig_h, w_lb / orig_w)
        pad_w = (w_lb - orig_w * gain) / 2.0
        pad_h = (h_lb - orig_h * gain) / 2.0

        x1_lb = box_xyxy[0] * gain + pad_w
        y1_lb = box_xyxy[1] * gain + pad_h
        x2_lb = box_xyxy[2] * gain + pad_w
        y2_lb = box_xyxy[3] * gain + pad_h

        best_err = float("inf")
        best_scale = 0
        best_y = 0
        best_x = 0

        for s in range(self.nl):
            fm_logit = self.logits[s][0, 0]
            hs, ws = fm_logit.shape
            stride = self.strides[s]
            ix1 = max(0, int(np.floor(x1_lb / stride)) - 1)
            iy1 = max(0, int(np.floor(y1_lb / stride)) - 1)
            ix2 = min(ws, int(np.ceil(x2_lb / stride)) + 1)
            iy2 = min(hs, int(np.ceil(y2_lb / stride)) + 1)
            if iy2 <= iy1 or ix2 <= ix1:
                continue
            sub_z = fm_logit[iy1:iy2, ix1:ix2]
            sub_p = 1.0 / (1.0 + np.exp(-np.clip(sub_z, -50.0, 50.0)))
            errs = np.abs(sub_p - conf)
            flat_idx = int(np.argmin(errs))
            err = float(errs.ravel()[flat_idx])
            if err < best_err:
                best_err = err
                best_scale = s
                ry, rx = divmod(flat_idx, errs.shape[1])
                best_y = iy1 + ry
                best_x = ix1 + rx

        feat = self.feats[best_scale][0, :, best_y, best_x].astype(np.float64)
        return best_scale, feat, best_err


def collect_yolo_features(
    img_paths: list[Path],
    lbl_dir: Path,
    yolo: YOLO,
    hook: YoloCv3Hook,
    device: str,
    conf_thr: float = 0.25,
    allowed_keys: set[tuple[str, int]] | None = None,
    collect_fp: bool = False,
) -> tuple[list[np.ndarray], list[int], list[str], list[np.ndarray], list[int], float]:
    """Run YOLOv8n on train/val images and gather matched TP (and optional FP) cv3 features."""
    tp_feats: list[np.ndarray] = []
    tp_scales: list[int] = []
    tp_fnames: list[str] = []
    fp_feats: list[np.ndarray] = []
    fp_scales: list[int] = []
    max_match_err = 0.0

    for img_path in img_paths:
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        h, w = im.shape[:2]
        gt_norm = bcb.read_gt_boxes_norm(lbl_dir / f"{img_path.stem}.txt")
        gt_px = [
            ((cx - bw / 2.0) * w, (cy - bh / 2.0) * h, (cx + bw / 2.0) * w, (cy + bh / 2.0) * h)
            for cx, cy, bw, bh in gt_norm
        ]
        res = yolo(im, conf=conf_thr, device=device, verbose=False)[0].boxes
        if res is None or len(res) == 0:
            continue
        xyxy_arr = res.xyxy.cpu().numpy()
        conf_arr = res.conf.cpu().numpy()
        for box, c in zip(xyxy_arr, conf_arr):
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            scale, feat, err = hook.extract_anchor_feature((x1, y1, x2, y2), float(c), h, w)
            max_match_err = max(max_match_err, err)
            iou, gt_idx = box_iou_max((x1, y1, x2, y2), gt_px)
            if iou >= 0.50:
                if allowed_keys is not None and (img_path.name, gt_idx) not in allowed_keys:
                    continue
                tp_feats.append(feat)
                tp_scales.append(scale)
                tp_fnames.append(img_path.name)
            elif collect_fp and iou < 0.10:
                fp_feats.append(feat)
                fp_scales.append(scale)

    return tp_feats, tp_scales, tp_fnames, fp_feats, fp_scales, max_match_err


def build_mahalanobis_bank(
    dataset_root: Path,
    yolo_path: Path,
    out_path: Path,
    device: str | None = None,
) -> dict:
    t0 = time.time()
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    print("=" * 82)
    print("BUILD ZERO-LEAKAGE STANDALONE MAHALANOBIS BANK (NO KNN, NO BG BANK)")
    print("=" * 82)
    print(f"Dataset root : {dataset_root}")
    print(f"YOLO model   : {yolo_path}")
    print(f"Output bank  : {out_path}")
    print(f"Device       : {device}")

    tr_img_dir = dataset_root / "images" / "train"
    tr_lbl_dir = dataset_root / "labels" / "train"
    va_img_dir = dataset_root / "images" / "val"
    va_lbl_dir = dataset_root / "labels" / "val"

    tr_all = sorted(tr_img_dir.glob("*.jpg"))
    tr_orig = [p for p in tr_all if "closeup" not in p.name and "_bg" not in p.name]
    va_imgs = sorted(va_img_dir.glob("*.jpg"))

    # ==========================================================================
    # PART 1: STANDALONE ONE-CLASS RESNET-50 MAHALANOBIS (NO KNN, NO BG BANK)
    # ==========================================================================
    tr_crops, tr_metas, tr_bg_crops = bcb.extract_crops_and_bg(tr_orig, tr_lbl_dir, bg_per_img=2, bg_seed=SEED)
    va_crops, va_metas, va_bg_crops = bcb.extract_crops_and_bg(va_imgs, va_lbl_dir, bg_per_img=2, bg_seed=SEED + 1000)

    resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    backbone = nn.Sequential(*list(resnet.children())[:-1]).to(device)
    backbone.eval()
    W_fc = resnet.fc.weight.detach().cpu().numpy().astype(np.float64)
    im_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    other_ids = np.setdiff1d(np.arange(W_fc.shape[0], dtype=np.int32), bcb.SWINE_CLASS_IDS)

    R_tr_raw = bcb.embed_resnet50(tr_crops, backbone, im_mean, im_std, device)
    R_bg_tr = bcb.embed_resnet50(tr_bg_crops, backbone, im_mean, im_std, device)
    R_va = bcb.embed_resnet50(va_crops, backbone, im_mean, im_std, device)
    R_bg_va = bcb.embed_resnet50(va_bg_crops, backbone, im_mean, im_std, device)

    # Reuse exact clean box mask (1,811 -> 1,713)
    keep_mask, clean_stats = bcb.clean_train_mask(R_tr_raw, R_bg_tr, tr_metas)
    allowed_keys = {(m["fname"], int(m["box_idx"])) for m, k in zip(tr_metas, keep_mask) if k}
    R_tr = R_tr_raw[keep_mask]
    tr_fnames_clean = np.array([m["fname"] for m, k in zip(tr_metas, keep_mask) if k])
    U_tr = bcb.l2_normalize(R_tr)
    U_va = bcb.l2_normalize(R_va)
    U_bg_tr = bcb.l2_normalize(R_bg_tr)
    U_bg_va = bcb.l2_normalize(R_bg_va)
    va_is_ir = np.array([m["color_diff"] < 2.0 for m in va_metas], dtype=bool)
    print(f"ResNet-50 features ready: clean={len(U_tr)}, val={len(U_va)}, val_bg={len(U_bg_va)} ({time.time() - t0:.1f}s)")

    # Compare raw R vs L2-normalized U strictly on train/val/val_bg/syn_997
    med_norm = float(np.median(np.linalg.norm(R_tr, axis=1)))
    U_syn = bcb.l2_normalize(np.maximum(0.0, W_fc[other_ids]))
    R_op, R_hd = U_syn * med_norm, bcb.l2_normalize(0.5 * bcb.l2_normalize(R_tr.mean(0, keepdims=True)) + 0.5 * U_syn) * med_norm
    raw_vs_l2 = {}
    for nm, xtr, xva, xbg, xop, xhd in [
        ("raw", R_tr, R_va, R_bg_va, R_op, R_hd),
        ("l2", U_tr, U_va, U_bg_va, bcb.l2_normalize(R_op), bcb.l2_normalize(R_hd)),
    ]:
        mu_x, sig_x, lam_x = bcb.ledoit_wolf_covariance(xtr)
        p_x = np.linalg.inv(sig_x)
        d_va = bcb.mahalanobis_distance(xva, mu_x, p_x)
        d_bg = bcb.mahalanobis_distance(xbg, mu_x, p_x)
        d_op = bcb.mahalanobis_distance(xop, mu_x, p_x)
        d_hd = bcb.mahalanobis_distance(xhd, mu_x, p_x)
        t_x = np.percentile(-d_va, 5.0)
        raw_vs_l2[nm] = {
            "lam": lam_x,
            "val_bg_auroc": bcb.exact_auroc(-d_va, -d_bg),
            "val_bg_rej_pct": float(np.mean(-d_bg < t_x) * 100.0),
            "syn_open_rej_pct": float(np.mean(-d_op < t_x) * 100.0),
            "syn_hard_rej_pct": float(np.mean(-d_hd < t_x) * 100.0),
        }
    print(f"ResNet raw vs L2: {json.dumps(raw_vs_l2)}")

    # Primary standalone ResNet-50 Mahalanobis (L2-normalized U_tr — single Gaussian, NO KNN!)
    mu_boar, sig_boar, lam_boar = bcb.ledoit_wolf_covariance(U_tr)
    prec_boar = np.linalg.inv(sig_boar)
    prec_boar_f32 = prec_boar.astype(np.float32)
    mu_boar_f32 = mu_boar.astype(np.float32)
    min_eig_f32 = float(np.linalg.eigvalsh(prec_boar_f32.astype(np.float64)).min())
    max_f32_err = float(
        np.max(
            np.abs(
                bcb.mahalanobis_distance(U_va, mu_boar, prec_boar)
                - bcb.mahalanobis_distance(U_va.astype(np.float32), mu_boar_f32, prec_boar_f32)
            )
        )
    )
    print(f"ResNet prec_boar: lam={lam_boar:.5f}, f32 min_eig={min_eig_f32:.4f}, max_abs_d_err={max_f32_err:.6f}")

    # 5-fold image-grouped CV for honest train -d_boar reference ECDF
    uniq_fnames = np.unique(tr_fnames_clean)
    perm = np.random.default_rng(SEED).permutation(len(uniq_fnames))
    fn_to_fold = {fn: int(i % N_CV_FOLDS) for i, fn in enumerate(uniq_fnames[perm])}
    folds = np.array([fn_to_fold[fn] for fn in tr_fnames_clean])
    neg_d_tr_cv = np.empty(len(U_tr), dtype=np.float64)
    for f in range(N_CV_FOLDS):
        tm, vm = folds != f, folds == f
        mbf, Sbf, _ = bcb.ledoit_wolf_covariance(U_tr[tm])
        neg_d_tr_cv[vm] = -bcb.mahalanobis_distance(U_tr[vm], mbf, np.linalg.inv(Sbf))

    ref_maha_sorted = np.sort(neg_d_tr_cv)
    ref_maha_scale = float(np.std(neg_d_tr_cv) + 1e-8)

    def score_resnet_maha(U: np.ndarray) -> np.ndarray:
        return bcb.ecdf_lower_tail(-bcb.mahalanobis_distance(U, mu_boar, prec_boar), ref_maha_sorted, ref_maha_scale)

    s_tr_maha = bcb.ecdf_lower_tail(neg_d_tr_cv, ref_maha_sorted, ref_maha_scale)
    s_va_maha = score_resnet_maha(U_va)
    s_bg_maha = score_resnet_maha(U_bg_tr)
    s_bg_va_maha = score_resnet_maha(U_bg_va)
    s_op_maha = score_resnet_maha(bcb.l2_normalize(R_op))
    s_hd_maha = score_resnet_maha(bcb.l2_normalize(R_hd))
    tau_95_maha = float(np.percentile(s_va_maha, 5.0))

    # ==========================================================================
    # PART 2: 100% YOLO-INTERNAL PER-SCALE 80-D MAHALANOBIS (NO RESNET, NO KNN)
    # ==========================================================================
    print("\nCollecting YOLOv8n internal cv3[-1] 80-D features on train & val...")
    yolo = YOLO(str(yolo_path))
    hook = YoloCv3Hook(yolo)
    try:
        tr_y_feats, tr_y_scales, tr_y_fnames, _, _, tr_err = collect_yolo_features(
            tr_orig, tr_lbl_dir, yolo, hook, device, conf_thr=0.25, allowed_keys=allowed_keys, collect_fp=False
        )
        va_y_feats, va_y_scales, _, va_fp_feats, va_fp_scales, va_err = collect_yolo_features(
            va_imgs, va_lbl_dir, yolo, hook, device, conf_thr=0.25, allowed_keys=None, collect_fp=True
        )
    finally:
        hook.close()

    print(
        f"YOLO cv3 collected: train TP={len(tr_y_feats)}, val TP={len(va_y_feats)}, val FP={len(va_fp_feats)} | "
        f"max anchor conf err: tr={tr_err:.2e}, va={va_err:.2e} ({time.time() - t0:.1f}s)"
    )

    tr_y_feats_arr = np.stack(tr_y_feats, axis=0)
    tr_y_scales_arr = np.array(tr_y_scales, dtype=np.int32)
    tr_y_fnames_arr = np.array(tr_y_fnames)
    va_y_feats_arr = np.stack(va_y_feats, axis=0)
    va_y_scales_arr = np.array(va_y_scales, dtype=np.int32)
    va_fp_feats_arr = np.stack(va_fp_feats, axis=0) if va_fp_feats else np.empty((0, 80), dtype=np.float64)
    va_fp_scales_arr = np.array(va_fp_scales, dtype=np.int32)

    # Compare raw vs L2-normalized on YOLO 80-D (strictly val TP vs val YOLO FP!)
    yolo_raw_vs_l2 = {}
    for nm, norm_fn in [("raw", lambda x: x), ("l2", bcb.l2_normalize)]:
        sv_list, sf_list = [], []
        for s in range(3):
            tm = tr_y_scales_arr == s
            vm = va_y_scales_arr == s
            fm = va_fp_scales_arr == s
            if tm.sum() < 10:
                continue
            Xtr_s = norm_fn(tr_y_feats_arr[tm])
            mu_s, sig_s, lam_s = bcb.ledoit_wolf_covariance(Xtr_s)
            p_s = np.linalg.inv(sig_s)
            # 5-fold CV for scale conformal reference
            uf_s = np.unique(tr_y_fnames_arr[tm])
            perm_s = np.random.default_rng(SEED + s).permutation(len(uf_s))
            f2f_s = {fn: int(i % N_CV_FOLDS) for i, fn in enumerate(uf_s[perm_s])}
            fl_s = np.array([f2f_s[fn] for fn in tr_y_fnames_arr[tm]])
            nd_cv = np.empty(len(Xtr_s), dtype=np.float64)
            for f in range(N_CV_FOLDS):
                f_tr, f_va = fl_s != f, fl_s == f
                if f_tr.sum() < 5 or f_va.sum() == 0:
                    nd_cv[f_va] = -bcb.mahalanobis_distance(Xtr_s[f_va], mu_s, p_s)
                    continue
                mf, sf, _ = bcb.ledoit_wolf_covariance(Xtr_s[f_tr])
                nd_cv[f_va] = -bcb.mahalanobis_distance(Xtr_s[f_va], mf, np.linalg.inv(sf))
            ref_s = np.sort(nd_cv)
            sc_s = float(np.std(nd_cv) + 1e-8)
            if vm.sum() > 0:
                sv_list.append(bcb.ecdf_lower_tail(-bcb.mahalanobis_distance(norm_fn(va_y_feats_arr[vm]), mu_s, p_s), ref_s, sc_s))
            if fm.sum() > 0:
                sf_list.append(bcb.ecdf_lower_tail(-bcb.mahalanobis_distance(norm_fn(va_fp_feats_arr[fm]), mu_s, p_s), ref_s, sc_s))
        sv_all = np.concatenate(sv_list)
        sf_all = np.concatenate(sf_list) if sf_list else np.empty((0,))
        au = bcb.exact_auroc(sv_all, sf_all) if len(sf_all) > 0 else 0.0
        t_y = float(np.percentile(sv_all, 5.0))
        yolo_raw_vs_l2[nm] = {
            "val_fp_auroc": au,
            "val_fp_rej_pct": float(np.mean(sf_all < t_y) * 100.0) if len(sf_all) > 0 else 0.0,
            "tau_95": t_y,
        }
    print(f"YOLO 80-D raw vs L2 (val TP vs val YOLO FP): {json.dumps(yolo_raw_vs_l2)}")
    yolo_use_l2 = yolo_raw_vs_l2["l2"]["val_fp_auroc"] >= yolo_raw_vs_l2["raw"]["val_fp_auroc"]
    yolo_norm_fn = bcb.l2_normalize if yolo_use_l2 else (lambda x: x)
    print(f"Selected YOLO 80-D space: {'L2-normalized' if yolo_use_l2 else 'raw'}")

    # Fit & store final per-scale 80-D parameters (variable-length refs packed cleanly!)
    yolo_save = {}
    s_tr_yolo_all, s_va_yolo_all, s_fp_yolo_all = [], [], []
    yolo_scale_stats = {}
    for s in range(3):
        tm = tr_y_scales_arr == s
        vm = va_y_scales_arr == s
        fm = va_fp_scales_arr == s
        Xtr_s = yolo_norm_fn(tr_y_feats_arr[tm])
        mu_s, sig_s, lam_s = bcb.ledoit_wolf_covariance(Xtr_s)
        prec_s = np.linalg.inv(sig_s)

        uf_s = np.unique(tr_y_fnames_arr[tm])
        perm_s = np.random.default_rng(SEED + s).permutation(len(uf_s))
        f2f_s = {fn: int(i % N_CV_FOLDS) for i, fn in enumerate(uf_s[perm_s])}
        fl_s = np.array([f2f_s[fn] for fn in tr_y_fnames_arr[tm]])
        nd_cv = np.empty(len(Xtr_s), dtype=np.float64)
        for f in range(N_CV_FOLDS):
            f_tr, f_va = fl_s != f, fl_s == f
            if f_tr.sum() < 5 or f_va.sum() == 0:
                nd_cv[f_va] = -bcb.mahalanobis_distance(Xtr_s[f_va], mu_s, prec_s)
                continue
            mf, sf, _ = bcb.ledoit_wolf_covariance(Xtr_s[f_tr])
            nd_cv[f_va] = -bcb.mahalanobis_distance(Xtr_s[f_va], mf, np.linalg.inv(sf))

        ref_s = np.sort(nd_cv)
        sc_s = float(np.std(nd_cv) + 1e-8)
        yolo_save[f"yolo_mu_s{s}"] = mu_s.astype(np.float32)
        yolo_save[f"yolo_prec_s{s}"] = prec_s.astype(np.float32)
        yolo_save[f"yolo_lam_s{s}"] = np.float64(lam_s)
        yolo_save[f"yolo_ref_s{s}"] = ref_s.astype(np.float32)
        yolo_save[f"yolo_scale_s{s}"] = np.float64(sc_s)

        s_tr_s = bcb.ecdf_lower_tail(nd_cv, ref_s, sc_s)
        s_tr_yolo_all.append(s_tr_s)
        if vm.sum() > 0:
            s_va_s = bcb.ecdf_lower_tail(-bcb.mahalanobis_distance(yolo_norm_fn(va_y_feats_arr[vm]), mu_s, prec_s), ref_s, sc_s)
            s_va_yolo_all.append(s_va_s)
        if fm.sum() > 0:
            s_fp_s = bcb.ecdf_lower_tail(-bcb.mahalanobis_distance(yolo_norm_fn(va_fp_feats_arr[fm]), mu_s, prec_s), ref_s, sc_s)
            s_fp_yolo_all.append(s_fp_s)

        yolo_scale_stats[f"scale_{s}"] = {
            "n_train": int(tm.sum()),
            "n_val": int(vm.sum()),
            "n_val_fp": int(fm.sum()),
            "lam": float(lam_s),
            "f32_min_eig": float(np.linalg.eigvalsh(prec_s.astype(np.float32).astype(np.float64)).min()),
        }

    s_tr_yolo = np.concatenate(s_tr_yolo_all)
    s_va_yolo = np.concatenate(s_va_yolo_all)
    s_fp_yolo = np.concatenate(s_fp_yolo_all) if s_fp_yolo_all else np.empty((0,), dtype=np.float64)
    tau_95_yolo = float(np.percentile(s_va_yolo, 5.0))

    print("-" * 82)
    print("ZERO-LEAKAGE DIAGNOSTICS (TRAIN_CV / VAL / VAL_BG / VAL_FP / SYN_997):")
    print(f"  [1] mahalanobis (Standalone ResNet-50 LW, NO KNN, NO BG bank, tau_95={tau_95_maha:.5f}):")
    print(f"      tr_cv TPR={np.mean(s_tr_maha>=tau_95_maha)*100:.2f}% | val TPR={np.mean(s_va_maha>=tau_95_maha)*100:.2f}% (IR {np.mean(s_va_maha[va_is_ir]>=tau_95_maha)*100:.1f}% / Col {np.mean(s_va_maha[~va_is_ir]>=tau_95_maha)*100:.1f}%)")
    print(f"      val_bg AUROC={bcb.exact_auroc(s_va_maha, s_bg_va_maha):.4f} rej={np.mean(s_bg_va_maha<tau_95_maha)*100:.2f}% | syn_open rej={np.mean(s_op_maha<tau_95_maha)*100:.1f}% | syn_hard rej={np.mean(s_hd_maha<tau_95_maha)*100:.1f}%")
    print(f"  [2] mahalanobis_yolo (100% YOLO-internal cv3 80-D, {'L2' if yolo_use_l2 else 'raw'}, tau_95={tau_95_yolo:.5f}):")
    print(f"      scales={json.dumps(yolo_scale_stats)}")
    print(f"      tr_cv TPR={np.mean(s_tr_yolo>=tau_95_yolo)*100:.2f}% | val TPR={np.mean(s_va_yolo>=tau_95_yolo)*100:.2f}% | val_fp AUROC={bcb.exact_auroc(s_va_yolo, s_fp_yolo):.4f} rej={np.mean(s_fp_yolo<tau_95_yolo)*100:.1f}%")
    print("=" * 82)

    metadata = {
        "schema_version": "mahalanobis_bank_v1",
        "zero_knn_album": True,
        "zero_bg_bank": True,
        "zero_test_leakage": True,
        "zero_hardcoded_ood_species": True,
        "cleaning": clean_stats,
        "resnet_raw_vs_l2": raw_vs_l2,
        "resnet_lw": {"lam_boar": lam_boar, "f32_min_eig": min_eig_f32, "f32_max_abs_d_err": max_f32_err},
        "yolo_raw_vs_l2": yolo_raw_vs_l2,
        "yolo_use_l2": yolo_use_l2,
        "yolo_max_anchor_conf_err": {"train": tr_err, "val": va_err},
        "yolo_scales": yolo_scale_stats,
        "diagnostics": {
            "maha_tau_95": tau_95_maha,
            "maha_train_cv_tpr_pct": float(np.mean(s_tr_maha >= tau_95_maha) * 100.0),
            "maha_val_tpr_pct": float(np.mean(s_va_maha >= tau_95_maha) * 100.0),
            "maha_val_bg_auroc": bcb.exact_auroc(s_va_maha, s_bg_va_maha),
            "maha_val_bg_reject_pct": float(np.mean(s_bg_va_maha < tau_95_maha) * 100.0),
            "maha_syn_open_reject_pct": float(np.mean(s_op_maha < tau_95_maha) * 100.0),
            "maha_syn_hard_reject_pct": float(np.mean(s_hd_maha < tau_95_maha) * 100.0),
            "yolo_maha_tau_95": tau_95_yolo,
            "yolo_maha_val_fp_auroc": bcb.exact_auroc(s_va_yolo, s_fp_yolo) if len(s_fp_yolo) > 0 else 0.0,
            "yolo_maha_val_fp_reject_pct": float(np.mean(s_fp_yolo < tau_95_yolo) * 100.0) if len(s_fp_yolo) > 0 else 0.0,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        # Metadata
        schema_version=np.array("mahalanobis_bank_v1"),
        metadata_json=np.array(json.dumps(metadata)),
        # Standalone One-Class ResNet-50 Mahalanobis (ZERO KNN U_tr/U_bg!)
        mu_boar=mu_boar_f32,
        prec_boar=prec_boar_f32,
        lam_boar=np.float64(lam_boar),
        ref_maha_sorted=ref_maha_sorted.astype(np.float32),
        ref_maha_scale=np.float64(ref_maha_scale),
        tau_95=np.float64(tau_95_maha),
        s_tr=s_tr_maha.astype(np.float32),
        s_va=s_va_maha.astype(np.float32),
        s_bg=s_bg_maha.astype(np.float32),
        s_bg_va=s_bg_va_maha.astype(np.float32),
        # 100% YOLO-Internal per-scale 80-D Mahalanobis (ZERO ResNet-50, ZERO KNN!)
        yolo_use_l2=np.bool_(yolo_use_l2),
        yolo_nl=np.int32(3),
        yolo_strides=np.array([8.0, 16.0, 32.0], dtype=np.float32),
        tau_95_yolo=np.float64(tau_95_yolo),
        s_tr_yolo=s_tr_yolo.astype(np.float32),
        s_va_yolo=s_va_yolo.astype(np.float32),
        s_fp_va_yolo=s_fp_yolo.astype(np.float32),
        **yolo_save,
        # Counts (ZERO test/challenge data!)
        n_train_imgs=np.int32(len(tr_orig)),
        n_train_boxes_raw=np.int32(len(R_tr_raw)),
        n_train_boxes=np.int32(len(U_tr)),
        n_bg_patches=np.int32(len(U_bg_tr)),
        n_val_imgs=np.int32(len(va_imgs)),
        n_val_boxes=np.int32(len(U_va)),
        n_val_bg_patches=np.int32(len(U_bg_va)),
        n_yolo_train_boxes=np.int32(len(tr_y_feats_arr)),
        n_yolo_val_boxes=np.int32(len(va_y_feats_arr)),
        n_test_imgs=np.int32(0),
        n_test_boxes=np.int32(0),
    )
    print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.3f} MB) in {time.time() - t0:.1f}s")
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Build zero-leakage standalone Mahalanobis bank for Model A.")
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET))
    parser.add_argument("--yolo", type=str, default=str(DEFAULT_YOLO))
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    build_mahalanobis_bank(
        Path(args.dataset).expanduser().resolve(),
        Path(args.yolo).expanduser().resolve(),
        Path(args.out).expanduser().resolve(),
        device=args.device,
    )


if __name__ == "__main__":
    main()
