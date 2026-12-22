#!/usr/bin/env python3
"""
build_yolo_logit_ood_bank.py
============================
Reproducible, zero-leakage builder for 100% YOLO-internal (ZERO ResNet-50,
ZERO KNN) logit/feature OOD detectors on `Model_A/model/best.pt`:
  1. `energy_yolo`     — Binary Free Energy (Liu et al., NeurIPS 2020)
  2. `vim_yolo`        — Virtual-logit Matching (Wang et al., CVPR 2022)
  3. `react_dice_yolo` — ReAct (NeurIPS 2021) + DICE (ECCV 2022)

STRICT ZERO-LEAKAGE GUARANTEE:
- Reads ONLY `images/train`, `labels/train`, `images/val`, and `labels/val` from
  `/Users/muhammed/Desktop/v0.3_wild_boar_closeup` (reusing exact clean-box
  filtering rules from `build_clean_bank.py`: 1,811 -> 1,713 clean orig train
  boxes).
- NEVER reads `images/test`, `labels/test`, `/Users/muhammed/Desktop/test`,
  `benchmark_manifest.csv`, or any held-out OOD dataset.
- Does NOT modify any existing `.npz` bank or any raw dataset files.
- ZERO hardcoded OOD species lists, ZERO arbitrary magic weights.

All parameters are stored in `Model_A/model/yolo_logit_ood_bank.npz` (< 0.2 MB!).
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
import build_clean_bank as bcb
import build_mahalanobis_bank as bmb

DEFAULT_DATASET = bcb.DEFAULT_DATASET
DEFAULT_YOLO = PROJECT_ROOT / "model" / "best.pt"
DEFAULT_OUT = PROJECT_ROOT / "model" / "yolo_logit_ood_bank.npz"

ENERGY_TEMPERATURE = 1.0
N_CV_FOLDS = 5
SEED = 42


def softplus(x: np.ndarray) -> np.ndarray:
    """Numerically stable log(1 + exp(x))."""
    x_arr = np.asarray(x, dtype=np.float64)
    return np.logaddexp(0.0, x_arr)


def binary_energy_score(z: np.ndarray, temperature: float = ENERGY_TEMPERATURE) -> np.ndarray:
    """Single-class binary free energy: -E(x) = T * log(1 + exp(z / T))."""
    return temperature * softplus(np.asarray(z, dtype=np.float64) / temperature)


def vim_residual(H: np.ndarray, origin: np.ndarray, P: np.ndarray) -> np.ndarray:
    X = H - origin[None, :]
    return np.linalg.norm(X - (X @ P.T) @ P, axis=1)


def fit_subspace(H: np.ndarray, origin: np.ndarray, dim: int) -> np.ndarray:
    _, _, Vt = np.linalg.svd(H - origin[None, :], full_matrices=False)
    return Vt[:dim]


def collect_yolo_cv3_with_logits(
    img_paths: list[Path],
    lbl_dir: Path,
    yolo: YOLO,
    hook: bmb.YoloCv3Hook,
    device: str,
    conf_thr: float = 0.25,
    allowed_keys: set[tuple[str, int]] | None = None,
    collect_fp: bool = False,
):
    """Capture exact 80-D cv3[-1] inputs, raw logits, W_s, b_s for TP (and FP IoU < 0.50)."""
    W_list: list[np.ndarray] | None = None
    b_list: list[np.ndarray] | None = None

    tp_h, tp_z, tp_s, tp_fn = [], [], [], []
    fp_h, fp_z, fp_s = [], [], []
    max_anchor_err = 0.0
    max_logit_err = 0.0

    for img_path in img_paths:
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        h_im, w_im = im.shape[:2]
        gt_norm = bcb.read_gt_boxes_norm(lbl_dir / f"{img_path.stem}.txt")
        gt_px = [
            ((cx - bw / 2.0) * w_im, (cy - bh / 2.0) * h_im, (cx + bw / 2.0) * w_im, (cy + bh / 2.0) * h_im)
            for cx, cy, bw, bh in gt_norm
        ]
        res = yolo(im, conf=conf_thr, device=device, verbose=False)[0].boxes
        if W_list is None:
            W_list = [hook.det.cv3[s][-1].weight.detach().cpu().numpy().reshape(1, 80).astype(np.float64) for s in range(hook.nl)]
            b_list = [hook.det.cv3[s][-1].bias.detach().cpu().numpy().reshape(1).astype(np.float64) for s in range(hook.nl)]
        if res is None or len(res) == 0:
            continue

        xyxy_arr = res.xyxy.cpu().numpy()
        conf_arr = res.conf.cpu().numpy()
        for box, c in zip(xyxy_arr, conf_arr):
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            scale, feat, err = hook.extract_anchor_feature((x1, y1, x2, y2), float(c), h_im, w_im)
            max_anchor_err = max(max_anchor_err, err)
            z = float(feat @ W_list[scale][0] + b_list[scale][0])
            p_check = 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
            max_logit_err = max(max_logit_err, abs(p_check - float(c)))

            iou, gt_idx = bmb.box_iou_max((x1, y1, x2, y2), gt_px)
            if iou >= 0.50:
                if allowed_keys is not None and (img_path.name, gt_idx) not in allowed_keys:
                    continue
                tp_h.append(feat)
                tp_z.append(z)
                tp_s.append(scale)
                tp_fn.append(img_path.name)
            elif collect_fp:
                fp_h.append(feat)
                fp_z.append(z)
                fp_s.append(scale)

    return {
        "W": W_list,
        "b": b_list,
        "tp_h": np.stack(tp_h, axis=0),
        "tp_z": np.array(tp_z, dtype=np.float64),
        "tp_s": np.array(tp_s, dtype=np.int32),
        "tp_fn": np.array(tp_fn),
        "fp_h": np.stack(fp_h, axis=0) if fp_h else np.empty((0, 80), dtype=np.float64),
        "fp_z": np.array(fp_z, dtype=np.float64),
        "fp_s": np.array(fp_s, dtype=np.int32),
        "max_anchor_err": float(max_anchor_err),
        "max_logit_err": float(max_logit_err),
    }


def make_cv_folds(fnames: np.ndarray, n_folds: int = N_CV_FOLDS, seed: int = SEED) -> np.ndarray:
    uniq = np.unique(fnames)
    perm = np.random.default_rng(seed).permutation(len(uniq))
    f2f = {fn: int(i % n_folds) for i, fn in enumerate(uniq[perm])}
    return np.array([f2f[fn] for fn in fnames], dtype=np.int32)


def build_yolo_logit_ood_bank(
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
    print("BUILD ZERO-LEAKAGE YOLO-INTERNAL LOGIT/FEATURE OOD BANK (NO RESNET, NO KNN)")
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

    # Compute exact same clean-box mask (1,811 -> 1,713) as build_clean_bank.py
    tr_crops, tr_metas, tr_bg_crops = bcb.extract_crops_and_bg(tr_orig, tr_lbl_dir, bg_per_img=2, bg_seed=SEED)
    resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    backbone = nn.Sequential(*list(resnet.children())[:-1]).to(device)
    backbone.eval()
    im_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    R_tr_raw = bcb.embed_resnet50(tr_crops, backbone, im_mean, im_std, device)
    R_bg_tr = bcb.embed_resnet50(tr_bg_crops, backbone, im_mean, im_std, device)
    keep_mask, clean_stats = bcb.clean_train_mask(R_tr_raw, R_bg_tr, tr_metas)
    allowed_keys = {(m["fname"], int(m["box_idx"])) for m, k in zip(tr_metas, keep_mask) if k}
    del resnet, backbone, R_tr_raw, R_bg_tr, tr_crops, tr_bg_crops
    if device == "mps":
        torch.mps.empty_cache()
    print(f"Clean train GT mask ready: {clean_stats['n_kept']}/{clean_stats['n_raw']} ({time.time() - t0:.1f}s)")

    # Extract YOLO cv3[-1] 80-D features & raw logits on train (clean TP) and val (TP + FP IoU < 0.50)
    # Use ONE hook instance so Ultralytics' lazily fused AutoBackend model stays hooked for both splits.
    yolo = YOLO(str(yolo_path))
    hook = bmb.YoloCv3Hook(yolo)
    try:
        tr_data = collect_yolo_cv3_with_logits(tr_orig, tr_lbl_dir, yolo, hook, device, conf_thr=0.25, allowed_keys=allowed_keys, collect_fp=False)
        va_data = collect_yolo_cv3_with_logits(va_imgs, va_lbl_dir, yolo, hook, device, conf_thr=0.25, allowed_keys=None, collect_fp=True)
    finally:
        hook.close()

    W_list, b_list = va_data["W"], va_data["b"]
    nl = len(W_list)
    # Verify exact linear head identity max |H @ W_s.T + b_s - z| < 1e-4
    max_head_err = 0.0
    for s in range(nl):
        for d in (tr_data, va_data):
            m = d["tp_s"] == s
            if m.sum() > 0:
                z_hat = d["tp_h"][m] @ W_list[s][0] + b_list[s][0]
                max_head_err = max(max_head_err, float(np.max(np.abs(z_hat - d["tp_z"][m]))))
    print(
        f"YOLO cv3 collected: train TP={len(tr_data['tp_z'])}, val TP={len(va_data['tp_z'])}, val FP={len(va_data['fp_z'])} | "
        f"max_anchor_err={max(tr_data['max_anchor_err'], va_data['max_anchor_err']):.2e} | "
        f"max_logit_err={max(tr_data['max_logit_err'], va_data['max_logit_err']):.2e} | "
        f"max_head_err={max_head_err:.2e} ({time.time() - t0:.1f}s)"
    )

    # ==========================================================================
    # 1. ENERGY SCORE (`energy_yolo`, Liu et al. NeurIPS 2020)
    # ==========================================================================
    s_tr_energy = binary_energy_score(tr_data["tp_z"], ENERGY_TEMPERATURE)
    s_va_energy = binary_energy_score(va_data["tp_z"], ENERGY_TEMPERATURE)
    s_fp_energy = binary_energy_score(va_data["fp_z"], ENERGY_TEMPERATURE)
    tau_95_energy = float(np.percentile(s_va_energy, 5.0))
    en_auroc = bcb.exact_auroc(s_va_energy, s_fp_energy)
    en_fp_rej = float(np.mean(s_fp_energy < tau_95_energy) * 100.0)
    print(f"\n[1] energy_yolo (T=1.0): tau_95={tau_95_energy:.5f} | val_fp AUROC={en_auroc:.4f} rej={en_fp_rej:.1f}%")

    # ==========================================================================
    # 2. ViM (`vim_yolo`, Wang et al. CVPR 2022) — strictly val vs val_fp sweep
    # ==========================================================================
    vim_sweep = {}
    best_vim_key = None
    best_vim_auroc = -1.0
    for origin_mode in ["pinv", "mean"]:
        for dim in [4, 8, 16, 32]:
            for use_ecdf in [False, True]:
                sv_parts, sf_parts, st_parts = [], [], []
                for s in range(nl):
                    tm = tr_data["tp_s"] == s
                    vm = va_data["tp_s"] == s
                    fm = va_data["fp_s"] == s
                    Ht, zt, fnt = tr_data["tp_h"][tm], tr_data["tp_z"][tm], tr_data["tp_fn"][tm]
                    o_s = (-np.linalg.pinv(W_list[s]) @ b_list[s]) if origin_mode == "pinv" else Ht.mean(axis=0)
                    P_s = fit_subspace(Ht, o_s, dim)
                    rt = vim_residual(Ht, o_s, P_s)
                    a_s = float(np.sum(np.maximum(zt, 0.0)) / (np.sum(rt) + 1e-12))

                    folds = make_cv_folds(fnt, N_CV_FOLDS, SEED + s)
                    v_cv = np.empty(len(Ht), dtype=np.float64)
                    for f in range(N_CV_FOLDS):
                        ft, fv = folds != f, folds == f
                        if ft.sum() < dim + 2 or fv.sum() == 0:
                            v_cv[fv] = zt[fv] - a_s * rt[fv]
                            continue
                        of = (-np.linalg.pinv(W_list[s]) @ b_list[s]) if origin_mode == "pinv" else Ht[ft].mean(axis=0)
                        Pf = fit_subspace(Ht[ft], of, dim)
                        rtf = vim_residual(Ht[ft], of, Pf)
                        af = float(np.sum(np.maximum(zt[ft], 0.0)) / (np.sum(rtf) + 1e-12))
                        rvf = vim_residual(Ht[fv], of, Pf)
                        v_cv[fv] = zt[fv] - af * rvf

                    if use_ecdf:
                        ref_s = np.sort(v_cv)
                        sc_s = float(np.std(v_cv) + 1e-8)
                        st_parts.append(bcb.ecdf_lower_tail(v_cv, ref_s, sc_s))
                        if vm.sum() > 0:
                            rv = vim_residual(va_data["tp_h"][vm], o_s, P_s)
                            sv_parts.append(bcb.ecdf_lower_tail(va_data["tp_z"][vm] - a_s * rv, ref_s, sc_s))
                        if fm.sum() > 0:
                            rf = vim_residual(va_data["fp_h"][fm], o_s, P_s)
                            sf_parts.append(bcb.ecdf_lower_tail(va_data["fp_z"][fm] - a_s * rf, ref_s, sc_s))
                    else:
                        st_parts.append(v_cv)
                        if vm.sum() > 0:
                            rv = vim_residual(va_data["tp_h"][vm], o_s, P_s)
                            sv_parts.append(va_data["tp_z"][vm] - a_s * rv)
                        if fm.sum() > 0:
                            rf = vim_residual(va_data["fp_h"][fm], o_s, P_s)
                            sf_parts.append(va_data["fp_z"][fm] - a_s * rf)

                sv_all = np.concatenate(sv_parts)
                sf_all = np.concatenate(sf_parts)
                au = bcb.exact_auroc(sv_all, sf_all)
                t_v = float(np.percentile(sv_all, 5.0))
                rej = float(np.mean(sf_all < t_v) * 100.0)
                key = f"{origin_mode}_D{dim}_{'ecdf' if use_ecdf else 'raw'}"
                vim_sweep[key] = {"val_fp_auroc": au, "val_fp_rej_pct": rej, "tau_95": t_v}
                if au > best_vim_auroc:
                    best_vim_auroc = au
                    best_vim_key = (origin_mode, dim, use_ecdf)

    print(f"\n[2] vim_yolo sweep top 5 (strictly val TP vs val FP):")
    for k, v in sorted(vim_sweep.items(), key=lambda kv: kv[1]["val_fp_auroc"], reverse=True)[:5]:
        print(f"    {k:<18}: val_fp AUROC={v['val_fp_auroc']:.4f} rej={v['val_fp_rej_pct']:.1f}% tau_95={v['tau_95']:.5f}")

    v_origin_mode, v_dim, v_use_ecdf = best_vim_key
    print(f"  -> Selected vim_yolo: origin={v_origin_mode}, D={v_dim}, ecdf={v_use_ecdf}")

    vim_save = {}
    st_v_parts, sv_v_parts, sf_v_parts = [], [], []
    vim_scale_meta = {}
    for s in range(nl):
        tm, vm, fm = tr_data["tp_s"] == s, va_data["tp_s"] == s, va_data["fp_s"] == s
        Ht, zt, fnt = tr_data["tp_h"][tm], tr_data["tp_z"][tm], tr_data["tp_fn"][tm]
        o_s = (-np.linalg.pinv(W_list[s]) @ b_list[s]) if v_origin_mode == "pinv" else Ht.mean(axis=0)
        P_s = fit_subspace(Ht, o_s, v_dim)
        rt = vim_residual(Ht, o_s, P_s)
        a_s = float(np.sum(np.maximum(zt, 0.0)) / (np.sum(rt) + 1e-12))

        folds = make_cv_folds(fnt, N_CV_FOLDS, SEED + s)
        v_cv = np.empty(len(Ht), dtype=np.float64)
        for f in range(N_CV_FOLDS):
            ft, fv = folds != f, folds == f
            if ft.sum() < v_dim + 2 or fv.sum() == 0:
                v_cv[fv] = zt[fv] - a_s * rt[fv]
                continue
            of = (-np.linalg.pinv(W_list[s]) @ b_list[s]) if v_origin_mode == "pinv" else Ht[ft].mean(axis=0)
            Pf = fit_subspace(Ht[ft], of, v_dim)
            rtf = vim_residual(Ht[ft], of, Pf)
            af = float(np.sum(np.maximum(zt[ft], 0.0)) / (np.sum(rtf) + 1e-12))
            v_cv[fv] = zt[fv] - af * vim_residual(Ht[fv], of, Pf)

        ref_s = np.sort(v_cv)
        sc_s = float(np.std(v_cv) + 1e-8)
        vim_save[f"vim_origin_s{s}"] = o_s.astype(np.float32)
        vim_save[f"vim_P_s{s}"] = P_s.astype(np.float32)
        vim_save[f"vim_alpha_s{s}"] = np.float64(a_s)
        vim_save[f"vim_ref_s{s}"] = ref_s.astype(np.float32)
        vim_save[f"vim_scale_s{s}"] = np.float64(sc_s)
        vim_scale_meta[f"scale_{s}"] = {"n_train": int(tm.sum()), "alpha": a_s, "r_tr_med": float(np.median(rt))}

        if v_use_ecdf:
            st_v_parts.append(bcb.ecdf_lower_tail(v_cv, ref_s, sc_s))
            if vm.sum() > 0:
                sv_v_parts.append(bcb.ecdf_lower_tail(va_data["tp_z"][vm] - a_s * vim_residual(va_data["tp_h"][vm], o_s, P_s), ref_s, sc_s))
            if fm.sum() > 0:
                sf_v_parts.append(bcb.ecdf_lower_tail(va_data["fp_z"][fm] - a_s * vim_residual(va_data["fp_h"][fm], o_s, P_s), ref_s, sc_s))
        else:
            st_v_parts.append(v_cv)
            if vm.sum() > 0:
                sv_v_parts.append(va_data["tp_z"][vm] - a_s * vim_residual(va_data["tp_h"][vm], o_s, P_s))
            if fm.sum() > 0:
                sf_v_parts.append(va_data["fp_z"][fm] - a_s * vim_residual(va_data["fp_h"][fm], o_s, P_s))

    s_tr_vim = np.concatenate(st_v_parts)
    s_va_vim = np.concatenate(sv_v_parts)
    s_fp_vim = np.concatenate(sf_v_parts)
    tau_95_vim = float(np.percentile(s_va_vim, 5.0))

    # ==========================================================================
    # 3. ReAct + DICE (`react_dice_yolo`, NeurIPS 2021 + ECCV 2022)
    # ==========================================================================
    rd_sweep = {}
    best_rd_cfg = None
    best_rd_auroc = -1.0
    for clip_mode in ["global", "channel"]:
        for p_react in [80.0, 85.0, 90.0, 95.0, 100.0]:
            for p_dice in [0.0, 0.2, 0.4, 0.6, 0.8]:
                sv_parts, sf_parts = [], []
                for s in range(nl):
                    tm, vm, fm = tr_data["tp_s"] == s, va_data["tp_s"] == s, va_data["fp_s"] == s
                    Ht = tr_data["tp_h"][tm]
                    if p_react >= 100.0:
                        c_s = np.full(80, np.inf, dtype=np.float64)
                    elif clip_mode == "global":
                        c_s = np.full(80, float(np.percentile(Ht, p_react)), dtype=np.float64)
                    else:
                        c_s = np.percentile(Ht, p_react, axis=0)
                    contrib_s = np.mean(Ht, axis=0) * W_list[s][0]
                    k_keep = max(1, int(round(80 * (1.0 - p_dice))))
                    thr_idx = np.argsort(contrib_s)[-k_keep:]
                    mask_s = np.zeros(80, dtype=np.float64)
                    mask_s[thr_idx] = 1.0
                    w_eff = W_list[s][0] * mask_s
                    if vm.sum() > 0:
                        hv = np.minimum(va_data["tp_h"][vm], c_s[None, :])
                        sv_parts.append(binary_energy_score(hv @ w_eff + b_list[s][0], ENERGY_TEMPERATURE))
                    if fm.sum() > 0:
                        hf = np.minimum(va_data["fp_h"][fm], c_s[None, :])
                        sf_parts.append(binary_energy_score(hf @ w_eff + b_list[s][0], ENERGY_TEMPERATURE))
                sv_all = np.concatenate(sv_parts)
                sf_all = np.concatenate(sf_parts)
                au = bcb.exact_auroc(sv_all, sf_all)
                t_rd = float(np.percentile(sv_all, 5.0))
                rej = float(np.mean(sf_all < t_rd) * 100.0)
                key = f"{clip_mode}_pr{int(p_react)}_pd{int(round(p_dice*100))}"
                rd_sweep[key] = {"val_fp_auroc": au, "val_fp_rej_pct": rej, "tau_95": t_rd}
                if au > best_rd_auroc:
                    best_rd_auroc = au
                    best_rd_cfg = (clip_mode, p_react, p_dice)

    print(f"\n[3] react_dice_yolo sweep top 5 (strictly val TP vs val FP):")
    for k, v in sorted(rd_sweep.items(), key=lambda kv: kv[1]["val_fp_auroc"], reverse=True)[:5]:
        print(f"    {k:<22}: val_fp AUROC={v['val_fp_auroc']:.4f} rej={v['val_fp_rej_pct']:.1f}% tau_95={v['tau_95']:.5f}")

    rd_clip_mode, rd_p_react, rd_p_dice = best_rd_cfg
    print(f"  -> Selected react_dice_yolo: clip={rd_clip_mode}, p_react={rd_p_react}, p_dice={rd_p_dice}")

    rd_save = {}
    st_rd_parts, sv_rd_parts, sf_rd_parts = [], [], []
    for s in range(nl):
        tm, vm, fm = tr_data["tp_s"] == s, va_data["tp_s"] == s, va_data["fp_s"] == s
        Ht = tr_data["tp_h"][tm]
        if rd_p_react >= 100.0:
            c_s = np.full(80, np.finfo(np.float32).max, dtype=np.float64)
        elif rd_clip_mode == "global":
            c_s = np.full(80, float(np.percentile(Ht, rd_p_react)), dtype=np.float64)
        else:
            c_s = np.percentile(Ht, rd_p_react, axis=0)
        contrib_s = np.mean(Ht, axis=0) * W_list[s][0]
        k_keep = max(1, int(round(80 * (1.0 - rd_p_dice))))
        mask_s = np.zeros(80, dtype=np.float64)
        mask_s[np.argsort(contrib_s)[-k_keep:]] = 1.0
        w_eff = W_list[s][0] * mask_s
        rd_save[f"rd_clip_s{s}"] = c_s.astype(np.float32)
        rd_save[f"rd_mask_s{s}"] = mask_s.astype(np.float32)

        ht_c = np.minimum(Ht, c_s[None, :])
        st_rd_parts.append(binary_energy_score(ht_c @ w_eff + b_list[s][0], ENERGY_TEMPERATURE))
        if vm.sum() > 0:
            hv_c = np.minimum(va_data["tp_h"][vm], c_s[None, :])
            sv_rd_parts.append(binary_energy_score(hv_c @ w_eff + b_list[s][0], ENERGY_TEMPERATURE))
        if fm.sum() > 0:
            hf_c = np.minimum(va_data["fp_h"][fm], c_s[None, :])
            sf_rd_parts.append(binary_energy_score(hf_c @ w_eff + b_list[s][0], ENERGY_TEMPERATURE))

    s_tr_rd = np.concatenate(st_rd_parts)
    s_va_rd = np.concatenate(sv_rd_parts)
    s_fp_rd = np.concatenate(sf_rd_parts)
    tau_95_rd = float(np.percentile(s_va_rd, 5.0))

    print("-" * 82)
    print("ZERO-LEAKAGE DIAGNOSTICS (VAL TP vs VAL YOLO FP, IoU < 0.50):")
    print(f"  energy_yolo     : tau_95={tau_95_energy:.5f} | AUROC={en_auroc:.4f} | val_fp rej={en_fp_rej:.1f}%")
    print(f"  vim_yolo        : tau_95={tau_95_vim:.5f} | AUROC={bcb.exact_auroc(s_va_vim, s_fp_vim):.4f} | val_fp rej={np.mean(s_fp_vim < tau_95_vim)*100:.1f}%")
    print(f"  react_dice_yolo : tau_95={tau_95_rd:.5f} | AUROC={bcb.exact_auroc(s_va_rd, s_fp_rd):.4f} | val_fp rej={np.mean(s_fp_rd < tau_95_rd)*100:.1f}%")
    print("=" * 82)

    head_save = {}
    for s in range(nl):
        head_save[f"W_s{s}"] = W_list[s].astype(np.float32)
        head_save[f"b_s{s}"] = b_list[s].astype(np.float32)

    metadata = {
        "schema_version": "yolo_logit_ood_bank_v1",
        "zero_resnet50_runtime": True,
        "zero_knn_album": True,
        "zero_test_leakage": True,
        "zero_hardcoded_ood_species": True,
        "cleaning": clean_stats,
        "verification": {
            "max_anchor_err": float(max(tr_data["max_anchor_err"], va_data["max_anchor_err"])),
            "max_logit_err": float(max(tr_data["max_logit_err"], va_data["max_logit_err"])),
            "max_head_err": max_head_err,
        },
        "energy_yolo": {"temperature": ENERGY_TEMPERATURE, "tau_95": tau_95_energy, "val_fp_auroc": en_auroc, "val_fp_rej_pct": en_fp_rej},
        "vim_yolo": {
            "origin_mode": v_origin_mode,
            "subspace_dim": v_dim,
            "use_ecdf": v_use_ecdf,
            "tau_95": tau_95_vim,
            "val_fp_auroc": bcb.exact_auroc(s_va_vim, s_fp_vim),
            "val_fp_rej_pct": float(np.mean(s_fp_vim < tau_95_vim) * 100.0),
            "scales": vim_scale_meta,
            "sweep_top5": dict(sorted(vim_sweep.items(), key=lambda kv: kv[1]["val_fp_auroc"], reverse=True)[:5]),
        },
        "react_dice_yolo": {
            "clip_mode": rd_clip_mode,
            "p_react": rd_p_react,
            "p_dice": rd_p_dice,
            "temperature": ENERGY_TEMPERATURE,
            "tau_95": tau_95_rd,
            "val_fp_auroc": bcb.exact_auroc(s_va_rd, s_fp_rd),
            "val_fp_rej_pct": float(np.mean(s_fp_rd < tau_95_rd) * 100.0),
            "sweep_top5": dict(sorted(rd_sweep.items(), key=lambda kv: kv[1]["val_fp_auroc"], reverse=True)[:5]),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        schema_version=np.array("yolo_logit_ood_bank_v1"),
        metadata_json=np.array(json.dumps(metadata)),
        nl=np.int32(nl),
        strides=np.array([8.0, 16.0, 32.0], dtype=np.float32),
        energy_temperature=np.float64(ENERGY_TEMPERATURE),
        # 1. Energy
        tau_95_energy=np.float64(tau_95_energy),
        s_tr_energy=s_tr_energy.astype(np.float32),
        s_va_energy=s_va_energy.astype(np.float32),
        s_fp_va_energy=s_fp_energy.astype(np.float32),
        # 2. ViM
        vim_origin_mode=np.array(v_origin_mode),
        vim_subspace_dim=np.int32(v_dim),
        vim_use_ecdf=np.bool_(v_use_ecdf),
        tau_95_vim=np.float64(tau_95_vim),
        s_tr_vim=s_tr_vim.astype(np.float32),
        s_va_vim=s_va_vim.astype(np.float32),
        s_fp_va_vim=s_fp_vim.astype(np.float32),
        **vim_save,
        # 3. ReAct + DICE
        rd_clip_mode=np.array(rd_clip_mode),
        rd_p_react=np.float64(rd_p_react),
        rd_p_dice=np.float64(rd_p_dice),
        tau_95_rd=np.float64(tau_95_rd),
        s_tr_rd=s_tr_rd.astype(np.float32),
        s_va_rd=s_va_rd.astype(np.float32),
        s_fp_va_rd=s_fp_rd.astype(np.float32),
        **rd_save,
        # Fused head weights for verification/parity
        **head_save,
        # Counts (no test data!)
        n_train_imgs=np.int32(len(tr_orig)),
        n_train_boxes=np.int32(len(tr_data["tp_z"])),
        n_val_imgs=np.int32(len(va_imgs)),
        n_val_boxes=np.int32(len(va_data["tp_z"])),
        n_val_fp_boxes=np.int32(len(va_data["fp_z"])),
        n_test_imgs=np.int32(0),
        n_test_boxes=np.int32(0),
    )
    print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.3f} MB) in {time.time() - t0:.1f}s")
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Build zero-leakage YOLO-internal logit/feature OOD bank.")
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET))
    parser.add_argument("--yolo", type=str, default=str(DEFAULT_YOLO))
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    build_yolo_logit_ood_bank(
        Path(args.dataset).expanduser().resolve(),
        Path(args.yolo).expanduser().resolve(),
        Path(args.out).expanduser().resolve(),
        device=args.device,
    )


if __name__ == "__main__":
    main()
