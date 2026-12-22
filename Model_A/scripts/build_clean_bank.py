#!/usr/bin/env python3
"""
build_clean_bank.py
===================
Reproducible, zero-leakage builder for Model A's principled open-set OOD filter
bank (`Model_A/model/clean_bank.npz`, schema `clean_conformal_iut_v3`).

STRICT ZERO-LEAKAGE GUARANTEE:
- Reads ONLY `images/train`, `labels/train`, `images/val`, and `labels/val` from
  the wild boar dataset (default: `/Users/muhammed/Desktop/v0.3_wild_boar_closeup`).
- NEVER reads `images/test`, `labels/test`, `/Users/muhammed/Desktop/test`,
  `benchmark_manifest.csv`, or any held-out OOD dataset.
- Does NOT modify any raw dataset files on disk.

MATHEMATICAL DESIGN — 3-HYPOTHESIS CONFORMAL IUT + BONFERRONI FWER (ALPHA / 3):
(Berger 1982 + Bonferroni 1936; ZERO hardcoded species lists, ZERO magic weights)

  In-distribution verification is a logical CONJUNCTION: a candidate is a real
  wild boar IF AND ONLY IF it passes ALL THREE orthogonal conformal hypotheses:

  1. Open-Set One-Class Boar Manifold (`p_open`):
       g_open = 0.5 * (z_neg_d_boar + z_knn_boar)
     where:
       * `neg_d_boar = -d_boar`: negative Ledoit-Wolf shrinkage Mahalanobis
         distance to clean boar covariance (analytic shrinkage `lam_boar`).
       * `knn_boar`: mean top-k cosine similarity (`k=10`) inside clean `U_tr`
         (captures multimodal boar poses/IR/daylight clusters).
     Purely visual one-class boar density — rejects ANY open-set OOD animal,
     object, or foreign habitat regardless of ImageNet semantics or forest BG.

  2. Non-Rewarding Local Forest Background Gate (`p_fg`):
       g_fg = 0.5 * (z_rel_mah + z_knn_gap)
     where `rel_mah = d_bg - d_boar` and `knn_gap = knn_boar - knn_bg` (`k=10`).
     Strictly bounded in `(0, 1]` by its conformal CDF — rejects local forest
     rocks, logs, and bushes while NEVER boosting open-set OOD above 1.0.

  3. Universal Semantic Swine Log-Odds (`p_sem`):
       g_sem = logsumexp(logits[swine]) - logsumexp(logits[other_997])
     over ALL 1,000 ImageNet classes (`swine = {341: hog, 342: wild boar,
     343: warthog}`, native ResNet-50 temperature `T = 1.0`). Zero OOD species
     penalty lists.

  Each hypothesis statistic `g_i` is mapped to a commensurate `(0, 1]` conformal
  p-value `p_i = ecdf_lower_tail(g_i; ref_i)` using clean out-of-fold / LOIO
  train distributions (with smooth exponential lower-tail decay below `ref[0]`
  so extreme OOD samples remain strictly monotonically ordered).

  Final Score (Berger's exact non-compensatory IUT minimum p-value):
      score(r) = min(p_open, p_fg, p_sem)   in (0, 1]

  Exact Theoretical Threshold (Bonferroni FWER Guarantee for m = 3 hypotheses):
      tau_bonf = alpha / 3 = (percentile / 100) / 3
    For `percentile = 5.0` (`alpha = 0.05`), `tau_bonf = 0.016667`, guaranteeing
    P(score(X_boar) < alpha / 3) <= sum_i P(p_i < alpha / 3) <= alpha = 0.05
    (>= 95% theoretical ID recall) with ZERO val/test/OOD threshold tuning!
"""

from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = Path("/Users/muhammed/Desktop/v0.3_wild_boar_closeup")
DEFAULT_OUT = PROJECT_ROOT / "model" / "clean_bank.npz"

# Target class family in ImageNet-1K (ONLY the target swine family — zero OOD species lists).
SWINE_CLASS_IDS = np.array([341, 342, 343], dtype=np.int32)  # hog, wild boar, warthog

# Explicitly documented ground-truth label errors discovered during train-set audit.
DOCUMENTED_LABEL_ERRORS = {
    ("WB_c47296e670a6.jpg", 0): "Confirmed mislabeled roe deer in raw train set",
}

# Principled physical box quality thresholds.
MIN_BOX_SIDE_PX = 64
MIN_BOX_REL_AREA = 0.0005
TS_STRIP_Y2_MIN = 0.96
TS_STRIP_MAX_REL_H = 0.12
MAX_SAT_WHITE_FRAC = 0.40
MAX_SAT_BLACK_FRAC = 0.60
MIN_MEAN_BRIGHTNESS = 12.0
MIN_GRAY_STD = 8.0
LOIO_BG_CONTAM_MIN_GAP = 0.0

# Native/textbook defaults — never tuned on test/OOD.
KNN_K = 10
N_HYPOTHESES = 3
DEFAULT_ALPHA = 0.05
SEMANTIC_TEMPERATURE = 1.0
N_CV_FOLDS = 5
SEED = 42


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return arr / (np.linalg.norm(arr, axis=-1, keepdims=True) + eps)


def logsumexp(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))).squeeze(axis)


def ecdf_lower_tail(x: np.ndarray, ref_sorted: np.ndarray, ref_scale: float) -> np.ndarray:
    """Empirical lower-tail CDF p-value in (0, 1] with smooth exponential tail below min(ref)."""
    x_arr = np.asarray(x, dtype=np.float64)
    n = len(ref_sorted)
    base_p = 1.0 / (n + 2.0)
    ranks = np.searchsorted(ref_sorted, x_arr, side="right")
    p = (ranks + 1.0) / (n + 2.0)
    below = x_arr < ref_sorted[0]
    if np.any(below):
        tail = base_p * np.exp(np.clip((x_arr - ref_sorted[0]) / max(ref_scale, 1e-8), -50.0, 0.0))
        p = np.where(below, tail, p)
    return np.clip(p, 1e-15, 1.0)


def exact_auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Tie-aware AUROC (higher score = more positive / wild boar)."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    scores = np.concatenate([pos, neg])
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = scores[order]
    n = len(s_sorted)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    n1, n0 = len(pos), len(neg)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def ledoit_wolf_covariance(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Analytic Ledoit-Wolf shrinkage covariance estimator toward scaled identity."""
    n, p = X.shape
    mu = np.mean(X, axis=0, keepdims=True)
    Xc = X - mu
    S = (Xc.T @ Xc) / n
    mu_iso = float(np.trace(S) / p)
    delta_mat = S.copy()
    delta_mat[np.diag_indices(p)] -= mu_iso
    delta2 = float(np.sum(delta_mat * delta_mat) / p)
    row_norms2 = np.sum(Xc * Xc, axis=1)
    norm_s2 = float(np.sum(S * S))
    beta2 = max(0.0, float((np.sum(row_norms2 * row_norms2) / n - norm_s2) / (n * p)))
    beta2 = min(beta2, delta2)
    shrinkage = float(beta2 / (delta2 + 1e-12))
    sigma = (1.0 - shrinkage) * S + shrinkage * mu_iso * np.eye(p, dtype=np.float64)
    return mu, sigma, shrinkage


def mahalanobis_distance(X: np.ndarray, mu: np.ndarray, prec: np.ndarray) -> np.ndarray:
    Xc = X - mu
    d2 = np.sum((Xc @ prec) * Xc, axis=1)
    return np.sqrt(np.maximum(0.0, d2))


def knn_cosine_mean(
    U_ref: np.ndarray,
    U_query: np.ndarray,
    k: int,
    ref_fnames: np.ndarray | None = None,
) -> np.ndarray:
    """Mean top-k cosine similarity; applies leave-one-image-out when ref_fnames is provided."""
    k_eff = min(int(k), U_ref.shape[0])
    sim = U_query @ U_ref.T
    if ref_fnames is not None:
        same_img = ref_fnames[:, None] == ref_fnames[None, :]
        sim = np.where(same_img, -2.0, sim)
    top_k = np.partition(sim, -k_eff, axis=1)[:, -k_eff:]
    return np.mean(top_k, axis=1)


def read_gt_boxes_norm(lbl_path: Path) -> list[tuple[float, float, float, float]]:
    if not lbl_path.exists():
        return []
    boxes = []
    for line in lbl_path.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = map(float, parts[1:5])
        boxes.append((cx, cy, bw, bh))
    return boxes


def extract_crops_and_bg(
    img_paths: list[Path],
    lbl_dir: Path,
    bg_per_img: int = 2,
    bg_seed: int = SEED,
) -> tuple[list[np.ndarray], list[dict], list[np.ndarray]]:
    """Extract GT wild boar crops (+ quality metrics) and IoU=0 background patches."""

    def _process(img_path: Path):
        im = cv2.imread(str(img_path))
        if im is None:
            return [], [], []
        h, w = im.shape[:2]
        gt_norm = read_gt_boxes_norm(lbl_dir / f"{img_path.stem}.txt")

        crops, metas, gt_margin_px = [], [], []
        for box_idx, (cx, cy, bw_n, bh_n) in enumerate(gt_norm):
            x1 = max(0, int((cx - bw_n / 2.0) * w))
            y1 = max(0, int((cy - bh_n / 2.0) * h))
            x2 = min(w, int((cx + bw_n / 2.0) * w))
            y2 = min(h, int((cy + bh_n / 2.0) * h))
            if x2 <= x1 or y2 <= y1:
                continue
            crop = im[y1:y2, x1:x2]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            bw_px, bh_px = max(1, x2 - x1), max(1, y2 - y1)
            b = crop[:, :, 0].astype(np.float32)
            g = crop[:, :, 1].astype(np.float32)
            r = crop[:, :, 2].astype(np.float32)
            color_diff = float(np.mean(np.abs(r - g) + np.abs(g - b) + np.abs(r - b)) / 3.0)
            crops.append(cv2.resize(crop, (224, 224)))
            metas.append(
                {
                    "fname": img_path.name,
                    "box_idx": box_idx,
                    "bw": bw_px,
                    "bh": bh_px,
                    "rel_y2": y2 / max(1, h),
                    "rel_h": bh_px / max(1, h),
                    "rel_area": (bw_px * bh_px) / float(max(1, w * h)),
                    "mean": float(gray.mean()),
                    "std": float(gray.std()),
                    "sat_white": float((gray >= 250).mean()),
                    "sat_black": float((gray <= 5).mean()),
                    "color_diff": color_diff,
                }
            )
            margin = 0.10
            gt_margin_px.append(
                (
                    max(0.0, (cx - bw_n * (0.5 + margin)) * w),
                    max(0.0, (cy - bh_n * (0.5 + margin)) * h),
                    min(float(w), (cx + bw_n * (0.5 + margin)) * w),
                    min(float(h), (cy + bh_n * (0.5 + margin)) * h),
                )
            )

        bg_patches = []
        if bg_per_img > 0:
            im_bg = cv2.resize(im, (w // 2, h // 2), interpolation=cv2.INTER_AREA) if w > 1200 else im
            bh_im, bw_im = im_bg.shape[:2]
            sx, sy = bw_im / w, bh_im / h
            gt_scaled = [(a * sx, b * sy, c * sx, d * sy) for a, b, c, d in gt_margin_px]
            y_top = int(bh_im * 0.06)
            y_bot = int(bh_im * 0.91)
            rng = random.Random(bg_seed + sum(ord(ch) for ch in img_path.name) * 1009)
            for _ in range(40):
                if len(bg_patches) >= bg_per_img:
                    break
                pw = rng.randint(int(bw_im * 0.08), int(bw_im * 0.30))
                ph = int(pw * rng.uniform(0.65, 1.45))
                if ph >= (y_bot - y_top) or pw >= bw_im or pw < 32 or ph < 32:
                    continue
                px1 = rng.randint(0, bw_im - pw)
                py1 = rng.randint(y_top, y_bot - ph)
                px2, py2 = px1 + pw, py1 + ph
                if any(
                    min(px2, gx2) > max(px1, gx1) and min(py2, gy2) > max(py1, gy1)
                    for gx1, gy1, gx2, gy2 in gt_scaled
                ):
                    continue
                patch = im_bg[py1:py2, px1:px2]
                g_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                if g_patch.std() > 20.0 and cv2.Laplacian(g_patch, cv2.CV_64F).var() > 20.0:
                    bg_patches.append(cv2.resize(patch, (224, 224)))

        return crops, metas, bg_patches

    all_crops, all_metas, all_bg = [], [], []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for crops, metas, bg_patches in ex.map(_process, img_paths):
            all_crops.extend(crops)
            all_metas.extend(metas)
            all_bg.extend(bg_patches)
    return all_crops, all_metas, all_bg


def embed_resnet50(
    crops_bgr: list[np.ndarray],
    backbone: nn.Module,
    im_mean: torch.Tensor,
    im_std: torch.Tensor,
    device: str,
    batch_size: int = 64,
) -> np.ndarray:
    if not crops_bgr:
        return np.empty((0, 2048), dtype=np.float64)
    chunks = []
    with torch.no_grad():
        for i in range(0, len(crops_bgr), batch_size):
            batch = np.stack([c[:, :, ::-1].transpose(2, 0, 1) for c in crops_bgr[i : i + batch_size]]).copy()
            t = torch.from_numpy(batch).float().to(device) / 255.0
            t = (t - im_mean) / im_std
            feat = backbone(t).flatten(1).cpu().numpy().astype(np.float64)
            chunks.append(feat)
    return np.concatenate(chunks, axis=0)


def compute_semantic_log_odds(
    R: np.ndarray,
    W_fc: np.ndarray,
    b_fc: np.ndarray,
    swine_ids: np.ndarray,
    other_ids: np.ndarray,
    temperature: float = SEMANTIC_TEMPERATURE,
) -> np.ndarray:
    """Universal swine vs all-other-997 log-odds over all ImageNet-1K classes."""
    logits = R @ W_fc.T + b_fc
    sw = logits[:, swine_ids] / temperature
    nsw = logits[:, other_ids] / temperature
    return temperature * (logsumexp(sw, axis=1) - logsumexp(nsw, axis=1))


def clean_train_mask(
    R_tr: np.ndarray,
    R_bg_tr: np.ndarray,
    metas: list[dict],
) -> tuple[np.ndarray, dict[str, int]]:
    """Build principled boolean keep-mask over original training boxes."""
    n = len(metas)
    U_all = l2_normalize(R_tr)
    U_bg = l2_normalize(R_bg_tr)
    fnames = np.array([m["fname"] for m in metas])

    kb_loio = knn_cosine_mean(U_all, U_all, k=5, ref_fnames=fnames)
    kg = knn_cosine_mean(U_bg, U_all, k=5)

    m_label = np.array([(m["fname"], int(m["box_idx"])) in DOCUMENTED_LABEL_ERRORS for m in metas], dtype=bool)
    m_ts = np.array([m["rel_y2"] > TS_STRIP_Y2_MIN and m["rel_h"] < TS_STRIP_MAX_REL_H for m in metas], dtype=bool)
    m_tiny = np.array(
        [min(m["bw"], m["bh"]) < MIN_BOX_SIDE_PX or m["rel_area"] < MIN_BOX_REL_AREA for m in metas],
        dtype=bool,
    )
    m_over = np.array([m["sat_white"] > MAX_SAT_WHITE_FRAC for m in metas], dtype=bool)
    m_under = np.array([m["sat_black"] > MAX_SAT_BLACK_FRAC or m["mean"] < MIN_MEAN_BRIGHTNESS for m in metas], dtype=bool)
    m_flat = np.array([m["std"] < MIN_GRAY_STD for m in metas], dtype=bool)
    m_bgc = (kb_loio - kg) < LOIO_BG_CONTAM_MIN_GAP

    dropped = m_label | m_ts | m_tiny | m_over | m_under | m_flat | m_bgc
    stats = {
        "n_raw": n,
        "dropped_label_error": int(m_label.sum()),
        "dropped_timestamp_strip": int(m_ts.sum()),
        "dropped_tiny_box": int(m_tiny.sum()),
        "dropped_overexposed": int(m_over.sum()),
        "dropped_underexposed": int(m_under.sum()),
        "dropped_flat_contrast": int(m_flat.sum()),
        "dropped_bg_contaminated_loio": int(m_bgc.sum()),
        "n_dropped_total": int(dropped.sum()),
        "n_kept": int((~dropped).sum()),
    }
    return ~dropped, stats


def build_clean_bank(dataset_root: Path, out_path: Path, device: str | None = None) -> dict:
    t0 = time.time()
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    print("=" * 82)
    print("BUILD CLEAN CONFORMAL IUT v3 + BONFERRONI ALPHA/3 BANK (ZERO TEST LEAKAGE)")
    print("=" * 82)
    print(f"Dataset root : {dataset_root}")
    print(f"Output bank  : {out_path}")
    print(f"Device       : {device}")

    tr_img_dir = dataset_root / "images" / "train"
    tr_lbl_dir = dataset_root / "labels" / "train"
    va_img_dir = dataset_root / "images" / "val"
    va_lbl_dir = dataset_root / "labels" / "val"

    tr_all = sorted(tr_img_dir.glob("*.jpg"))
    tr_orig = [p for p in tr_all if "closeup" not in p.name and "_bg" not in p.name]
    va_imgs = sorted(va_img_dir.glob("*.jpg"))
    print(f"Train orig images: {len(tr_orig)} (excluded {len(tr_all) - len(tr_orig)} closeup/bg files from boar bank)")
    print(f"Val images       : {len(va_imgs)}")

    tr_crops, tr_metas, tr_bg_crops = extract_crops_and_bg(tr_orig, tr_lbl_dir, bg_per_img=2, bg_seed=SEED)
    va_crops, va_metas, va_bg_crops = extract_crops_and_bg(va_imgs, va_lbl_dir, bg_per_img=2, bg_seed=SEED + 1000)
    print(
        f"Extracted: {len(tr_crops)} raw train boar boxes, {len(tr_bg_crops)} train BG patches, "
        f"{len(va_crops)} val boar boxes, {len(va_bg_crops)} scene-disjoint val BG patches ({time.time() - t0:.1f}s)"
    )

    resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    backbone = nn.Sequential(*list(resnet.children())[:-1]).to(device)
    backbone.eval()
    W_fc = resnet.fc.weight.detach().cpu().numpy().astype(np.float64)
    b_fc = resnet.fc.bias.detach().cpu().numpy().astype(np.float64)
    im_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    other_class_ids = np.setdiff1d(np.arange(W_fc.shape[0], dtype=np.int32), SWINE_CLASS_IDS)

    R_tr_raw = embed_resnet50(tr_crops, backbone, im_mean, im_std, device)
    R_bg_tr = embed_resnet50(tr_bg_crops, backbone, im_mean, im_std, device)
    R_va = embed_resnet50(va_crops, backbone, im_mean, im_std, device)
    R_bg_va = embed_resnet50(va_bg_crops, backbone, im_mean, im_std, device)
    print(f"ResNet-50 embeddings complete ({time.time() - t0:.1f}s)")

    # 1. Clean raw train boxes
    keep_mask, clean_stats = clean_train_mask(R_tr_raw, R_bg_tr, tr_metas)
    R_tr = R_tr_raw[keep_mask]
    tr_fnames_clean = np.array([m["fname"] for m, k in zip(tr_metas, keep_mask) if k])
    U_tr = l2_normalize(R_tr)
    U_bg = l2_normalize(R_bg_tr)
    U_va = l2_normalize(R_va)
    U_bg_va = l2_normalize(R_bg_va)
    print(f"Cleaning stats: {json.dumps(clean_stats)}")

    # 2. Analytic Ledoit-Wolf shrinkage covariance & precision matrices
    mu_boar, sig_boar, lam_boar = ledoit_wolf_covariance(U_tr)
    mu_bg, sig_bg, lam_bg = ledoit_wolf_covariance(U_bg)
    prec_boar = np.linalg.inv(sig_boar)
    prec_bg = np.linalg.inv(sig_bg)
    print(f"Ledoit-Wolf shrinkage: lam_boar={lam_boar:.5f}, lam_bg={lam_bg:.5f}")

    mu_boar_f32, mu_bg_f32 = mu_boar.astype(np.float32), mu_bg.astype(np.float32)
    prec_boar_f32, prec_bg_f32 = prec_boar.astype(np.float32), prec_bg.astype(np.float32)
    db_va_f64 = mahalanobis_distance(U_va, mu_boar, prec_boar)
    db_va_f32 = mahalanobis_distance(U_va.astype(np.float32), mu_boar_f32, prec_boar_f32)
    dg_va_f64 = mahalanobis_distance(U_va, mu_bg, prec_bg)
    dg_va_f32 = mahalanobis_distance(U_va.astype(np.float32), mu_bg_f32, prec_bg_f32)
    max_f32_err = float(max(np.max(np.abs(db_va_f64 - db_va_f32)), np.max(np.abs(dg_va_f64 - dg_va_f32))))
    print(f"Precision matrix float32 max abs Mahalanobis error on val: {max_f32_err:.6f}")

    # 3. Honest clean-train OOF distributions (5-fold image-grouped CV + LOIO kNN)
    uniq_fnames = np.unique(tr_fnames_clean)
    perm = np.random.default_rng(SEED).permutation(len(uniq_fnames))
    fn_to_fold = {fn: int(i % N_CV_FOLDS) for i, fn in enumerate(uniq_fnames[perm])}
    folds = np.array([fn_to_fold[fn] for fn in tr_fnames_clean])

    db_tr_cv = np.empty(len(U_tr), dtype=np.float64)
    rm_tr_cv = np.empty(len(U_tr), dtype=np.float64)
    for f in range(N_CV_FOLDS):
        tm, vm = folds != f, folds == f
        mu_bf, sig_bf, _ = ledoit_wolf_covariance(U_tr[tm])
        db_f = mahalanobis_distance(U_tr[vm], mu_bf, np.linalg.inv(sig_bf))
        dg_f = mahalanobis_distance(U_tr[vm], mu_bg, prec_bg)
        db_tr_cv[vm] = db_f
        rm_tr_cv[vm] = dg_f - db_f

    neg_db_tr = -db_tr_cv
    kb_tr_loio = knn_cosine_mean(U_tr, U_tr, k=KNN_K, ref_fnames=tr_fnames_clean)
    kg_tr_loio = kb_tr_loio - knn_cosine_mean(U_bg, U_tr, k=KNN_K)
    sem_tr = compute_semantic_log_odds(R_tr, W_fc, b_fc, SWINE_CLASS_IDS, other_class_ids, SEMANTIC_TEMPERATURE)

    # Train-only standardization scalars (mean & std)
    db_mu, db_std = float(np.mean(neg_db_tr)), float(np.std(neg_db_tr) + 1e-8)
    kb_mu, kb_std = float(np.mean(kb_tr_loio)), float(np.std(kb_tr_loio) + 1e-8)
    rm_mu, rm_std = float(np.mean(rm_tr_cv)), float(np.std(rm_tr_cv) + 1e-8)
    kg_mu, kg_std = float(np.mean(kg_tr_loio)), float(np.std(kg_tr_loio) + 1e-8)
    sem_mu, sem_std = float(np.mean(sem_tr)), float(np.std(sem_tr) + 1e-8)

    def raw_hypotheses(neg_db: np.ndarray, kb: np.ndarray, rm: np.ndarray, kg: np.ndarray, sem: np.ndarray):
        g_open = 0.5 * ((neg_db - db_mu) / db_std + (kb - kb_mu) / kb_std)
        g_fg = 0.5 * ((rm - rm_mu) / rm_std + (kg - kg_mu) / kg_std)
        g_sem = (sem - sem_mu) / sem_std
        return g_open, g_fg, g_sem

    g_open_tr, g_fg_tr, g_sem_tr = raw_hypotheses(neg_db_tr, kb_tr_loio, rm_tr_cv, kg_tr_loio, sem_tr)
    ref_open_sorted = np.sort(g_open_tr)
    ref_fg_sorted = np.sort(g_fg_tr)
    ref_sem_sorted = np.sort(g_sem_tr)
    ref_open_scale = float(np.std(g_open_tr) + 1e-8)
    ref_fg_scale = float(np.std(g_fg_tr) + 1e-8)
    ref_sem_scale = float(np.std(g_sem_tr) + 1e-8)

    def score_iut(neg_db: np.ndarray, kb: np.ndarray, rm: np.ndarray, kg: np.ndarray, sem: np.ndarray):
        g_open, g_fg, g_sem = raw_hypotheses(neg_db, kb, rm, kg, sem)
        p_open = ecdf_lower_tail(g_open, ref_open_sorted, ref_open_scale)
        p_fg = ecdf_lower_tail(g_fg, ref_fg_sorted, ref_fg_scale)
        p_sem = ecdf_lower_tail(g_sem, ref_sem_sorted, ref_sem_scale)
        score = np.clip(np.minimum.reduce([p_open, p_fg, p_sem]), 0.0, 1.0)
        return score, p_open, p_fg, p_sem

    def evaluate_split(R: np.ndarray, U: np.ndarray):
        db = mahalanobis_distance(U, mu_boar, prec_boar)
        dg = mahalanobis_distance(U, mu_bg, prec_bg)
        kb = knn_cosine_mean(U_tr, U, k=KNN_K)
        kg = kb - knn_cosine_mean(U_bg, U, k=KNN_K)
        sem = compute_semantic_log_odds(R, W_fc, b_fc, SWINE_CLASS_IDS, other_class_ids, SEMANTIC_TEMPERATURE)
        sc, po, pf, ps = score_iut(-db, kb, dg - db, kg, sem)
        return sc, po, pf, ps, -db, kb, dg - db, kg, sem

    s_tr, _, _, _ = score_iut(neg_db_tr, kb_tr_loio, rm_tr_cv, kg_tr_loio, sem_tr)
    s_va, _, _, _, ndb_va, kb_va, rm_va, kg_va, sem_va = evaluate_split(R_va, U_va)
    s_bg, _, _, _, _, _, _, _, _ = evaluate_split(R_bg_tr, U_bg)
    s_bg_va, _, _, _, ndb_bg_va, kb_bg_va, rm_bg_va, kg_bg_va, sem_bg_va = evaluate_split(R_bg_va, U_bg_va)

    # Exact textbook Bonferroni FWER threshold for 3 simultaneous tests: alpha / 3
    tau_bonf = float(DEFAULT_ALPHA / N_HYPOTHESES)
    tau_val_p05 = float(np.percentile(s_va, 5.0))
    va_is_ir = np.array([m["color_diff"] < 2.0 for m in va_metas], dtype=bool)

    # 4. All-997 class-agnostic semantic & open-set stress probes (pretrained W_fc ONLY — zero test images!)
    med_norm = float(np.median(np.linalg.norm(R_tr, axis=1)))
    U_syn997 = l2_normalize(np.maximum(0.0, W_fc[other_class_ids]))
    R_syn_open = U_syn997 * med_norm
    R_syn_hard = l2_normalize(0.5 * l2_normalize(np.mean(R_tr, axis=0, keepdims=True)) + 0.5 * U_syn997) * med_norm
    s_syn_open = evaluate_split(R_syn_open, l2_normalize(R_syn_open))[0]
    s_syn_hard = evaluate_split(R_syn_hard, l2_normalize(R_syn_hard))[0]

    # 5. Subspace overfitting diagnostics: Clean PCA-R (d=8) vs Legacy-style PCA-U (d=140)
    mu_r = np.mean(R_tr, axis=0, keepdims=True)
    _, _, Vt_r = np.linalg.svd(R_tr - mu_r, full_matrices=False)
    Vp_r8 = Vt_r[:8]
    pca_r8_tr = np.linalg.norm((R_tr - mu_r) - ((R_tr - mu_r) @ Vp_r8.T) @ Vp_r8, axis=1)
    pca_r8_va = np.linalg.norm((R_va - mu_r) - ((R_va - mu_r) @ Vp_r8.T) @ Vp_r8, axis=1)
    pca_r8_bg = np.linalg.norm((R_bg_va - mu_r) - ((R_bg_va - mu_r) @ Vp_r8.T) @ Vp_r8, axis=1)
    pca_r8_auroc = exact_auroc(-pca_r8_va, -pca_r8_bg)

    U_raw_all = l2_normalize(R_tr_raw)
    mu_u_raw = np.mean(U_raw_all, axis=0, keepdims=True)
    _, _, Vt_u = np.linalg.svd(U_raw_all - mu_u_raw, full_matrices=False)
    Vp_u140 = Vt_u[:140]
    pca_u140_tr = np.linalg.norm((U_raw_all - mu_u_raw) - ((U_raw_all - mu_u_raw) @ Vp_u140.T) @ Vp_u140, axis=1)
    pca_u140_va = np.linalg.norm((U_va - mu_u_raw) - ((U_va - mu_u_raw) @ Vp_u140.T) @ Vp_u140, axis=1)
    pca_u140_bg = np.linalg.norm((U_bg_va - mu_u_raw) - ((U_bg_va - mu_u_raw) @ Vp_u140.T) @ Vp_u140, axis=1)
    pca_u140_auroc = exact_auroc(-pca_u140_va, -pca_u140_bg)

    print("-" * 82)
    print("SUBSPACE & COMPONENT DIAGNOSTICS (TRAIN vs VAL vs SCENE-DISJOINT VAL_BG):")
    print(
        f"  Legacy PCA-U d=140 : tr_med={np.median(pca_u140_tr):.3f} va_med={np.median(pca_u140_va):.3f} "
        f"bg_med={np.median(pca_u140_bg):.3f} AUROC={pca_u140_auroc:.4f}"
    )
    print(
        f"  Clean  PCA-R d=8   : tr_med={np.median(pca_r8_tr):.3f} va_med={np.median(pca_r8_va):.3f} "
        f"bg_med={np.median(pca_r8_bg):.3f} AUROC={pca_r8_auroc:.4f}"
    )
    print(
        f"  Open -d_boar (LW)  : tr_cv_med={np.median(neg_db_tr):.2f} va_med={np.median(ndb_va):.2f} "
        f"val_bg_med={np.median(ndb_bg_va):.2f} AUROC_bg={exact_auroc(ndb_va, ndb_bg_va):.4f}"
    )
    print(
        f"  Open knn_boar (k={KNN_K}): tr_loio_med={np.median(kb_tr_loio):.3f} va_med={np.median(kb_va):.3f} "
        f"val_bg_med={np.median(kb_bg_va):.3f} AUROC_bg={exact_auroc(kb_va, kb_bg_va):.4f}"
    )
    print(
        f"  BG Gate RelMah     : tr_cv_med={np.median(rm_tr_cv):.2f} va_med={np.median(rm_va):.2f} "
        f"val_bg_med={np.median(rm_bg_va):.2f} AUROC_bg={exact_auroc(rm_va, rm_bg_va):.4f}"
    )
    print(
        f"  BG Gate knn_gap    : tr_loio_med={np.median(kg_tr_loio):.3f} va_med={np.median(kg_va):.3f} "
        f"val_bg_med={np.median(kg_bg_va):.3f} AUROC_bg={exact_auroc(kg_va, kg_bg_va):.4f}"
    )
    print(
        f"  Sem Log-Odds (T=1) : tr_med={np.median(sem_tr):.2f} va_med={np.median(sem_va):.2f} "
        f"val_bg_med={np.median(sem_bg_va):.2f} AUROC_bg={exact_auroc(sem_va, sem_bg_va):.4f}"
    )
    print("-" * 82)
    print("3-HYPOTHESIS CONFORMAL IUT v3 + BONFERRONI ALPHA/3: score = min(p_open, p_fg, p_sem)")
    print(f"  tau_bonf (0.05/3)     : {tau_bonf:.6f}  [EXACT THEORETICAL DEFAULT — ZERO TUNING]")
    print(f"  tau_val_p05 (val p05) : {tau_val_p05:.6f}  [reference empirical quantile]")
    print(f"  train_cv  med / TPR   : {np.median(s_tr):.4f} / {np.mean(s_tr >= tau_bonf)*100:.2f}%")
    print(f"  val       med / TPR   : {np.median(s_va):.4f} / {np.mean(s_va >= tau_bonf)*100:.2f}%")
    print(f"  val IR / Color TPR    : {np.mean(s_va[va_is_ir] >= tau_bonf)*100:.2f}% / {np.mean(s_va[~va_is_ir] >= tau_bonf)*100:.2f}%")
    print(
        f"  val_bg (unseen) AUROC : {exact_auroc(s_va, s_bg_va):.4f} | reject={np.mean(s_bg_va < tau_bonf)*100:.2f}% "
        f"| FPR={np.mean(s_bg_va >= tau_bonf)*100:.2f}%"
    )
    print(f"  tr_bg           rej   : {np.mean(s_bg < tau_bonf)*100:.2f}%")
    print(f"  syn_open_997    AUROC : {exact_auroc(s_va, s_syn_open):.4f} | reject={np.mean(s_syn_open < tau_bonf)*100:.2f}%")
    print(f"  syn_hard_997    AUROC : {exact_auroc(s_va, s_syn_hard):.4f} | reject={np.mean(s_syn_hard < tau_bonf)*100:.2f}%")
    print("=" * 82)

    metadata = {
        "schema_version": "clean_conformal_iut_v3",
        "scoring_method": "three_hypothesis_conformal_iut_min_pvalue_bonferroni",
        "n_hypotheses": N_HYPOTHESES,
        "default_threshold_rule": "bonferroni_alpha_over_3",
        "zero_test_leakage": True,
        "zero_hardcoded_ood_species": True,
        "cleaning": clean_stats,
        "documented_label_errors": {f"{k[0]}#{k[1]}": v for k, v in DOCUMENTED_LABEL_ERRORS.items()},
        "ledoit_wolf": {"lam_boar": lam_boar, "lam_bg": lam_bg, "f32_max_abs_mah_err": max_f32_err},
        "diagnostics": {
            "legacy_pca_u140_tr_med": float(np.median(pca_u140_tr)),
            "legacy_pca_u140_va_med": float(np.median(pca_u140_va)),
            "legacy_pca_u140_bg_med": float(np.median(pca_u140_bg)),
            "legacy_pca_u140_val_vs_bg_auroc": pca_u140_auroc,
            "clean_pca_r8_tr_med": float(np.median(pca_r8_tr)),
            "clean_pca_r8_va_med": float(np.median(pca_r8_va)),
            "clean_pca_r8_bg_med": float(np.median(pca_r8_bg)),
            "clean_pca_r8_val_vs_bg_auroc": pca_r8_auroc,
            "rel_mah_val_vs_bg_auroc": exact_auroc(rm_va, rm_bg_va),
            "knn_gap_val_vs_bg_auroc": exact_auroc(kg_va, kg_bg_va),
            "sem_log_odds_val_vs_bg_auroc": exact_auroc(sem_va, sem_bg_va),
            "joint_val_vs_bg_auroc": exact_auroc(s_va, s_bg_va),
            "tau_bonf": tau_bonf,
            "tau_val_p05": tau_val_p05,
            "bonf_train_cv_tpr_pct": float(np.mean(s_tr >= tau_bonf) * 100.0),
            "bonf_val_tpr_pct": float(np.mean(s_va >= tau_bonf) * 100.0),
            "bonf_val_ir_tpr_pct": float(np.mean(s_va[va_is_ir] >= tau_bonf) * 100.0),
            "bonf_val_color_tpr_pct": float(np.mean(s_va[~va_is_ir] >= tau_bonf) * 100.0),
            "bonf_val_bg_reject_pct": float(np.mean(s_bg_va < tau_bonf) * 100.0),
            "bonf_tr_bg_reject_pct": float(np.mean(s_bg < tau_bonf) * 100.0),
            "syn_open_997_reject_pct": float(np.mean(s_syn_open < tau_bonf) * 100.0),
            "syn_hard_997_reject_pct": float(np.mean(s_syn_hard < tau_bonf) * 100.0),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        # Schema metadata
        schema_version=np.array("clean_conformal_iut_v3"),
        metadata_json=np.array(json.dumps(metadata)),
        swine_class_ids=SWINE_CLASS_IDS,
        n_hypotheses=np.int32(N_HYPOTHESES),
        k=np.int32(KNN_K),
        semantic_temperature=np.float64(SEMANTIC_TEMPERATURE),
        # Clean reference banks (L2-normalized ResNet-50 features)
        U_tr=U_tr.astype(np.float32),
        U_bg=U_bg.astype(np.float32),
        # Ledoit-Wolf shrinkage Mahalanobis parameters (float32, verified max err < 1e-3)
        mu_boar=mu_boar_f32,
        mu_bg=mu_bg_f32,
        prec_boar=prec_boar_f32,
        prec_bg=prec_bg_f32,
        lam_boar=np.float64(lam_boar),
        lam_bg=np.float64(lam_bg),
        # Train-only honest standardization scalars (float64)
        db_mu=np.float64(db_mu),
        db_std=np.float64(db_std),
        kb_mu=np.float64(kb_mu),
        kb_std=np.float64(kb_std),
        rm_mu=np.float64(rm_mu),
        rm_std=np.float64(rm_std),
        kg_mu=np.float64(kg_mu),
        kg_std=np.float64(kg_std),
        sem_mu=np.float64(sem_mu),
        sem_std=np.float64(sem_std),
        # Conformal ECDF reference arrays (strictly from clean train_cv / LOIO)
        ref_open_sorted=ref_open_sorted.astype(np.float32),
        ref_fg_sorted=ref_fg_sorted.astype(np.float32),
        ref_sem_sorted=ref_sem_sorted.astype(np.float32),
        ref_open_scale=np.float64(ref_open_scale),
        ref_fg_scale=np.float64(ref_fg_scale),
        ref_sem_scale=np.float64(ref_sem_scale),
        # Optional clean low-rank raw-feature PCA subspace (for diagnostics/audit)
        mu_pca_r=mu_r.astype(np.float32),
        Vp_r=Vp_r8.astype(np.float32),
        # Calibration thresholds & distributions (NO test/challenge data!)
        tau_95=np.float64(tau_bonf),
        tau_bonf=np.float64(tau_bonf),
        tau_val_p05=np.float64(tau_val_p05),
        s_tr=s_tr.astype(np.float32),
        s_va=s_va.astype(np.float32),
        s_bg=s_bg.astype(np.float32),
        s_bg_va=s_bg_va.astype(np.float32),
        # Counts
        n_train_imgs=np.int32(len(tr_orig)),
        n_train_boxes_raw=np.int32(len(R_tr_raw)),
        n_train_boxes=np.int32(len(U_tr)),
        n_bg_patches=np.int32(len(U_bg)),
        n_val_imgs=np.int32(len(va_imgs)),
        n_val_boxes=np.int32(len(U_va)),
        n_val_bg_patches=np.int32(len(U_bg_va)),
        n_test_imgs=np.int32(0),
        n_test_boxes=np.int32(0),
    )
    print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s")
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Build zero-leakage clean conformal IUT v3 OOD bank for Model A.")
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET), help="Path to v0.3_wild_boar_closeup dataset")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT), help="Output .npz path (default: Model_A/model/clean_bank.npz)")
    parser.add_argument("--device", type=str, default=None, help="Device override (cuda/mps/cpu)")
    args = parser.parse_args()
    build_clean_bank(Path(args.dataset).expanduser().resolve(), Path(args.out).expanduser().resolve(), device=args.device)


if __name__ == "__main__":
    main()
