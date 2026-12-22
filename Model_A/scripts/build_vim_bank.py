#!/usr/bin/env python3
"""
build_vim_bank.py
=================
Reproducible, zero-leakage builder for Model A's ViM (Virtual-logit Matching —
Wang et al., CVPR 2022) bank (`Model_A/model/vim_bank.npz`).

STRICT ZERO-LEAKAGE GUARANTEE:
- Reads ONLY `images/train`, `labels/train`, `images/val`, and `labels/val` from
  `/Users/muhammed/Desktop/v0.3_wild_boar_closeup` (reusing the exact same
  box-cleaning rules as `build_clean_bank.py`: 1,713 clean orig train boars,
  457 val boars, 1,810 train BG, 472 scene-disjoint val BG).
- NEVER reads `images/test`, `labels/test`, `/Users/muhammed/Desktop/test`,
  `benchmark_manifest.csv`, or any held-out OOD dataset.
- Does NOT modify `clean_bank.npz`, `knn_bank.npz`, or any raw dataset files.
- ZERO hardcoded OOD species lists, ZERO arbitrary hand-tuned weights.

MATHEMATICAL DESIGN (Wang et al., CVPR 2022):
  Given raw 2048-D ResNet-50 features `R` and linear head `(W_fc, b_fc)`:
  1. Exact pseudoinverse origin:
         u = -pinv(W_fc) @ b_fc   so that   W_fc @ (R - u) == R @ W_fc.T + b_fc
  2. Principal subspace `P` (`D x 2048`, orthonormal rows):
         top-D right singular vectors of `(R_tr - u)` via SVD (`D = 16`, chosen
         strictly on train/val/val_bg/syn_997 for lowest overfit gap & best
         bg/fp AUROC — see `diagnostics` in `metadata_json`).
  3. Residual norm:
         r(x) = ||(R - u) - ((R - u) @ P.T) @ P||_2
  4. Virtual logit scale `alpha` (Wang et al., CVPR 2022 Eq. 3, train-only):
         alpha = sum(max_{c in 0..999} l_c(x_i)) / sum(r(x_i))
         v_0(x) = alpha * r(x)
  5. Three standalone variants + one conformal hybrid (all inside `vim_bank.npz`):
     a) `vim` (Boar-Targeted ViM — primary standalone ViM):
          logit_vim(x) = logsumexp(l_boar) - logsumexp(concat(l_other, v_0))
          score(x)     = sigmoid(logit_vim(x))  in (0, 1)
          tau_95       = percentile(score(val), 5.0)
     b) `vim_react` (Boar-Targeted ViM + ReAct clipping, Sun et al. NeurIPS 2021):
          R_tilde = min(R, c),  c = percentile(R_tr, p=95)
          with its own `P_react`, `alpha_react`, `tau_95_react`.
          (Selected `p=95` strictly as best of `{85, 90, 95}` on val/val_bg/syn_997.)
     c) `vim_vanilla` (Standard ImageNet-1000 Wang et al. ViM ablation):
          score_vanilla(x) = logsumexp(l_all) - alpha * r(x)
          tau_95_vanilla   = percentile(score_vanilla(val), 5.0)
     d) `iut_vim` (Hybrid replacing Hypothesis 3 `s_sem` in `clean_conformal_iut_v3`
        with Boar-Targeted `logit_vim`, using exact 5-fold image-grouped CV on
        clean train for `ref_vim_sorted`, `vim_mu`, `vim_std`, and exact
        Bonferroni `alpha / 3 = 0.016667`):
          score_iut_vim = min(p_open, p_fg, p_vim)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import build_clean_bank as bcb  # reuse exact zero-leakage extraction & cleaning rules

DEFAULT_DATASET = bcb.DEFAULT_DATASET
DEFAULT_CLEAN_BANK = PROJECT_ROOT / "model" / "clean_bank.npz"
DEFAULT_OUT = PROJECT_ROOT / "model" / "vim_bank.npz"

SWINE_CLASS_IDS = bcb.SWINE_CLASS_IDS
VIM_SUBSPACE_DIM = 16
REACT_PERCENTILE = 95.0
VIM_TEMPERATURE = 1.0
N_CV_FOLDS = 5
SEED = 42


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def vim_residual(R: np.ndarray, origin: np.ndarray, P: np.ndarray) -> np.ndarray:
    X = R - origin[None, :]
    return np.linalg.norm(X - (X @ P.T) @ P, axis=1)


def boar_vim_logit(
    logits: np.ndarray,
    r: np.ndarray,
    alpha: float,
    swine_ids: np.ndarray,
    other_ids: np.ndarray,
    temperature: float = VIM_TEMPERATURE,
) -> np.ndarray:
    v0 = (alpha * r)[:, None] / temperature
    sw = logits[:, swine_ids] / temperature
    oth_ext = np.concatenate([logits[:, other_ids] / temperature, v0], axis=1)
    return temperature * (bcb.logsumexp(sw, axis=1) - bcb.logsumexp(oth_ext, axis=1))


def vanilla_vim_score(
    logits: np.ndarray,
    r: np.ndarray,
    alpha: float,
    temperature: float = VIM_TEMPERATURE,
) -> np.ndarray:
    return temperature * bcb.logsumexp(logits / temperature, axis=1) - alpha * r


def fit_subspace(R_fit: np.ndarray, origin: np.ndarray, dim: int) -> np.ndarray:
    _, _, Vt = np.linalg.svd(R_fit - origin[None, :], full_matrices=False)
    return Vt[:dim]


def compute_alpha_wang(logits_tr: np.ndarray, r_tr: np.ndarray) -> float:
    """Wang et al. (CVPR 2022) Eq. (3): alpha = sum(max_c l_c) / sum(r)."""
    return float(np.sum(np.max(logits_tr, axis=1)) / (np.sum(r_tr) + 1e-12))


def build_vim_bank(
    dataset_root: Path,
    clean_bank_path: Path,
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
    print("BUILD ZERO-LEAKAGE ViM BANK (WANG ET AL., CVPR 2022 — TRAIN + VAL + BG ONLY)")
    print("=" * 82)
    print(f"Dataset root : {dataset_root}")
    print(f"Clean bank   : {clean_bank_path}")
    print(f"Output bank  : {out_path}")
    print(f"Device       : {device}")

    tr_img_dir = dataset_root / "images" / "train"
    tr_lbl_dir = dataset_root / "labels" / "train"
    va_img_dir = dataset_root / "images" / "val"
    va_lbl_dir = dataset_root / "labels" / "val"

    tr_all = sorted(tr_img_dir.glob("*.jpg"))
    tr_orig = [p for p in tr_all if "closeup" not in p.name and "_bg" not in p.name]
    va_imgs = sorted(va_img_dir.glob("*.jpg"))

    tr_crops, tr_metas, tr_bg_crops = bcb.extract_crops_and_bg(tr_orig, tr_lbl_dir, bg_per_img=2, bg_seed=SEED)
    va_crops, va_metas, va_bg_crops = bcb.extract_crops_and_bg(va_imgs, va_lbl_dir, bg_per_img=2, bg_seed=SEED + 1000)
    print(
        f"Extracted: {len(tr_crops)} raw train boar boxes, {len(tr_bg_crops)} train BG, "
        f"{len(va_crops)} val boar, {len(va_bg_crops)} scene-disjoint val BG ({time.time() - t0:.1f}s)"
    )

    resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    backbone = nn.Sequential(*list(resnet.children())[:-1]).to(device)
    backbone.eval()
    W_fc = resnet.fc.weight.detach().cpu().numpy().astype(np.float64)
    b_fc = resnet.fc.bias.detach().cpu().numpy().astype(np.float64)
    im_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    other_ids = np.setdiff1d(np.arange(W_fc.shape[0], dtype=np.int32), SWINE_CLASS_IDS)

    R_tr_raw = bcb.embed_resnet50(tr_crops, backbone, im_mean, im_std, device)
    R_bg_tr = bcb.embed_resnet50(tr_bg_crops, backbone, im_mean, im_std, device)
    R_va = bcb.embed_resnet50(va_crops, backbone, im_mean, im_std, device)
    R_bg_va = bcb.embed_resnet50(va_bg_crops, backbone, im_mean, im_std, device)

    # Reuse exact clean_bank.npz filtering mask (1,811 -> 1,713)
    keep_mask, clean_stats = bcb.clean_train_mask(R_tr_raw, R_bg_tr, tr_metas)
    R_tr = R_tr_raw[keep_mask]
    tr_fnames_clean = np.array([m["fname"] for m, k in zip(tr_metas, keep_mask) if k])
    va_is_ir = np.array([m["color_diff"] < 2.0 for m in va_metas], dtype=bool)
    print(f"Cleaning stats: {json.dumps(clean_stats)}")

    # 1. Exact Wang et al. pseudoinverse origin: u = -pinv(W_fc) @ b_fc
    origin = -np.linalg.pinv(W_fc) @ b_fc
    l_va_direct = R_va @ W_fc.T + b_fc
    l_va_origin = (R_va - origin[None, :]) @ W_fc.T
    origin_err = float(np.max(np.abs(l_va_direct - l_va_origin)))
    print(f"Wang et al. origin identity ||W(x-u)-(Wx+b)||_inf = {origin_err:.2e}")

    # Synthetic all-997 class-agnostic OOD stress probes (zero test images!)
    med_norm = float(np.median(np.linalg.norm(R_tr, axis=1)))
    U_syn997 = bcb.l2_normalize(np.maximum(0.0, W_fc[other_ids]))
    R_syn_open = U_syn997 * med_norm
    R_syn_hard = bcb.l2_normalize(0.5 * bcb.l2_normalize(np.mean(R_tr, axis=0, keepdims=True)) + 0.5 * U_syn997) * med_norm

    # 2. Subspace dimension sweep diagnostics (D in {8,16,32,64,128,256})
    _, _, Vt_tr = np.linalg.svd(R_tr - origin[None, :], full_matrices=False)
    l_tr = R_tr @ W_fc.T + b_fc
    l_va = l_va_direct
    l_bg_tr = R_bg_tr @ W_fc.T + b_fc
    l_bg_va = R_bg_va @ W_fc.T + b_fc
    l_op = R_syn_open @ W_fc.T + b_fc
    l_hd = R_syn_hard @ W_fc.T + b_fc

    print("\nSubspace dimension ablation (Boar-Targeted ViM, exact Wang Eq.3 alpha):")
    dim_sweep = {}
    for d in [8, 16, 32, 64, 128, 256]:
        Pd = Vt_tr[:d]
        rt = vim_residual(R_tr, origin, Pd)
        rv = vim_residual(R_va, origin, Pd)
        rb = vim_residual(R_bg_va, origin, Pd)
        ad = compute_alpha_wang(l_tr, rt)
        sv = boar_vim_logit(l_va, rv, ad, SWINE_CLASS_IDS, other_ids, VIM_TEMPERATURE)
        sb = boar_vim_logit(l_bg_va, rb, ad, SWINE_CLASS_IDS, other_ids, VIM_TEMPERATURE)
        gap_pct = float((np.median(rv) - np.median(rt)) / (np.median(rt) + 1e-12) * 100.0)
        au = bcb.exact_auroc(sv, sb)
        fpr = float(np.mean(sb >= np.percentile(sv, 5.0)) * 100.0)
        dim_sweep[str(d)] = {"alpha": ad, "r_tr": float(np.median(rt)), "r_va": float(np.median(rv)), "gap_pct": gap_pct, "bg_auroc": au, "bg_fpr95": fpr}
        print(f"  D={d:3d}: r_tr={np.median(rt):5.2f} r_va={np.median(rv):5.2f} ({gap_pct:+5.1f}%) | alpha={ad:.4f} | val_bg AUROC={au:.4f} FPR95={fpr:5.1f}%")

    # 3. Primary standalone Boar-Targeted ViM (`vim`, D=16)
    P = Vt_tr[:VIM_SUBSPACE_DIM]
    r_tr = vim_residual(R_tr, origin, P)
    r_va = vim_residual(R_va, origin, P)
    r_bg_tr = vim_residual(R_bg_tr, origin, P)
    r_bg_va = vim_residual(R_bg_va, origin, P)
    r_op = vim_residual(R_syn_open, origin, P)
    r_hd = vim_residual(R_syn_hard, origin, P)
    alpha = compute_alpha_wang(l_tr, r_tr)

    # 5-fold image-grouped CV for honest train residuals & `iut_vim` conformal reference
    uniq_fnames = np.unique(tr_fnames_clean)
    perm = np.random.default_rng(SEED).permutation(len(uniq_fnames))
    fn_to_fold = {fn: int(i % N_CV_FOLDS) for i, fn in enumerate(uniq_fnames[perm])}
    folds = np.array([fn_to_fold[fn] for fn in tr_fnames_clean])
    r_tr_cv = np.empty(len(R_tr), dtype=np.float64)
    logit_vim_tr_cv = np.empty(len(R_tr), dtype=np.float64)
    for f in range(N_CV_FOLDS):
        tm, vm = folds != f, folds == f
        Pf = fit_subspace(R_tr[tm], origin, VIM_SUBSPACE_DIM)
        rt_f = vim_residual(R_tr[tm], origin, Pf)
        rv_f = vim_residual(R_tr[vm], origin, Pf)
        af = compute_alpha_wang(l_tr[tm], rt_f)
        r_tr_cv[vm] = rv_f
        logit_vim_tr_cv[vm] = boar_vim_logit(l_tr[vm], rv_f, af, SWINE_CLASS_IDS, other_ids, VIM_TEMPERATURE)

    lv_tr = logit_vim_tr_cv
    lv_va = boar_vim_logit(l_va, r_va, alpha, SWINE_CLASS_IDS, other_ids, VIM_TEMPERATURE)
    lv_bg_tr = boar_vim_logit(l_bg_tr, r_bg_tr, alpha, SWINE_CLASS_IDS, other_ids, VIM_TEMPERATURE)
    lv_bg_va = boar_vim_logit(l_bg_va, r_bg_va, alpha, SWINE_CLASS_IDS, other_ids, VIM_TEMPERATURE)
    lv_op = boar_vim_logit(l_op, r_op, alpha, SWINE_CLASS_IDS, other_ids, VIM_TEMPERATURE)
    lv_hd = boar_vim_logit(l_hd, r_hd, alpha, SWINE_CLASS_IDS, other_ids, VIM_TEMPERATURE)

    s_tr_vim = sigmoid(lv_tr / VIM_TEMPERATURE)
    s_va_vim = sigmoid(lv_va / VIM_TEMPERATURE)
    s_bg_vim = sigmoid(lv_bg_tr / VIM_TEMPERATURE)
    s_bg_va_vim = sigmoid(lv_bg_va / VIM_TEMPERATURE)
    s_op_vim = sigmoid(lv_op / VIM_TEMPERATURE)
    s_hd_vim = sigmoid(lv_hd / VIM_TEMPERATURE)
    tau_95_vim = float(np.percentile(s_va_vim, 5.0))

    # 4. Vanilla ImageNet-1000 ViM ablation (`vim_vanilla`, same origin/P/alpha)
    s_tr_van = vanilla_vim_score(l_tr, r_tr_cv, alpha, VIM_TEMPERATURE)
    s_va_van = vanilla_vim_score(l_va, r_va, alpha, VIM_TEMPERATURE)
    s_bg_van = vanilla_vim_score(l_bg_tr, r_bg_tr, alpha, VIM_TEMPERATURE)
    s_bg_va_van = vanilla_vim_score(l_bg_va, r_bg_va, alpha, VIM_TEMPERATURE)
    s_op_van = vanilla_vim_score(l_op, r_op, alpha, VIM_TEMPERATURE)
    s_hd_van = vanilla_vim_score(l_hd, r_hd, alpha, VIM_TEMPERATURE)
    tau_95_van = float(np.percentile(s_va_van, 5.0))

    # 5. Boar-Targeted ViM + ReAct (`vim_react`, Sun et al. NeurIPS 2021)
    #    Strict selection over p in {85, 90, 95} on val / val_bg / syn_997
    react_sweep = {}
    for p_clip in [85.0, 90.0, 95.0]:
        c_p = float(np.percentile(R_tr, p_clip))
        Tr_c, Va_c, Bgv_c, Op_c, Hd_c = [np.minimum(x, c_p) for x in (R_tr, R_va, R_bg_va, R_syn_open, R_syn_hard)]
        P_c = fit_subspace(Tr_c, origin, VIM_SUBSPACE_DIM)
        lc_tr, lc_va, lc_bgv, lc_op, lc_hd = [x @ W_fc.T + b_fc for x in (Tr_c, Va_c, Bgv_c, Op_c, Hd_c)]
        rc_tr = vim_residual(Tr_c, origin, P_c)
        rc_va, rc_bgv, rc_op, rc_hd = [vim_residual(x, origin, P_c) for x in (Va_c, Bgv_c, Op_c, Hd_c)]
        ac = compute_alpha_wang(lc_tr, rc_tr)
        svc = sigmoid(boar_vim_logit(lc_va, rc_va, ac, SWINE_CLASS_IDS, other_ids, VIM_TEMPERATURE) / VIM_TEMPERATURE)
        sbc = sigmoid(boar_vim_logit(lc_bgv, rc_bgv, ac, SWINE_CLASS_IDS, other_ids, VIM_TEMPERATURE) / VIM_TEMPERATURE)
        soc = sigmoid(boar_vim_logit(lc_op, rc_op, ac, SWINE_CLASS_IDS, other_ids, VIM_TEMPERATURE) / VIM_TEMPERATURE)
        shc = sigmoid(boar_vim_logit(lc_hd, rc_hd, ac, SWINE_CLASS_IDS, other_ids, VIM_TEMPERATURE) / VIM_TEMPERATURE)
        tc = float(np.percentile(svc, 5.0))
        react_sweep[str(int(p_clip))] = {
            "clip_c": c_p,
            "alpha": ac,
            "bg_auroc": bcb.exact_auroc(svc, sbc),
            "bg_rej_pct": float(np.mean(sbc < tc) * 100.0),
            "syn_open_rej_pct": float(np.mean(soc < tc) * 100.0),
            "syn_hard_rej_pct": float(np.mean(shc < tc) * 100.0),
        }
    print(f"\nReAct sweep (p in {{85, 90, 95}}, D={VIM_SUBSPACE_DIM}): {json.dumps(react_sweep)}")

    react_c = float(np.percentile(R_tr, REACT_PERCENTILE))
    R_tr_rc, R_va_rc, R_bg_tr_rc, R_bg_va_rc = [np.minimum(x, react_c) for x in (R_tr, R_va, R_bg_tr, R_bg_va)]
    R_op_rc, R_hd_rc = np.minimum(R_syn_open, react_c), np.minimum(R_syn_hard, react_c)
    P_react = fit_subspace(R_tr_rc, origin, VIM_SUBSPACE_DIM)
    l_tr_rc, l_va_rc, l_bg_tr_rc, l_bg_va_rc = [x @ W_fc.T + b_fc for x in (R_tr_rc, R_va_rc, R_bg_tr_rc, R_bg_va_rc)]
    l_op_rc, l_hd_rc = R_op_rc @ W_fc.T + b_fc, R_hd_rc @ W_fc.T + b_fc
    r_tr_rc = vim_residual(R_tr_rc, origin, P_react)
    alpha_react = compute_alpha_wang(l_tr_rc, r_tr_rc)
    r_tr_rc_cv = np.empty(len(R_tr_rc), dtype=np.float64)
    lv_tr_rc_cv = np.empty(len(R_tr_rc), dtype=np.float64)
    for f in range(N_CV_FOLDS):
        tm, vm = folds != f, folds == f
        Pf = fit_subspace(R_tr_rc[tm], origin, VIM_SUBSPACE_DIM)
        rt_f = vim_residual(R_tr_rc[tm], origin, Pf)
        rv_f = vim_residual(R_tr_rc[vm], origin, Pf)
        af = compute_alpha_wang(l_tr_rc[tm], rt_f)
        r_tr_rc_cv[vm] = rv_f
        lv_tr_rc_cv[vm] = boar_vim_logit(l_tr_rc[vm], rv_f, af, SWINE_CLASS_IDS, other_ids, VIM_TEMPERATURE)

    s_tr_react = sigmoid(lv_tr_rc_cv / VIM_TEMPERATURE)
    s_va_react = sigmoid(boar_vim_logit(l_va_rc, vim_residual(R_va_rc, origin, P_react), alpha_react, SWINE_CLASS_IDS, other_ids, VIM_TEMPERATURE) / VIM_TEMPERATURE)
    s_bg_react = sigmoid(boar_vim_logit(l_bg_tr_rc, vim_residual(R_bg_tr_rc, origin, P_react), alpha_react, SWINE_CLASS_IDS, other_ids, VIM_TEMPERATURE) / VIM_TEMPERATURE)
    s_bg_va_react = sigmoid(boar_vim_logit(l_bg_va_rc, vim_residual(R_bg_va_rc, origin, P_react), alpha_react, SWINE_CLASS_IDS, other_ids, VIM_TEMPERATURE) / VIM_TEMPERATURE)
    s_op_react = sigmoid(boar_vim_logit(l_op_rc, vim_residual(R_op_rc, origin, P_react), alpha_react, SWINE_CLASS_IDS, other_ids, VIM_TEMPERATURE) / VIM_TEMPERATURE)
    s_hd_react = sigmoid(boar_vim_logit(l_hd_rc, vim_residual(R_hd_rc, origin, P_react), alpha_react, SWINE_CLASS_IDS, other_ids, VIM_TEMPERATURE) / VIM_TEMPERATURE)
    tau_95_react = float(np.percentile(s_va_react, 5.0))

    # 6. IUT-ViM Hybrid: replace Hypothesis 3 `s_sem` in `clean_conformal_iut_v3` with `logit_vim`
    #    Reads ONLY `clean_bank.npz` (zero test leakage!).
    vim_mu = float(np.mean(lv_tr))
    vim_std = float(np.std(lv_tr) + 1e-8)
    g_vim_tr = (lv_tr - vim_mu) / vim_std
    ref_vim_sorted = np.sort(g_vim_tr)
    ref_vim_scale = float(np.std(g_vim_tr) + 1e-8)

    with np.load(str(clean_bank_path), allow_pickle=True) as cb:
        U_tr_c = cb["U_tr"].astype(np.float64)
        U_bg_c = cb["U_bg"].astype(np.float64)
        mu_b = cb["mu_boar"].astype(np.float64)
        mu_g = cb["mu_bg"].astype(np.float64)
        Pb = cb["prec_boar"].astype(np.float64)
        Pg = cb["prec_bg"].astype(np.float64)
        db_mu, db_std = float(cb["db_mu"]), float(cb["db_std"])
        kb_mu, kb_std = float(cb["kb_mu"]), float(cb["kb_std"])
        rm_mu, rm_std = float(cb["rm_mu"]), float(cb["rm_std"])
        kg_mu, kg_std = float(cb["kg_mu"]), float(cb["kg_std"])
        ref_open = cb["ref_open_sorted"].astype(np.float64)
        ref_fg = cb["ref_fg_sorted"].astype(np.float64)
        sc_open = float(cb["ref_open_scale"])
        sc_fg = float(cb["ref_fg_scale"])
        k_clean = int(cb["k"])

    def iut_open_fg_p(R_q: np.ndarray, ref_fn: np.ndarray | None = None):
        Uq = bcb.l2_normalize(R_q)
        db = bcb.mahalanobis_distance(Uq, mu_b, Pb)
        dg = bcb.mahalanobis_distance(Uq, mu_g, Pg)
        kb = bcb.knn_cosine_mean(U_tr_c, Uq, k=k_clean, ref_fnames=ref_fn)
        kg = kb - bcb.knn_cosine_mean(U_bg_c, Uq, k=k_clean)
        go = 0.5 * ((-db - db_mu) / db_std + (kb - kb_mu) / kb_std)
        gf = 0.5 * ((dg - db - rm_mu) / rm_std + (kg - kg_mu) / kg_std)
        return bcb.ecdf_lower_tail(go, ref_open, sc_open), bcb.ecdf_lower_tail(gf, ref_fg, sc_fg)

    # For honest train_cv p_open/p_fg in s_tr_iut_vim, use ref_open/ref_fg? Better: compute exact CV p_open & p_fg directly!
    # Recompute exact 5-fold CV d_boar & rel_mah matching clean_bank.npz
    db_tr_cv = np.empty(len(R_tr), dtype=np.float64)
    rm_tr_cv = np.empty(len(R_tr), dtype=np.float64)
    U_tr = bcb.l2_normalize(R_tr)
    for f in range(N_CV_FOLDS):
        tm, vm = folds != f, folds == f
        mbf, Sbf, _ = bcb.ledoit_wolf_covariance(U_tr[tm])
        dbf = bcb.mahalanobis_distance(U_tr[vm], mbf, np.linalg.inv(Sbf))
        dgf = bcb.mahalanobis_distance(U_tr[vm], mu_g, Pg)
        db_tr_cv[vm] = dbf
        rm_tr_cv[vm] = dgf - dbf
    kb_tr_loio = bcb.knn_cosine_mean(U_tr_c, U_tr_c, k=k_clean, ref_fnames=tr_fnames_clean)
    kg_tr_loio = kb_tr_loio - bcb.knn_cosine_mean(U_bg_c, U_tr_c, k=k_clean)
    po_tr = bcb.ecdf_lower_tail(0.5 * ((-db_tr_cv - db_mu) / db_std + (kb_tr_loio - kb_mu) / kb_std), ref_open, sc_open)
    pf_tr = bcb.ecdf_lower_tail(0.5 * ((rm_tr_cv - rm_mu) / rm_std + (kg_tr_loio - kg_mu) / kg_std), ref_fg, sc_fg)
    pv_tr = bcb.ecdf_lower_tail(g_vim_tr, ref_vim_sorted, ref_vim_scale)
    s_tr_iut_vim = np.minimum.reduce([po_tr, pf_tr, pv_tr])

    def eval_iut_vim(R_q: np.ndarray, lv_q: np.ndarray):
        po, pf = iut_open_fg_p(R_q)
        pv = bcb.ecdf_lower_tail((lv_q - vim_mu) / vim_std, ref_vim_sorted, ref_vim_scale)
        return np.minimum.reduce([po, pf, pv])

    s_va_iut_vim = eval_iut_vim(R_va, lv_va)
    s_bg_iut_vim = eval_iut_vim(R_bg_tr, lv_bg_tr)
    s_bg_va_iut_vim = eval_iut_vim(R_bg_va, lv_bg_va)
    s_op_iut_vim = eval_iut_vim(R_syn_open, lv_op)
    s_hd_iut_vim = eval_iut_vim(R_syn_hard, lv_hd)
    tau_bonf = float(0.05 / 3.0)

    print("\n" + "-" * 82)
    print("ZERO-LEAKAGE DIAGNOSTICS (TRAIN_CV / VAL / SCENE-DISJOINT VAL_BG / SYN_997):")
    print(f"  [1] vim (D={VIM_SUBSPACE_DIM}, alpha={alpha:.4f}, tau_95={tau_95_vim:.5f}):")
    print(f"      tr_cv TPR={np.mean(s_tr_vim>=tau_95_vim)*100:.2f}% | val TPR={np.mean(s_va_vim>=tau_95_vim)*100:.2f}% (IR {np.mean(s_va_vim[va_is_ir]>=tau_95_vim)*100:.1f}% / Col {np.mean(s_va_vim[~va_is_ir]>=tau_95_vim)*100:.1f}%)")
    print(f"      val_bg AUROC={bcb.exact_auroc(s_va_vim, s_bg_va_vim):.4f} rej={np.mean(s_bg_va_vim<tau_95_vim)*100:.2f}% | syn_open rej={np.mean(s_op_vim<tau_95_vim)*100:.1f}% | syn_hard rej={np.mean(s_hd_vim<tau_95_vim)*100:.1f}%")
    print(f"  [2] vim_react (p={int(REACT_PERCENTILE)}, c={react_c:.4f}, alpha={alpha_react:.4f}, tau_95={tau_95_react:.5f}):")
    print(f"      tr_cv TPR={np.mean(s_tr_react>=tau_95_react)*100:.2f}% | val TPR={np.mean(s_va_react>=tau_95_react)*100:.2f}%")
    print(f"      val_bg AUROC={bcb.exact_auroc(s_va_react, s_bg_va_react):.4f} rej={np.mean(s_bg_va_react<tau_95_react)*100:.2f}% | syn_open rej={np.mean(s_op_react<tau_95_react)*100:.1f}% | syn_hard rej={np.mean(s_hd_react<tau_95_react)*100:.1f}%")
    print(f"  [3] vim_vanilla (ablation, tau_95={tau_95_van:.4f}):")
    print(f"      val_bg AUROC={bcb.exact_auroc(s_va_van, s_bg_va_van):.4f} rej={np.mean(s_bg_va_van<tau_95_van)*100:.2f}% | syn_open rej={np.mean(s_op_van<tau_95_van)*100:.1f}% | syn_hard rej={np.mean(s_hd_van<tau_95_van)*100:.1f}%")
    print(f"  [4] iut_vim (Bonf alpha/3={tau_bonf:.6f}):")
    print(f"      tr_cv TPR={np.mean(s_tr_iut_vim>=tau_bonf)*100:.2f}% | val TPR={np.mean(s_va_iut_vim>=tau_bonf)*100:.2f}% (IR {np.mean(s_va_iut_vim[va_is_ir]>=tau_bonf)*100:.1f}% / Col {np.mean(s_va_iut_vim[~va_is_ir]>=tau_bonf)*100:.1f}%)")
    print(f"      val_bg AUROC={bcb.exact_auroc(s_va_iut_vim, s_bg_va_iut_vim):.4f} rej={np.mean(s_bg_va_iut_vim<tau_bonf)*100:.2f}% | syn_open rej={np.mean(s_op_iut_vim<tau_bonf)*100:.1f}% | syn_hard rej={np.mean(s_hd_iut_vim<tau_bonf)*100:.1f}%")
    print("=" * 82)

    metadata = {
        "schema_version": "vim_bank_v1",
        "paper": "ViM: Out-Of-Distribution with Virtual-logit Matching (Wang et al., CVPR 2022)",
        "zero_test_leakage": True,
        "zero_hardcoded_ood_species": True,
        "subspace_dim": VIM_SUBSPACE_DIM,
        "react_percentile": REACT_PERCENTILE,
        "origin_identity_max_err": origin_err,
        "cleaning": clean_stats,
        "dim_sweep": dim_sweep,
        "react_sweep": react_sweep,
        "diagnostics": {
            "vim_val_bg_auroc": bcb.exact_auroc(s_va_vim, s_bg_va_vim),
            "vim_val_bg_reject_pct": float(np.mean(s_bg_va_vim < tau_95_vim) * 100.0),
            "vim_syn_open_reject_pct": float(np.mean(s_op_vim < tau_95_vim) * 100.0),
            "vim_syn_hard_reject_pct": float(np.mean(s_hd_vim < tau_95_vim) * 100.0),
            "vim_react_val_bg_auroc": bcb.exact_auroc(s_va_react, s_bg_va_react),
            "vim_react_val_bg_reject_pct": float(np.mean(s_bg_va_react < tau_95_react) * 100.0),
            "vim_react_syn_open_reject_pct": float(np.mean(s_op_react < tau_95_react) * 100.0),
            "vim_react_syn_hard_reject_pct": float(np.mean(s_hd_react < tau_95_react) * 100.0),
            "vim_vanilla_val_bg_auroc": bcb.exact_auroc(s_va_van, s_bg_va_van),
            "vim_vanilla_syn_open_reject_pct": float(np.mean(s_op_van < tau_95_van) * 100.0),
            "vim_vanilla_syn_hard_reject_pct": float(np.mean(s_hd_van < tau_95_van) * 100.0),
            "iut_vim_train_cv_tpr_pct": float(np.mean(s_tr_iut_vim >= tau_bonf) * 100.0),
            "iut_vim_val_tpr_pct": float(np.mean(s_va_iut_vim >= tau_bonf) * 100.0),
            "iut_vim_val_bg_auroc": bcb.exact_auroc(s_va_iut_vim, s_bg_va_iut_vim),
            "iut_vim_val_bg_reject_pct": float(np.mean(s_bg_va_iut_vim < tau_bonf) * 100.0),
            "iut_vim_syn_open_reject_pct": float(np.mean(s_op_iut_vim < tau_bonf) * 100.0),
            "iut_vim_syn_hard_reject_pct": float(np.mean(s_hd_iut_vim < tau_bonf) * 100.0),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        # Metadata
        schema_version=np.array("vim_bank_v1"),
        metadata_json=np.array(json.dumps(metadata)),
        swine_class_ids=SWINE_CLASS_IDS,
        subspace_dim=np.int32(VIM_SUBSPACE_DIM),
        temperature=np.float64(VIM_TEMPERATURE),
        # Exact Wang et al. origin & primary Boar-Targeted ViM subspace
        origin=origin.astype(np.float32),
        P=P.astype(np.float32),
        alpha=np.float64(alpha),
        tau_95=np.float64(tau_95_vim),
        s_tr=s_tr_vim.astype(np.float32),
        s_va=s_va_vim.astype(np.float32),
        s_bg=s_bg_vim.astype(np.float32),
        s_bg_va=s_bg_va_vim.astype(np.float32),
        # ReAct variant (Sun et al., NeurIPS 2021)
        react_percentile=np.float64(REACT_PERCENTILE),
        react_clip_c=np.float64(react_c),
        P_react=P_react.astype(np.float32),
        alpha_react=np.float64(alpha_react),
        tau_95_react=np.float64(tau_95_react),
        s_tr_react=s_tr_react.astype(np.float32),
        s_va_react=s_va_react.astype(np.float32),
        s_bg_react=s_bg_react.astype(np.float32),
        s_bg_va_react=s_bg_va_react.astype(np.float32),
        # Vanilla ImageNet-1000 ViM ablation
        tau_95_vanilla=np.float64(tau_95_van),
        s_tr_vanilla=s_tr_van.astype(np.float32),
        s_va_vanilla=s_va_van.astype(np.float32),
        s_bg_vanilla=s_bg_van.astype(np.float32),
        s_bg_va_vanilla=s_bg_va_van.astype(np.float32),
        # IUT-ViM hybrid parameters (combines with clean_bank.npz)
        vim_mu=np.float64(vim_mu),
        vim_std=np.float64(vim_std),
        ref_vim_sorted=ref_vim_sorted.astype(np.float32),
        ref_vim_scale=np.float64(ref_vim_scale),
        tau_bonf_iut_vim=np.float64(tau_bonf),
        s_tr_iut_vim=s_tr_iut_vim.astype(np.float32),
        s_va_iut_vim=s_va_iut_vim.astype(np.float32),
        s_bg_iut_vim=s_bg_iut_vim.astype(np.float32),
        s_bg_va_iut_vim=s_bg_va_iut_vim.astype(np.float32),
        # Counts (no test data!)
        n_train_imgs=np.int32(len(tr_orig)),
        n_train_boxes_raw=np.int32(len(R_tr_raw)),
        n_train_boxes=np.int32(len(R_tr)),
        n_bg_patches=np.int32(len(R_bg_tr)),
        n_val_imgs=np.int32(len(va_imgs)),
        n_val_boxes=np.int32(len(R_va)),
        n_val_bg_patches=np.int32(len(R_bg_va)),
        n_test_imgs=np.int32(0),
        n_test_boxes=np.int32(0),
    )
    print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.3f} MB) in {time.time() - t0:.1f}s")
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Build zero-leakage ViM bank for Model A.")
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET))
    parser.add_argument("--clean-bank", type=str, default=str(DEFAULT_CLEAN_BANK))
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    build_vim_bank(
        Path(args.dataset).expanduser().resolve(),
        Path(args.clean_bank).expanduser().resolve(),
        Path(args.out).expanduser().resolve(),
        device=args.device,
    )


if __name__ == "__main__":
    main()
