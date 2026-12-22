#!/usr/bin/env python3
"""
Reproducible Side-by-Side Evaluation Script for Model A.

Follows the exact benchmark protocol in Model_A/results/TEST_COMPARISON.md:
  1. 300-image ID test set (/Users/muhammed/Desktop/v0.3_wild_boar_closeup/images/test, 443 GT boxes)
  2. 378-image mixed test set (/Users/muhammed/Desktop/test, 130 GT wild_boar boxes)
  3. 100-image negative challenge (Model_A/model/benchmark_manifest.csv -> /Users/muhammed/Desktop/test)
  4. Per-crop OOD filter scoring latency (ms/crop)

Compares:
  - Raw YOLOv8n (no OOD filter)
  - Legacy v0.4 KNN (Model_A/model/knn_bank.npz, exact legacy scoring formula)
  - New Clean Principled Model A (Model_A/model/clean_bank.npz, via ood_scoring / detector)

YOLO proposals (conf=0.001) and frozen ResNet-50 embeddings are extracted ONCE per image
for strict apples-to-apples comparison across all methods.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_ID_IMAGES = Path("/Users/muhammed/Desktop/v0.3_wild_boar_closeup/images/test")
DEFAULT_ID_LABELS = Path("/Users/muhammed/Desktop/v0.3_wild_boar_closeup/labels/test")
DEFAULT_MIXED_IMAGES = Path("/Users/muhammed/Desktop/test")
DEFAULT_MANIFEST = PROJECT_ROOT / "model" / "benchmark_manifest.csv"
DEFAULT_YOLO_MODEL = PROJECT_ROOT / "model" / "best.pt"
DEFAULT_LEGACY_BANK = PROJECT_ROOT / "model" / "knn_bank.npz"
DEFAULT_CLEAN_BANK = PROJECT_ROOT / "model" / "clean_bank.npz"
DEFAULT_VIM_BANK = PROJECT_ROOT / "model" / "vim_bank.npz"
DEFAULT_MAHA_BANK = PROJECT_ROOT / "model" / "mahalanobis_bank.npz"
DEFAULT_YOLO_LOGIT_BANK = PROJECT_ROOT / "model" / "yolo_logit_ood_bank.npz"

IOU_THRESHOLDS_MAP = np.linspace(0.50, 0.95, 10, dtype=np.float32)


def exact_auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Tie-aware AUROC (higher score = more positive / wild boar)."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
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


def fpr_at_95_tpr(pos: np.ndarray, neg: np.ndarray) -> float:
    """False Positive Rate on negatives at the threshold retaining >=95% of positives."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    thr = float(np.percentile(pos, 5.0))
    return float(np.mean(neg >= thr))


def collect_tp_and_ood_scores(
    id_cache: dict,
    mixed_cache: dict,
    apply_fn: Callable[[dict], tuple[np.ndarray, np.ndarray]],
    conf_op: float = 0.25,
) -> dict:
    """Collect crop-level OOD scores for TP wild_boar vs OOD non-boar categories."""
    def _gather_tp(cache: dict, only_cat: str | None = None) -> list[float]:
        out = []
        for rec, gt_boxes in zip(cache["records"], cache["gts"]):
            if only_cat is not None and rec["category"] != only_cat:
                continue
            if len(rec["boxes"]) == 0 or len(gt_boxes) == 0:
                continue
            _, scores = apply_fn(rec)
            mask = rec["conf"] >= conf_op
            if not np.any(mask):
                continue
            boxes = rec["boxes"][mask]
            confs = rec["conf"][mask]
            sc = scores[mask]
            order = np.argsort(-confs, kind="mergesort")
            boxes, sc = boxes[order], sc[order]
            ious = compute_iou_matrix(boxes, gt_boxes)
            matched = np.zeros(len(gt_boxes), dtype=bool)
            for i in range(len(boxes)):
                best_j, best_iou = -1, 0.50 - 1e-12
                for j in range(len(gt_boxes)):
                    if not matched[j] and ious[i, j] >= best_iou:
                        best_iou = float(ious[i, j])
                        best_j = j
                if best_j >= 0:
                    matched[best_j] = True
                    out.append(float(sc[i]))
        return out

    id_tp = np.asarray(_gather_tp(id_cache), dtype=np.float64)
    mixed_tp = np.asarray(_gather_tp(mixed_cache, only_cat="wild_boar"), dtype=np.float64)

    ood_by_cat: dict[str, list[float]] = defaultdict(list)
    for rec in mixed_cache["records"]:
        if rec["category"] == "wild_boar" or len(rec["boxes"]) == 0:
            continue
        _, scores = apply_fn(rec)
        mask = rec["conf"] >= conf_op
        if np.any(mask):
            ood_by_cat[rec["category"]].extend(scores[mask].tolist())

    ood_all = np.asarray([v for vals in ood_by_cat.values() for v in vals], dtype=np.float64)
    per_cat_auroc = {
        cat: exact_auroc(mixed_tp, np.asarray(vals, dtype=np.float64))
        for cat, vals in sorted(ood_by_cat.items())
    }
    return {
        "n_id_tp": int(len(id_tp)),
        "n_mixed_tp": int(len(mixed_tp)),
        "n_ood": int(len(ood_all)),
        "auroc_id300_vs_ood": exact_auroc(id_tp, ood_all),
        "fpr95_id300_vs_ood": fpr_at_95_tpr(id_tp, ood_all),
        "auroc_mixed_vs_ood": exact_auroc(mixed_tp, ood_all),
        "fpr95_mixed_vs_ood": fpr_at_95_tpr(mixed_tp, ood_all),
        "per_cat_auroc_mixed": per_cat_auroc,
    }


def select_device(device: str | None = None) -> str:
    if device:
        dev_str = str(device).strip()
        return f"cuda:{dev_str}" if dev_str.isdigit() else dev_str
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_yolo_gt_boxes(lbl_path: Path | None, width: int, height: int) -> np.ndarray:
    """Load YOLO normalized labels as pixel xyxy boxes (N, 4)."""
    if lbl_path is None or not lbl_path.exists():
        return np.empty((0, 4), dtype=np.float32)
    boxes = []
    for line in lbl_path.read_text(encoding="utf-8-sig").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        _, cx, cy, bw, bh = map(float, parts[:5])
        x1 = (cx - bw / 2.0) * width
        y1 = (cy - bh / 2.0) * height
        x2 = (cx + bw / 2.0) * width
        y2 = (cy + bh / 2.0) * height
        boxes.append([x1, y1, x2, y2])
    if not boxes:
        return np.empty((0, 4), dtype=np.float32)
    return np.asarray(boxes, dtype=np.float32)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between boxes_a (N, 4) and boxes_b (M, 4)."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    ix1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    iy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    ix2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    iy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


def compute_ap_all_point(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Standard COCO/Ultralytics continuous all-point interpolated AP."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    # Integrate over 101-point or exact change-points (exact change-points matches Ultralytics closely)
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap


def match_predictions(
    preds_by_img: list[dict],
    gts_by_img: list[np.ndarray],
    iou_thresh: float,
    score_key: str = "conf",
) -> tuple[np.ndarray, np.ndarray, int]:
    """Greedy confidence-sorted matching per image for single-class detection.

    Returns (scores, tp_flags, total_gt) sorted descending by score across all images.
    """
    all_scores = []
    all_tp = []
    total_gt = 0

    for pred, gt_boxes in zip(preds_by_img, gts_by_img):
        total_gt += len(gt_boxes)
        boxes = pred["boxes"]
        scores = pred[score_key]
        if len(boxes) == 0:
            continue
        order = np.argsort(-scores, kind="mergesort")
        boxes = boxes[order]
        scores = scores[order]

        tp = np.zeros(len(boxes), dtype=np.float32)
        if len(gt_boxes) > 0:
            ious = compute_iou_matrix(boxes, gt_boxes)
            matched = np.zeros(len(gt_boxes), dtype=bool)
            for i in range(len(boxes)):
                best_j = -1
                best_iou = iou_thresh - 1e-12
                for j in range(len(gt_boxes)):
                    if not matched[j] and ious[i, j] >= best_iou:
                        best_iou = float(ious[i, j])
                        best_j = j
                if best_j >= 0:
                    matched[best_j] = True
                    tp[i] = 1.0
        all_scores.append(scores)
        all_tp.append(tp)

    if not all_scores:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32), total_gt

    scores_cat = np.concatenate(all_scores)
    tp_cat = np.concatenate(all_tp)
    global_order = np.argsort(-scores_cat, kind="mergesort")
    return scores_cat[global_order], tp_cat[global_order], total_gt


def evaluate_detection_metrics(
    preds_all: list[dict],
    gts_by_img: list[np.ndarray],
    categories: list[str] | None = None,
    conf_op: float = 0.25,
) -> dict:
    """Compute full TEST_COMPARISON.md metric suite.

    Each item in preds_all has keys: 'boxes' (M,4), 'conf' (M,), 'keep' (M,) bool,
    and optional 'rank_score' (M,) for AP sorting (defaults to 'conf').
    """
    # Filter to operating point (conf >= conf_op and kept by OOD filter)
    preds_op = []
    preds_map = []
    for p in preds_all:
        mask_op = (p["conf"] >= conf_op) & p["keep"]
        mask_map = p["keep"]
        rank_src = p.get("rank_score", p["conf"])
        preds_op.append({
            "boxes": p["boxes"][mask_op],
            "conf": p["conf"][mask_op],
            "rank_score": rank_src[mask_op],
        })
        preds_map.append({
            "boxes": p["boxes"][mask_map],
            "conf": p["conf"][mask_map],
            "rank_score": rank_src[mask_map],
        })

    def point_stats(preds_list, iou_t):
        scores, tp_flags, total_gt = match_predictions(preds_list, gts_by_img, iou_t, score_key="rank_score")
        tp = int(np.sum(tp_flags))
        n_pred = len(tp_flags)
        fp = n_pred - tp
        fn = total_gt - tp
        prec = tp / n_pred if n_pred > 0 else 0.0
        rec = tp / total_gt if total_gt > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if total_gt > 0 and n_pred > 0:
            cum_tp = np.cumsum(tp_flags)
            cum_fp = np.cumsum(1.0 - tp_flags)
            recalls = cum_tp / total_gt
            precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
            ap = compute_ap_all_point(recalls, precisions)
        else:
            ap = 0.0
        return {
            "total_pred": n_pred,
            "total_gt": total_gt,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "ap": ap,
        }

    s50_op = point_stats(preds_op, 0.50)
    s75_op = point_stats(preds_op, 0.75)

    aps_std = []
    for iou_t in IOU_THRESHOLDS_MAP:
        st = point_stats(preds_map, float(iou_t))
        aps_std.append(st["ap"])

    result = {
        "total_pred": s50_op["total_pred"],
        "total_gt": s50_op["total_gt"],
        "tp_50": s50_op["tp"],
        "fp_50": s50_op["fp"],
        "fn_50": s50_op["fn"],
        "precision_50": s50_op["precision"],
        "recall_50": s50_op["recall"],
        "f1_50": s50_op["f1"],
        "precision_75": s75_op["precision"],
        "recall_75": s75_op["recall"],
        "f1_75": s75_op["f1"],
        "map50_op": s50_op["ap"],
        "map50_std": float(aps_std[0]),
        "map50_95_std": float(np.mean(aps_std)),
    }

    if categories is not None:
        cat_stats = defaultdict(lambda: {"images": 0, "det_images": 0, "tp": 0, "fp": 0})
        for p, gt_boxes, cat in zip(preds_op, gts_by_img, categories):
            cs = cat_stats[cat]
            cs["images"] += 1
            boxes = p["boxes"]
            scores = p["conf"]
            if len(boxes) > 0:
                cs["det_images"] += 1
            if len(gt_boxes) == 0:
                cs["fp"] += len(boxes)
            elif len(boxes) > 0:
                order = np.argsort(-scores, kind="mergesort")
                boxes = boxes[order]
                ious = compute_iou_matrix(boxes, gt_boxes)
                matched = np.zeros(len(gt_boxes), dtype=bool)
                for i in range(len(boxes)):
                    best_j = -1
                    best_iou = 0.50 - 1e-12
                    for j in range(len(gt_boxes)):
                        if not matched[j] and ious[i, j] >= best_iou:
                            best_iou = float(ious[i, j])
                            best_j = j
                    if best_j >= 0:
                        matched[best_j] = True
                        cs["tp"] += 1
                    else:
                        cs["fp"] += 1
        result["by_category"] = dict(cat_stats)

    return result


def build_id_dataset(img_dir: Path, lbl_dir: Path) -> list[dict]:
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    return [
        {
            "path": p,
            "name": p.name,
            "lbl_path": lbl_dir / f"{p.stem}.txt",
            "category": "wild_boar",
        }
        for p in imgs
    ]


def build_mixed_dataset(img_dir: Path, lbl_dir: Path) -> list[dict]:
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    items = []
    for p in imgs:
        name = p.name
        if name.startswith("LOCAL_WB_"):
            cat = "wild_boar"
            wb_id = name.rsplit("_WB_", 1)[1].rsplit(".", 1)[0]
            lbl = lbl_dir / f"WB_{wb_id}.txt"
            if not lbl.exists():
                raise FileNotFoundError(f"Missing GT label for {name}: {lbl}")
        elif "_wild_goat_" in name:
            cat = "wild_goat"
            lbl = None
        elif "_equus_quagga_" in name:
            cat = "equus_quagga"
            lbl = None
        elif "_loxodonta_africana_" in name:
            cat = "loxodonta_africana"
            lbl = None
        elif "_empty_" in name:
            cat = "empty"
            lbl = None
        else:
            raise ValueError(f"Unrecognized category in mixed test filename: {name}")
        items.append({"path": p, "name": name, "lbl_path": lbl, "category": cat})
    return items


def build_challenge_mapping(manifest_path: Path, mixed_dir: Path) -> list[dict]:
    df = pd.read_csv(str(manifest_path), encoding="utf-8-sig")
    mixed_files = {p.name: p for p in mixed_dir.iterdir() if p.is_file()}
    mapping = []
    for _, row in df.iterrows():
        orig = Path(str(row["original_path"])).name
        matches = [name for name in mixed_files if name.endswith("_" + orig)]
        if len(matches) != 1:
            raise ValueError(f"Expected 1 match in {mixed_dir} for {orig}, found {len(matches)}: {matches}")
        mapping.append({
            "challenge_filename": str(row["filename"]),
            "mixed_filename": matches[0],
            "category": str(row["expected_class"]),
        })
    return mapping


def extract_dataset_cache(
    items: list[dict],
    yolo: YOLO,
    backbone: nn.Module,
    im_mean: torch.Tensor,
    im_std: torch.Tensor,
    device: str,
    batch_size: int = 32,
    conf_min: float = 0.001,
    desc: str = "dataset",
    capture_yolo_feats: bool = False,
) -> dict:
    """Extract YOLO boxes (conf>=conf_min), ResNet-50 embeddings, and optional YOLO 80-D features once."""
    from mahalanobis_ood import YoloDetectFeatureHook

    t0 = time.perf_counter()
    records = []
    gts = []
    total_crops = 0

    for idx, item in enumerate(items, 1):
        img = cv2.imread(str(item["path"]))
        if img is None:
            raise ValueError(f"Failed to read image: {item['path']}")
        h, w = img.shape[:2]
        gt = load_yolo_gt_boxes(item["lbl_path"], w, h)
        gts.append(gt)

        if capture_yolo_feats:
            with YoloDetectFeatureHook(yolo, device=device) as hook:
                results = yolo(img, conf=conf_min, device=device, verbose=False)
                boxes_obj = results[0].boxes
                if boxes_obj is not None and len(boxes_obj) > 0:
                    xyxy_f_tmp = boxes_obj.xyxy.cpu().numpy().astype(np.float32)
                    confs_tmp = boxes_obj.conf.cpu().numpy().astype(np.float32)
                    y_feats, y_scales, _ = hook.extract_box_features(xyxy_f_tmp, confs_tmp, (h, w))
                else:
                    y_feats = np.empty((0, 80), dtype=np.float32)
                    y_scales = np.empty((0,), dtype=np.int32)
        else:
            results = yolo(img, conf=conf_min, device=device, verbose=False)
            boxes_obj = results[0].boxes
            y_feats = None
            y_scales = None

        if boxes_obj is None or len(boxes_obj) == 0:
            rec = {
                "name": item["name"],
                "category": item["category"],
                "boxes": np.empty((0, 4), dtype=np.float32),
                "boxes_int": np.empty((0, 4), dtype=np.int32),
                "conf": np.empty((0,), dtype=np.float32),
                "vecs": np.empty((0, 2048), dtype=np.float32),
            }
            if capture_yolo_feats:
                rec["yolo_feats"] = y_feats
                rec["yolo_scales"] = y_scales
            records.append(rec)
            continue

        xyxy_f = boxes_obj.xyxy.cpu().numpy().astype(np.float32)
        xyxy_i = boxes_obj.xyxy.cpu().numpy().astype(np.int32)
        confs = boxes_obj.conf.cpu().numpy().astype(np.float32)

        crops_tensors = []
        valid_mask = np.zeros(len(xyxy_i), dtype=bool)
        for bi, b in enumerate(xyxy_i):
            cx1 = max(0, min(w, int(b[0])))
            cy1 = max(0, min(h, int(b[1])))
            cx2 = max(0, min(w, int(b[2])))
            cy2 = max(0, min(h, int(b[3])))
            crop = img[cy1:cy2, cx1:cx2]
            if crop.size == 0 or (cx2 - cx1) < 1 or (cy2 - cy1) < 1:
                continue
            resized = cv2.resize(crop, (224, 224))
            chw = resized[:, :, ::-1].transpose(2, 0, 1).copy()
            crops_tensors.append(chw)
            valid_mask[bi] = True

        vecs = np.zeros((len(xyxy_i), 2048), dtype=np.float32)
        if crops_tensors:
            valid_indices = np.where(valid_mask)[0]
            with torch.no_grad():
                for start in range(0, len(crops_tensors), batch_size):
                    chunk = np.stack(crops_tensors[start : start + batch_size])
                    t = torch.from_numpy(chunk).float().to(device) / 255.0
                    t = (t - im_mean) / im_std
                    feat = backbone(t).flatten(1).cpu().numpy().astype(np.float32)
                    vecs[valid_indices[start : start + len(chunk)]] = feat
            total_crops += len(crops_tensors)

        rec = {
            "name": item["name"],
            "category": item["category"],
            "boxes": xyxy_f,
            "boxes_int": xyxy_i,
            "clamped": np.stack([
                np.clip(xyxy_i[:, 0], 0, w),
                np.clip(xyxy_i[:, 1], 0, h),
                np.clip(xyxy_i[:, 2], 0, w),
                np.clip(xyxy_i[:, 3], 0, h),
            ], axis=1),
            "conf": confs,
            "vecs": vecs,
            "valid_crop": valid_mask,
        }
        if capture_yolo_feats:
            rec["yolo_feats"] = y_feats
            rec["yolo_scales"] = y_scales
        records.append(rec)

        if idx % 100 == 0 or idx == len(items):
            print(f"  [{desc}] Extracted {idx}/{len(items)} images ({total_crops} crops, {time.perf_counter()-t0:.1f}s)")

    return {"records": records, "gts": gts, "total_crops": total_crops}


class LegacyScorer:
    """Adapter supporting both legacy v0.4 `knn_bank.npz` and v2.1 dual-gate `knn_bank.npz`."""

    def __init__(self, bank_path: Path, W_fc: np.ndarray, b_fc: np.ndarray, use_context: bool = True):
        with np.load(str(bank_path), allow_pickle=True) as d:
            self.U_tr = d["U_tr"].astype(np.float32)
            self.U_bg = d["U_bg"].astype(np.float32)
            self.mu = d["mu"].astype(np.float32)
            self.Vp = d["Vp"].astype(np.float32)
            self.k = int(d["k"])
            if "w_fg" in d.files:
                self.schema = "v04"
                self.w_fg = d["w_fg"].astype(np.float32)
                self.t1 = float(d["t1"])
                self.t2 = float(d["t2"])
                self.tau = float(d["tau_95"]) if "tau_95" in d.files else float(np.percentile(d["s_va"], 5.0))
            else:
                self.schema = "v21"
                self.maha_V = d["maha_V"].astype(np.float64)
                self.maha_eigvals = d["maha_eigvals"].astype(np.float64)
                self.maha_alpha = float(d["maha_alpha"])
                self.maha_beta = max(float(d["maha_beta"]), 1e-12)
                self.ood_mean = d["ood_mean"].astype(np.float64)
                self.ood_std = d["ood_std"].astype(np.float64)
                self.ood_val_tau = float(d["ood_val_tau"])
                self.ood_val_scale = float(d["ood_val_scale"])
                self.feat_mean = d["feat_mean"].astype(np.float64)
                self.feat_std = d["feat_std"].astype(np.float64)
                self.weights = d["weights"].astype(np.float64)
                self.bias = float(d["bias"])
                self.bg_val_tau = float(d["bg_val_tau"])
                self.bg_val_scale = float(d["bg_val_scale"])
                self.tau = float(d["tau_95"]) if "tau_95" in d.files else 0.5
        self.W_fc = W_fc
        self.b_fc = b_fc
        self.use_context = use_context if self.schema == "v04" else False
        tag = "v0.4 KNN" if self.schema == "v04" else "v2.1 Dual-Gate KNN"
        self.label = f"Legacy {tag} (tau={self.tau:.4f})"

    def score_batch(self, raw_vecs: np.ndarray) -> np.ndarray:
        if len(raw_vecs) == 0:
            return np.empty((0,), dtype=np.float32)
        R = raw_vecs.astype(np.float32)
        U = R / (np.linalg.norm(R, axis=-1, keepdims=True) + 1e-8)

        sim_tr = U @ self.U_tr.T
        k_tr = min(self.k, self.U_tr.shape[0])
        knn_boar = np.mean(np.partition(sim_tr, -k_tr, axis=1)[:, -k_tr:], axis=1)

        sim_bg = U @ self.U_bg.T
        k_bg = min(self.k, self.U_bg.shape[0])
        knn_bg = np.mean(np.partition(sim_bg, -k_bg, axis=1)[:, -k_bg:], axis=1)

        if self.schema == "v21":
            Uc64 = U.astype(np.float64) - self.mu.astype(np.float64)
            Vp64 = self.Vp.astype(np.float64)
            pca_res = np.linalg.norm(Uc64 - (Uc64 @ Vp64.T) @ Vp64, axis=1)
            inv_eig = 1.0 / ((1.0 - self.maha_alpha) * self.maha_eigvals + self.maha_beta)
            proj = Uc64 @ self.maha_V.T
            orth_sq = np.maximum(0.0, np.sum(Uc64 ** 2, axis=1) - np.sum(proj ** 2, axis=1))
            maha_dist = np.sqrt(np.maximum(0.0, np.sum((proj ** 2) * inv_eig, axis=1) + orth_sq / self.maha_beta))
            phi = np.column_stack([knn_boar, -knn_bg, -pca_res, -maha_dist])
            z_ood = np.mean((phi[:, [0, 2, 3]] - self.ood_mean) / self.ood_std, axis=1)
            m_ood = (z_ood - self.ood_val_tau) / self.ood_val_scale
            z_bg = ((phi - self.feat_mean) / self.feat_std) @ self.weights + self.bias
            m_bg = (z_bg - self.bg_val_tau) / self.bg_val_scale
            margin = np.clip(np.minimum(m_ood, m_bg), -60.0, 60.0)
            return (1.0 / (1.0 + np.exp(-margin))).astype(np.float32)

        fg_proj = U @ self.w_fg
        Uc = U - self.mu
        res = np.linalg.norm(Uc - (Uc @ self.Vp.T) @ self.Vp, axis=1)

        logits = R @ self.W_fc.T + self.b_fc
        swine_logit = np.max(logits[:, [341, 342, 343]], axis=1)
        other_logits = np.delete(logits, [341, 342, 343], axis=1)
        max_other = np.max(other_logits, axis=1)
        swine_margin = swine_logit - max_other

        sw_rank = np.sum(logits > swine_logit[:, None], axis=1) + 1
        top3_swine_bonus = np.where(sw_rank <= 3, 0.22, 0.0)
        top1_cls = np.argmax(logits, axis=1)
        ood_predator_mask = np.isin(
            top1_cls, [101, 269, 270, 271, 272, 273, 274, 275, 294, 295, 296, 297, 385, 386]
        ) & (sw_rank > 5)
        ood_penalty = np.where(ood_predator_mask, -0.08, 0.0)

        g1 = (
            knn_boar
            - 0.35 * knn_bg
            - 1.90 * res
            + 0.035 * np.clip(swine_margin, -6.0, 5.0)
            + top3_swine_bonus
            + ood_penalty
        )
        g2 = (
            (knn_boar - knn_bg)
            + 0.80 * fg_proj
            + 0.040 * np.clip(swine_margin, -6.0, 5.0)
            + top3_swine_bonus
        )
        margin = np.minimum(g1 - self.t1, (g2 - self.t2) * 0.7)
        return np.clip(self.tau + 0.35 * margin, 0.0, 0.999).astype(np.float32)

    def apply_to_record(self, rec: dict, conf_op: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
        """Return (keep_mask, scores) for all detections in rec.

        Note: context logic applies identically to detector.py lines 352-372.
        """
        n = len(rec["boxes"])
        if n == 0:
            return np.empty((0,), dtype=bool), np.empty((0,), dtype=np.float32)
        scores = self.score_batch(rec["vecs"])
        valid = rec["valid_crop"]
        scores = np.where(valid, scores, 0.0)

        if self.use_context:
            confs = rec["conf"]
            clamped = rec["clamped"]
            # Legacy context is evaluated on candidates above conf_op in detector.py
            n_conf_boars = int(np.sum((scores >= self.tau) & (confs >= 0.50)))
            has_lead = bool(np.any((scores >= 0.85) & (confs >= 0.75))) or n_conf_boars >= 2
            adj = scores.copy()
            for i in range(n):
                if not valid[i]:
                    continue
                c = float(confs[i])
                s = float(scores[i])
                cx1, cy1, cx2, cy2 = clamped[i]
                bw, bh = max(1, int(cx2 - cx1)), max(1, int(cy2 - cy1))
                if has_lead and c >= 0.50 and 0.56 <= s < self.tau:
                    adj[i] = min(0.99, s + 0.12)
                elif c >= 0.75 and (bw / bh) >= 2.2 and bh < 45 and 0.58 <= s < self.tau:
                    adj[i] = min(0.99, s + 0.12)
            scores = adj

        return scores >= self.tau, scores


class CleanScorerAdapter:
    """Adapter around the new principled OOD scorer loaded from clean_bank.npz."""

    def __init__(self, bank_path: Path, W_fc: np.ndarray, b_fc: np.ndarray, threshold_override: float | None = None, name_suffix: str = ""):
        from ood_scoring import PrincipledOODScorer  # imported lazily so legacy baseline runs anytime

        self.scorer = PrincipledOODScorer.from_npz(bank_path, W_fc=W_fc, b_fc=b_fc)
        self.tau = float(threshold_override) if threshold_override is not None else float(self.scorer.auto_threshold)
        self.label = f"Clean Principled Model A{name_suffix} (tau={self.tau:.4f})"

    def score_batch(self, raw_vecs: np.ndarray) -> np.ndarray:
        if len(raw_vecs) == 0:
            return np.empty((0,), dtype=np.float32)
        res = self.scorer.score(raw_vecs)
        return np.atleast_1d(np.asarray(res, dtype=np.float32))

    def apply_to_record(self, rec: dict, conf_op: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
        n = len(rec["boxes"])
        if n == 0:
            return np.empty((0,), dtype=bool), np.empty((0,), dtype=np.float32)
        scores = self.score_batch(rec["vecs"])
        valid = rec["valid_crop"]
        scores = np.where(valid, scores, 0.0)
        return scores >= self.tau, scores


def evaluate_method(
    cache: dict,
    apply_fn: Callable[[dict], tuple[np.ndarray, np.ndarray]],
    with_categories: bool = False,
    conf_op: float = 0.25,
) -> dict:
    preds_all = []
    categories = []
    for rec in cache["records"]:
        keep, scores = apply_fn(rec)
        preds_all.append({
            "boxes": rec["boxes"],
            "conf": rec["conf"],
            "keep": keep,
            "rank_score": rec["conf"],
        })
        if with_categories:
            categories.append(rec["category"])
    return evaluate_detection_metrics(
        preds_all,
        cache["gts"],
        categories=categories if with_categories else None,
        conf_op=conf_op,
    )


def evaluate_challenge(
    mixed_cache: dict,
    challenge_map: list[dict],
    apply_fn: Callable[[dict], tuple[np.ndarray, np.ndarray]],
    conf_op: float = 0.25,
) -> dict:
    by_name = {rec["name"]: rec for rec in mixed_cache["records"]}
    species_stats = defaultdict(lambda: {"total": 0, "fp_images": 0, "fp_boxes": 0})
    for entry in challenge_map:
        rec = by_name[entry["mixed_filename"]]
        keep, _ = apply_fn(rec)
        mask = (rec["conf"] >= conf_op) & keep
        n_fp = int(np.sum(mask))
        st = species_stats[entry["category"]]
        st["total"] += 1
        if n_fp > 0:
            st["fp_images"] += 1
            st["fp_boxes"] += n_fp
    tot = sum(v["total"] for v in species_stats.values())
    fp_imgs = sum(v["fp_images"] for v in species_stats.values())
    fp_boxes = sum(v["fp_boxes"] for v in species_stats.values())
    return {
        "total_images": tot,
        "fp_images": fp_imgs,
        "fp_boxes": fp_boxes,
        "by_species": dict(species_stats),
    }


def benchmark_scoring_latency(score_fn: Callable[[np.ndarray], np.ndarray], sample_vecs: np.ndarray, n_iters: int = 200) -> dict:
    """Measure per-crop latency (single-crop calls, matching real-time inference)."""
    if len(sample_vecs) == 0:
        return {"mean_ms": 0.0, "median_ms": 0.0}
    n = min(n_iters, len(sample_vecs))
    # Warmup
    for i in range(min(10, len(sample_vecs))):
        score_fn(sample_vecs[i : i + 1])
    times = []
    for i in range(n):
        v = sample_vecs[i : i + 1]
        t0 = time.perf_counter()
        score_fn(v)
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": float(np.mean(times)),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
    }


class ViMScorerAdapter:
    """Adapter around the pure-NumPy ViM / IUT-ViM scorers loaded from vim_bank.npz."""

    def __init__(
        self,
        variant: str,
        vim_bank_path: Path,
        clean_bank_path: Path,
        W_fc: np.ndarray,
        b_fc: np.ndarray,
    ):
        from vim_ood import BoarViMScorer, IUTViMScorer

        self.variant = variant
        if variant == "iut_vim":
            self.scorer = IUTViMScorer.from_npz(
                clean_bank_path=clean_bank_path,
                vim_bank_path=vim_bank_path,
                W_fc=W_fc,
                b_fc=b_fc,
            )
            self.bank_paths = [clean_bank_path, vim_bank_path]
        else:
            self.scorer = BoarViMScorer.from_npz(
                vim_bank_path,
                W_fc=W_fc,
                b_fc=b_fc,
                variant=variant,
            )
            self.bank_paths = [vim_bank_path]
        self.tau = float(self.scorer.auto_threshold)
        self.label = f"{variant} (tau={self.tau:.4f})"

    def score_batch(self, raw_vecs: np.ndarray) -> np.ndarray:
        if len(raw_vecs) == 0:
            return np.empty((0,), dtype=np.float32)
        res = self.scorer.score(raw_vecs)
        return np.atleast_1d(np.asarray(res, dtype=np.float32))

    def apply_to_record(self, rec: dict, conf_op: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
        n = len(rec["boxes"])
        if n == 0:
            return np.empty((0,), dtype=bool), np.empty((0,), dtype=np.float32)
        scores = self.score_batch(rec["vecs"])
        valid = rec["valid_crop"]
        scores = np.where(valid, scores, -np.inf)
        return scores >= self.tau, scores


class MahaResNetAdapter:
    """Adapter for standalone one-class ResNet-50 Mahalanobis (zero KNN)."""

    def __init__(self, bank_path: Path):
        from mahalanobis_ood import ResNetMahalanobisScorer

        self.scorer = ResNetMahalanobisScorer.from_npz(bank_path)
        self.tau = float(self.scorer.auto_threshold)
        self.label = f"ResNet Mahalanobis (tau={self.tau:.4f})"

    def score_batch(self, raw_vecs: np.ndarray) -> np.ndarray:
        if len(raw_vecs) == 0:
            return np.empty((0,), dtype=np.float32)
        return np.atleast_1d(np.asarray(self.scorer.score(raw_vecs), dtype=np.float32))

    def apply_to_record(self, rec: dict, conf_op: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
        n = len(rec["boxes"])
        if n == 0:
            return np.empty((0,), dtype=bool), np.empty((0,), dtype=np.float32)
        scores = self.score_batch(rec["vecs"])
        scores = np.where(rec["valid_crop"], scores, 0.0)
        return scores >= self.tau, scores


class MahaYoloAdapter:
    """Adapter for 100% YOLO-internal 80-D Mahalanobis (zero ResNet-50, zero KNN)."""

    def __init__(self, bank_path: Path):
        from mahalanobis_ood import YoloMahalanobisScorer

        self.scorer = YoloMahalanobisScorer.from_npz(bank_path)
        self.tau = float(self.scorer.auto_threshold)
        self.label = f"YOLO Mahalanobis (tau={self.tau:.4f})"

    def score_batch(self, feats: np.ndarray, scale_indices: np.ndarray) -> np.ndarray:
        if len(feats) == 0:
            return np.empty((0,), dtype=np.float32)
        return self.scorer.score_batch(feats, scale_indices)

    def apply_to_record(self, rec: dict, conf_op: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
        n = len(rec["boxes"])
        if n == 0:
            return np.empty((0,), dtype=bool), np.empty((0,), dtype=np.float32)
        scores = self.score_batch(rec["yolo_feats"], rec["yolo_scales"])
        return scores >= self.tau, scores


class YoloLogitAdapter:
    """Adapter for 100% YOLO-internal Energy / ViM / ReAct+DICE OOD scorers."""

    def __init__(self, mode: str, bank_path: Path):
        from yolo_logit_ood import YoloEnergyScorer, YoloReactDiceScorer, YoloViMScorer

        self.mode = mode
        if mode == "energy_yolo":
            self.scorer = YoloEnergyScorer.from_npz(bank_path)
        elif mode == "vim_yolo":
            self.scorer = YoloViMScorer.from_npz(bank_path)
        elif mode == "react_dice_yolo":
            self.scorer = YoloReactDiceScorer.from_npz(bank_path)
        else:
            raise ValueError(f"Unknown YOLO logit mode: {mode}")
        self.tau = float(self.scorer.auto_threshold)
        self.label = f"{mode} (tau={self.tau:.4f})"

    def score_batch(self, feats: np.ndarray, scale_indices: np.ndarray) -> np.ndarray:
        if len(feats) == 0:
            return np.empty((0,), dtype=np.float32)
        return self.scorer.score_batch(feats, scale_indices)

    def apply_to_record(self, rec: dict, conf_op: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
        n = len(rec["boxes"])
        if n == 0:
            return np.empty((0,), dtype=bool), np.empty((0,), dtype=np.float32)
        scores = self.score_batch(rec["yolo_feats"], rec["yolo_scales"])
        return scores >= self.tau, scores


def print_ood_ranking_table(ood_results: dict[str, dict], bank_sizes: dict[str, float], methods: list[str]) -> None:
    scored = [m for m in methods if m in ood_results]
    if not scored:
        return
    width = 36 + 17 * len(scored)
    print("\n" + "=" * width)
    print("CROP-LEVEL OOD RANKING (AUROC / FPR@95TPR) & BANK SIZE")
    print("=" * width)
    header = f"{'Metric':<34}"
    for m in scored:
        header += f" | {m:>14}"
    print(header)
    print("-" * width)
    rows = [
        ("Bank Size (MB)", lambda m: f"{bank_sizes.get(m, 0.0):.2f} MB"),
        ("AUROC (ID-300 TP vs OOD)", lambda m: f"{ood_results[m]['auroc_id300_vs_ood']:.4f}"),
        ("FPR@95TPR (ID-300 TP vs OOD)", lambda m: f"{ood_results[m]['fpr95_id300_vs_ood']*100:.2f}%"),
        ("AUROC (Mixed TP vs OOD)", lambda m: f"{ood_results[m]['auroc_mixed_vs_ood']:.4f}"),
        ("FPR@95TPR (Mixed TP vs OOD)", lambda m: f"{ood_results[m]['fpr95_mixed_vs_ood']*100:.2f}%"),
        ("  AUROC vs wild_goat", lambda m: f"{ood_results[m]['per_cat_auroc_mixed'].get('wild_goat', 0.0):.4f}"),
        ("  AUROC vs equus_quagga", lambda m: f"{ood_results[m]['per_cat_auroc_mixed'].get('equus_quagga', 0.0):.4f}"),
        ("  AUROC vs loxodonta_africana", lambda m: f"{ood_results[m]['per_cat_auroc_mixed'].get('loxodonta_africana', 0.0):.4f}"),
        ("  AUROC vs empty", lambda m: f"{ood_results[m]['per_cat_auroc_mixed'].get('empty', 0.0):.4f}"),
    ]
    for label, fmt in rows:
        line = f"{label:<34}"
        for m in scored:
            line += f" | {fmt(m):>14}"
        print(line)


def print_comparison_table(title: str, results: dict[str, dict], methods: list[str]) -> None:
    col_w = 14 if len(methods) > 4 else 21
    width = 34 + (col_w + 3) * len(methods)
    print("\n" + "=" * width)
    print(title)
    print("=" * width)
    header = f"{'Metric':<34}"
    for m in methods:
        header += f" | {m:>{col_w}}"
    print(header)
    print("-" * width)

    rows = [
        ("Total Preds (conf>=0.25)", lambda r: f"{r['total_pred']}"),
        ("TP (IoU>=0.50)", lambda r: f"{r['tp_50']}"),
        ("FP (IoU>=0.50)", lambda r: f"{r['fp_50']}"),
        ("FN (IoU>=0.50)", lambda r: f"{r['fn_50']}"),
        ("Precision (IoU>=0.50)", lambda r: f"{r['precision_50']*100:.2f}%"),
        ("Recall (IoU>=0.50)", lambda r: f"{r['recall_50']*100:.2f}%"),
        ("F1-Score (IoU>=0.50)", lambda r: f"{r['f1_50']*100:.2f}%"),
        ("Precision (IoU>=0.75)", lambda r: f"{r['precision_75']*100:.2f}%"),
        ("Recall (IoU>=0.75)", lambda r: f"{r['recall_75']*100:.2f}%"),
        ("F1-Score (IoU>=0.75)", lambda r: f"{r['f1_75']*100:.2f}%"),
        ("mAP@0.5 (conf>=0.25)", lambda r: f"{r['map50_op']:.6f}"),
        ("mAP@0.5 (conf=0.001)", lambda r: f"{r['map50_std']:.6f}"),
        ("mAP@0.5:0.95 (conf=0.001)", lambda r: f"{r['map50_95_std']:.6f}"),
    ]
    for label, fmt in rows:
        line = f"{label:<34}"
        for m in methods:
            line += f" | {fmt(results[m]):>{col_w}}"
        print(line)


def print_category_table(results: dict[str, dict], methods: list[str]) -> None:
    cats = ["wild_boar", "wild_goat", "equus_quagga", "loxodonta_africana", "empty"]
    col_w = 16 if len(methods) > 4 else 23
    print("\n--- Mixed Test Category Breakdown (det_imgs / FP boxes; wild_boar also shows TP) ---")
    header = f"{'Category':<20} | {'N':>4}"
    for m in methods:
        header += f" | {m:>{col_w}}"
    print(header)
    print("-" * (27 + (col_w + 3) * len(methods)))
    for cat in cats:
        n_imgs = results[methods[0]]["by_category"][cat]["images"]
        line = f"{cat:<20} | {n_imgs:>4}"
        for m in methods:
            cs = results[m]["by_category"][cat]
            cell = f"{cs['det_images']}/{cs['fp']} ({cs['tp']}TP)" if cat == "wild_boar" else f"{cs['det_images']} / {cs['fp']} FP"
            line += f" | {cell:>{col_w}}"
        print(line)


def print_challenge_table(chal_results: dict[str, dict], methods: list[str]) -> None:
    col_w = 14 if len(methods) > 4 else 21
    width = 29 + (col_w + 3) * len(methods)
    print("\n" + "=" * width)
    print("100-IMAGE NEGATIVE CHALLENGE (FP images / total images)")
    print("=" * width)
    header = f"{'Species':<22} | {'N':>4}"
    for m in methods:
        header += f" | {m:>{col_w}}"
    print(header)
    print("-" * width)
    species = sorted(chal_results[methods[0]]["by_species"].keys())
    for sp in species:
        tot = chal_results[methods[0]]["by_species"][sp]["total"]
        line = f"{sp:<22} | {tot:>4}"
        for m in methods:
            st = chal_results[m]["by_species"][sp]
            pct = st["fp_images"] / st["total"] * 100.0 if st["total"] else 0.0
            cell = f"{st['fp_images']:2d}/{st['total']} ({pct:4.1f}%)"
            line += f" | {cell:>{col_w}}"
        print(line)
    print("-" * width)
    line = f"{'TOTAL':<22} | {chal_results[methods[0]]['total_images']:>4}"
    for m in methods:
        r = chal_results[m]
        pct = r["fp_images"] / r["total_images"] * 100.0 if r["total_images"] else 0.0
        cell = f"{r['fp_images']:2d}/{r['total_images']} ({pct:4.1f}%)"
        line += f" | {cell:>{col_w}}"
    print(line)
    if "raw" in chal_results:
        raw_fp = chal_results["raw"]["fp_images"]
        for m in methods:
            if m != "raw" and raw_fp > 0:
                fp_m = chal_results[m]["fp_images"]
                red = (raw_fp - fp_m) / raw_fp * 100.0
                print(f"  FP reduction ({m} vs raw): {raw_fp} -> {fp_m} (-{red:.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible comparison evaluation for Model A.")
    parser.add_argument("--id-images", type=Path, default=DEFAULT_ID_IMAGES)
    parser.add_argument("--id-labels", type=Path, default=DEFAULT_ID_LABELS)
    parser.add_argument("--mixed-images", type=Path, default=DEFAULT_MIXED_IMAGES)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--yolo-model", type=Path, default=DEFAULT_YOLO_MODEL)
    parser.add_argument("--legacy-bank", type=Path, default=DEFAULT_LEGACY_BANK)
    parser.add_argument("--clean-bank", type=Path, default=DEFAULT_CLEAN_BANK)
    parser.add_argument("--vim-bank", type=Path, default=DEFAULT_VIM_BANK)
    parser.add_argument("--mahalanobis-bank", type=Path, default=DEFAULT_MAHA_BANK)
    parser.add_argument("--yolo-logit-bank", type=Path, default=DEFAULT_YOLO_LOGIT_BANK)
    parser.add_argument(
        "--methods",
        type=str,
        default="auto",
        help="Comma-separated list from: raw,legacy,legacy_noctx,clean,clean_valp05,clean_bonf,mahalanobis,mahalanobis_yolo,energy_yolo,vim_yolo,react_dice_yolo,vim,vim_react,iut_vim,vim_vanilla (default: auto)",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--conf-op", type=float, default=0.25)
    parser.add_argument("--conf-min", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    device = select_device(args.device)
    print(f"Using device: {device}")

    if args.methods == "auto":
        methods = ["raw"]
        if args.legacy_bank.exists():
            methods.append("legacy")
        if args.clean_bank.exists():
            methods.append("clean")
        if args.vim_bank.exists():
            methods.extend(["vim", "vim_react", "iut_vim", "vim_vanilla"])
    else:
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    print(f"Methods to evaluate: {methods}")

    # Load shared models once
    yolo = YOLO(str(args.yolo_model))
    resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    backbone = nn.Sequential(*list(resnet.children())[:-1]).to(device)
    backbone.eval()
    W_fc = resnet.fc.weight.detach().cpu().numpy().astype(np.float32)
    b_fc = resnet.fc.bias.detach().cpu().numpy().astype(np.float32)
    im_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    # Build datasets
    id_items = build_id_dataset(args.id_images, args.id_labels)
    mixed_items = build_mixed_dataset(args.mixed_images, args.id_labels)
    chal_map = build_challenge_mapping(args.manifest, args.mixed_images)
    print(f"Loaded datasets: ID={len(id_items)} imgs, Mixed={len(mixed_items)} imgs, Challenge={len(chal_map)} imgs")

    # Extract features ONCE per dataset
    yolo_internal_set = {"mahalanobis_yolo", "energy_yolo", "vim_yolo", "react_dice_yolo"}
    need_yolo_feats = any(m in yolo_internal_set for m in methods)
    id_cache = extract_dataset_cache(
        id_items, yolo, backbone, im_mean, im_std, device,
        batch_size=args.batch_size, conf_min=args.conf_min, desc="ID-300",
        capture_yolo_feats=need_yolo_feats,
    )
    mixed_cache = extract_dataset_cache(
        mixed_items, yolo, backbone, im_mean, im_std, device,
        batch_size=args.batch_size, conf_min=args.conf_min, desc="Mixed-378",
        capture_yolo_feats=need_yolo_feats,
    )

    # Build scorers
    scorers = {}
    bank_sizes_mb: dict[str, float] = {}
    appliers = {
        "raw": lambda rec: (np.ones(len(rec["boxes"]), dtype=bool), rec["conf"]),
    }

    def _mb(paths: list[Path]) -> float:
        return sum(p.stat().st_size for p in paths if p.exists()) / (1024.0 * 1024.0)

    if "legacy" in methods:
        ls = LegacyScorer(args.legacy_bank, W_fc, b_fc, use_context=True)
        scorers["legacy"] = ls
        bank_sizes_mb["legacy"] = _mb([args.legacy_bank])
        appliers["legacy"] = lambda rec, s=ls: s.apply_to_record(rec, args.conf_op)
    if "legacy_noctx" in methods:
        ls_nc = LegacyScorer(args.legacy_bank, W_fc, b_fc, use_context=False)
        scorers["legacy_noctx"] = ls_nc
        bank_sizes_mb["legacy_noctx"] = _mb([args.legacy_bank])
        appliers["legacy_noctx"] = lambda rec, s=ls_nc: s.apply_to_record(rec, args.conf_op)
    if "clean" in methods:
        cs = CleanScorerAdapter(args.clean_bank, W_fc, b_fc)
        scorers["clean"] = cs
        bank_sizes_mb["clean"] = _mb([args.clean_bank])
        appliers["clean"] = lambda rec, s=cs: s.apply_to_record(rec, args.conf_op)
    if "clean_valp05" in methods:
        with np.load(str(args.clean_bank), allow_pickle=True) as _d:
            _tau_p05 = float(_d["tau_val_p05"]) if "tau_val_p05" in _d.files else float(np.percentile(_d["s_va"], 5.0))
        cs_v = CleanScorerAdapter(args.clean_bank, W_fc, b_fc, threshold_override=_tau_p05, name_suffix=" val_p05")
        scorers["clean_valp05"] = cs_v
        bank_sizes_mb["clean_valp05"] = _mb([args.clean_bank])
        appliers["clean_valp05"] = lambda rec, s=cs_v: s.apply_to_record(rec, args.conf_op)
    if "clean_bonf" in methods:
        cs_b = CleanScorerAdapter(args.clean_bank, W_fc, b_fc, threshold_override=0.05 / 3.0, name_suffix=" Bonf(0.05/3)")
        scorers["clean_bonf"] = cs_b
        bank_sizes_mb["clean_bonf"] = _mb([args.clean_bank])
        appliers["clean_bonf"] = lambda rec, s=cs_b: s.apply_to_record(rec, args.conf_op)
    for vim_var in ("vim", "vim_react", "iut_vim", "vim_vanilla"):
        if vim_var in methods:
            vs = ViMScorerAdapter(vim_var, args.vim_bank, args.clean_bank, W_fc, b_fc)
            scorers[vim_var] = vs
            bank_sizes_mb[vim_var] = _mb(vs.bank_paths)
            appliers[vim_var] = lambda rec, s=vs: s.apply_to_record(rec, args.conf_op)
    if "mahalanobis" in methods:
        ms_r = MahaResNetAdapter(args.mahalanobis_bank)
        scorers["mahalanobis"] = ms_r
        bank_sizes_mb["mahalanobis"] = _mb([args.mahalanobis_bank])
        appliers["mahalanobis"] = lambda rec, s=ms_r: s.apply_to_record(rec, args.conf_op)
    if "mahalanobis_yolo" in methods:
        ms_y = MahaYoloAdapter(args.mahalanobis_bank)
        scorers["mahalanobis_yolo"] = ms_y
        bank_sizes_mb["mahalanobis_yolo"] = float(
            sum(p.nbytes + m.nbytes + r.nbytes for p, m, r in zip(ms_y.scorer.precs, ms_y.scorer.means, ms_y.scorer.refs_sorted))
            / (1024.0 * 1024.0)
        )
        appliers["mahalanobis_yolo"] = lambda rec, s=ms_y: s.apply_to_record(rec, args.conf_op)
    for yl_mode in ("energy_yolo", "vim_yolo", "react_dice_yolo"):
        if yl_mode in methods:
            yl = YoloLogitAdapter(yl_mode, args.yolo_logit_bank)
            scorers[yl_mode] = yl
            bank_sizes_mb[yl_mode] = _mb([args.yolo_logit_bank])
            appliers[yl_mode] = lambda rec, s=yl: s.apply_to_record(rec, args.conf_op)

    id_results = {}
    mixed_results = {}
    chal_results = {}
    ood_results = {}
    latency_results = {}

    sample_vecs_list = [rec["vecs"] for rec in mixed_cache["records"] if len(rec["vecs"]) > 0]
    sample_vecs = np.concatenate(sample_vecs_list, axis=0) if sample_vecs_list else np.empty((0, 2048), dtype=np.float32)
    sample_yfeats = None
    sample_yscales = None
    if need_yolo_feats:
        yf_list = [rec["yolo_feats"] for rec in mixed_cache["records"] if len(rec["yolo_feats"]) > 0]
        ys_list = [rec["yolo_scales"] for rec in mixed_cache["records"] if len(rec["yolo_scales"]) > 0]
        sample_yfeats = np.concatenate(yf_list, axis=0) if yf_list else np.empty((0, 80), dtype=np.float32)
        sample_yscales = np.concatenate(ys_list, axis=0) if ys_list else np.empty((0,), dtype=np.int32)

    for m in methods:
        id_results[m] = evaluate_method(id_cache, appliers[m], with_categories=False, conf_op=args.conf_op)
        mixed_results[m] = evaluate_method(mixed_cache, appliers[m], with_categories=True, conf_op=args.conf_op)
        chal_results[m] = evaluate_challenge(mixed_cache, chal_map, appliers[m], conf_op=args.conf_op)
        if m in scorers:
            ood_results[m] = collect_tp_and_ood_scores(id_cache, mixed_cache, appliers[m], conf_op=args.conf_op)
            if m in yolo_internal_set and sample_yfeats is not None:
                latency_results[m] = benchmark_scoring_latency(
                    lambda x, s=scorers[m]: s.score_batch(x, sample_yscales[: len(x)]),
                    sample_yfeats,
                )
            else:
                latency_results[m] = benchmark_scoring_latency(scorers[m].score_batch, sample_vecs)

    print_comparison_table(
        f"ID TEST SET ({len(id_items)} images, {id_results[methods[0]]['total_gt']} GT wild_boar boxes)",
        id_results,
        methods,
    )
    print_comparison_table(
        f"MIXED TEST SET ({len(mixed_items)} images, {mixed_results[methods[0]]['total_gt']} GT wild_boar boxes)",
        mixed_results,
        methods,
    )
    print_category_table(mixed_results, methods)
    print_challenge_table(chal_results, methods)
    print_ood_ranking_table(ood_results, bank_sizes_mb, methods)

    if latency_results:
        print("\n" + "=" * 108)
        print("PER-CROP OOD SCORING LATENCY (ms/crop, single-crop calls)")
        print("=" * 108)
        for m, lat in latency_results.items():
            print(f"  {m:<18}: mean={lat['mean_ms']:.3f} ms | median={lat['median_ms']:.3f} ms | p95={lat['p95_ms']:.3f} ms | bank={bank_sizes_mb.get(m, 0.0):.2f} MB")

    thresholds = {m: float(scorers[m].tau) for m in scorers}
    if thresholds:
        print("\nThresholds:", ", ".join(f"{k}={v:.4f}" for k, v in thresholds.items()))

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "device": device,
            "conf_op": args.conf_op,
            "conf_min": args.conf_min,
            "methods": methods,
            "thresholds": thresholds,
            "bank_sizes_mb": bank_sizes_mb,
            "id_test": id_results,
            "mixed_test": mixed_results,
            "challenge_100": chal_results,
            "ood_ranking": ood_results,
            "latency_ms": latency_results,
        }
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to: {args.out_json}")


if __name__ == "__main__":
    main()
