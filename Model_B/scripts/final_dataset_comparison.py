"""Run the four final OOD on/off comparisons with the same Model B weights."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.ood import SimpleFusionRuntime  # noqa: E402

CLASS_NAMES = {0: "wild_boar", 1: "wild_goat", 2: "equus_quagga", 3: "loxodonta_africana"}
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return intersection / max(area_a + area_b - intersection, 1e-12)


def score(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "precision": precision, "recall": recall, "F1": f1}


def match(predictions, truth, threshold):
    used = set(); matched = set()
    for index, prediction in sorted(enumerate(predictions), key=lambda x: -x[1]["confidence"]):
        candidates = [(iou(prediction["box"], gt["box"]), j) for j, gt in enumerate(truth)
                      if j not in used and prediction["class_id"] == gt["class_id"]]
        best = max(candidates, default=(0.0, None))
        if best[0] >= threshold:
            used.add(best[1]); matched.add(index)
    return matched, used


def metrics(predictions, truth, threshold):
    tp = fp = fn = 0
    for image, gt in truth.items():
        pred = predictions.get(image, [])
        matched_pred, matched_gt = match(pred, gt, threshold)
        tp += len(matched_pred); fp += len(pred) - len(matched_pred); fn += len(gt) - len(matched_gt)
    return score(tp, fp, fn)


def average_precision(predictions, truth, class_id, threshold):
    total_gt = sum(sum(gt["class_id"] == class_id for gt in values) for values in truth.values())
    ranked = sorted((p["confidence"], image, p) for image, values in predictions.items() for p in values if p["class_id"] == class_id)
    used = defaultdict(set); tp = []; fp = []
    for _, image, prediction in ranked:
        candidates = [(iou(prediction["box"], gt["box"]), j) for j, gt in enumerate(truth[image])
                      if gt["class_id"] == class_id and j not in used[image]]
        best = max(candidates, default=(0.0, None))
        if best[0] >= threshold:
            used[image].add(best[1]); tp.append(1); fp.append(0)
        else:
            tp.append(0); fp.append(1)
    if not total_gt or not ranked:
        return 0.0
    import numpy as np
    cumulative_tp = np.cumsum(tp); cumulative_fp = np.cumsum(fp)
    recall = cumulative_tp / total_gt; precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-12)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.mean([envelope[recall >= point].max() if np.any(recall >= point) else 0.0 for point in np.linspace(0, 1, 101)]))


def map_metrics(predictions, truth):
    names = {}
    active_classes = [
        class_id for class_id in CLASS_NAMES
        if any(gt["class_id"] == class_id for values in truth.values() for gt in values)
    ]
    for class_id, name in CLASS_NAMES.items():
        values = [average_precision(predictions, truth, class_id, threshold) for threshold in np.arange(0.50, 1.00, 0.05)]
        names[name] = {"AP50": values[0], "mAP50-95": sum(values) / len(values)}
    divisor = max(1, len(active_classes))
    return {
        "mAP50": sum(names[CLASS_NAMES[c]]["AP50"] for c in active_classes) / divisor,
        "mAP50-95": sum(names[CLASS_NAMES[c]]["mAP50-95"] for c in active_classes) / divisor,
    }, names


def resolve_dataset(root):
    root = Path(root)
    image_candidates = [(root / "images" / "test", root / "labels" / "test"),
                        (root / "images" / "resim", root / "labels" / "labels"),
                        (root / "images", root / "labels")]
    for images, labels in image_candidates:
        if images.is_dir() and labels.is_dir():
            return images, labels, f"{images.relative_to(root)} + {labels.relative_to(root)}"
    raise FileNotFoundError(f"Could not resolve image/label folders under {root}")


def load_dataset(root, forced_class=None):
    image_dir, label_dir, layout = resolve_dataset(root)
    images = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTS)
    labels = {p.stem: p for p in label_dir.glob("*.txt")}
    truth = {}; mismatches = []; class_counts = Counter(); gt_boxes = 0
    for image in images:
        with Image.open(image) as opened:
            width, height = opened.size
        label = labels.get(image.stem)
        if label is None:
            mismatches.append(f"missing_label:{image.name}"); continue
        values = []
        for line_number, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip(): continue
            fields = line.split()
            if len(fields) != 5:
                mismatches.append(f"bad_label:{label.name}:{line_number}"); continue
            class_id = int(fields[0]) if fields[0].isdigit() else -1
            if forced_class is not None: class_id = forced_class
            xc, yc, w, h = map(float, fields[1:])
            values.append({"class_id": class_id, "class_name": CLASS_NAMES.get(class_id, "unknown"),
                           "box": [(xc - w / 2) * width, (yc - h / 2) * height,
                                    (xc + w / 2) * width, (yc + h / 2) * height]})
            class_counts[class_id] += 1; gt_boxes += 1
        truth[image.name] = values
    extras = sorted(set(labels) - {p.stem for p in images})
    return {"root": str(root.resolve()), "image_dir": str(image_dir.resolve()), "label_dir": str(label_dir.resolve()),
            "layout": layout, "images": images, "truth": truth, "image_count": len(images),
            "label_count": len(labels), "gt_boxes": gt_boxes, "class_counts": dict(class_counts),
            "mismatches": mismatches, "extra_labels": extras}


def file_hashes(root):
    result = {}
    for path in Path(root).rglob("*"):
        if path.is_file() and path.suffix.lower() in EXTS:
            digest = hashlib.sha256(path.read_bytes()).hexdigest(); result.setdefault(digest, []).append(str(path))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-a-root", type=Path, default=PROJECT / "data/model_A_Dataset")
    parser.add_argument("--model-b-root", type=Path, required=True)
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROJECT / "results/experiments/final_dataset_comparison")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    datasets = {"model_a_dataset": load_dataset(args.model_a_root, forced_class=0), "model_b_clean_v2": load_dataset(args.model_b_root)}
    model_b_hashes = file_hashes(args.model_b_root); a_hashes = file_hashes(args.model_a_root)
    overlap = {"model_a_vs_model_b_clean": len(set(a_hashes) & set(model_b_hashes)),
               "model_a_vs_legacy_prepared": len(set(a_hashes) & set(file_hashes(args.legacy_root / "data/prepared/v0.3_multispecies_demo")))}

    runtime = SimpleFusionRuntime(args.device); results = []; per_class = []; detailed = []
    for dataset_name, data in datasets.items():
        for ood_enabled in (False, True):
            predictions = {}; clean_records = {}; total_seconds = 0.0
            for index, image in enumerate(data["images"], 1):
                started = time.perf_counter(); analysis = runtime.analyze(image); elapsed = time.perf_counter() - started
                total_seconds += elapsed if ood_enabled else analysis["timing"]["detector_seconds"]
                records = analysis["records"]
                if ood_enabled:
                    selected = [r for r in records if r["decision"] == "KNOWN"]
                else:
                    selected = records
                predictions[image.name] = [{"class_id": (next(k for k, v in CLASS_NAMES.items() if v == r["candidate"]) if ood_enabled else next((k for k, v in CLASS_NAMES.items() if v == r["detector_class"]), -1)),
                                            "class_name": (r["candidate"] if ood_enabled else r["detector_class"]),
                                              "box": r["xyxy"], "confidence": r["detector_confidence"]} for r in selected if (r["candidate"] in CLASS_NAMES.values() if ood_enabled else r["detector_class"] in CLASS_NAMES.values())]
                clean_records[image.name] = records
                if index % 50 == 0 or index == len(data["images"]): print(f"{dataset_name} ood={ood_enabled}: {index}/{len(data['images'])}", flush=True)
            s50 = metrics(predictions, data["truth"], 0.50); s75 = metrics(predictions, data["truth"], 0.75); maps, class_map = map_metrics(predictions, data["truth"])
            decisions = Counter(r["decision"] for values in clean_records.values() for r in values) if ood_enabled else Counter()
            rejected_correct = rejected_wrong = 0
            if ood_enabled:
                for image, records in clean_records.items():
                    raw_records = [r for r in records if r["detector_class"] in CLASS_NAMES.values()]
                    raw = [{"class_id": next(k for k, v in CLASS_NAMES.items() if v == r["detector_class"]), "class_name": r["detector_class"], "box": r["xyxy"], "confidence": r["detector_confidence"]} for r in raw_records]
                    for i, record in enumerate(raw_records):
                        if record["decision"] != "KNOWN":
                            pred = raw[i] if i < len(raw) else None
                            if pred and any(iou(pred["box"], gt["box"]) >= 0.50 and pred["class_id"] == gt["class_id"] for gt in data["truth"][image]): rejected_correct += 1
                            else: rejected_wrong += 1
            row = {"dataset": dataset_name, "ood": ood_enabled, **s50, "TP_IoU0.75": s75["TP"], "FP_IoU0.75": s75["FP"], "FN_IoU0.75": s75["FN"], "F1_IoU0.75": s75["F1"], **maps, "KNOWN": decisions["KNOWN"], "REVIEW": decisions["REVIEW"], "UNKNOWN": decisions["UNKNOWN"], "rejected_correct": rejected_correct, "rejected_wrong": rejected_wrong, "mean_seconds_per_image": total_seconds / len(data["images"])}
            results.append(row)
            for class_id, class_name in CLASS_NAMES.items():
                class_pred = {image: [p for p in values if p["class_id"] == class_id] for image, values in predictions.items()}; class_truth = {image: [g for g in values if g["class_id"] == class_id] for image, values in data["truth"].items()}; cs = metrics(class_pred, class_truth, 0.50)
                per_class.append({"dataset": dataset_name, "ood": ood_enabled, "class": class_name, **cs, "AP50": class_map[class_name]["AP50"], "mAP50-95": class_map[class_name]["mAP50-95"]})
            detailed.append({"dataset": dataset_name, "ood": ood_enabled, "image_count": len(data["images"]), "predictions": sum(len(v) for v in predictions.values()), "decisions": dict(decisions)})

    report = {"settings": {"confidence": 0.25, "nms_iou": 0.70, "gt_iou": [0.50, 0.75], "weights": str(PROJECT / "models/multispecies_v0.3_demo/best.pt"), "ood": "src/ood.py simple_fusion"}, "datasets": {k: {key: value for key, value in v.items() if key not in ("images", "truth")} for k, v in datasets.items()}, "hash_overlap": overlap, "results": results, "details": detailed, "method": "mAP is 101-point interpolated AP averaged over IoU thresholds 0.50..0.95 in steps of 0.05; OOD predictions retain YOLO confidence for ranking."}
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for filename, rows in (("metrics.csv", results), ("per_class.csv", per_class)):
        with (args.output / filename).open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); writer.writeheader(); writer.writerows(rows)
    lines = ["# Model B final veri kümesi karşılaştırması", "", "Aynı Model B YOLOv8n ağırlığı ve aynı confidence/NMS/GT eşikleri dört koşulda kullanıldı.", "", "## Sonuçlar", "", "| Veri | OOD | TP | FP | FN | Precision | Recall | F1 | mAP50 | mAP50-95 | sn/görüntü |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results: lines.append(f"| {r['dataset']} | {r['ood']} | {r['TP']} | {r['FP']} | {r['FN']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['F1']:.4f} | {r['mAP50']:.4f} | {r['mAP50-95']:.4f} | {r['mean_seconds_per_image']:.4f} |")
    lines += ["", "## Veri seti notları", "", f"Model A gerçek yerleşim: `{datasets['model_a_dataset']['layout']}`.", f"Model A görüntü={datasets['model_a_dataset']['image_count']}, etiket={datasets['model_a_dataset']['label_count']}, GT kutu={datasets['model_a_dataset']['gt_boxes']}.", f"Model B görüntü={datasets['model_b_clean_v2']['image_count']}, etiket={datasets['model_b_clean_v2']['label_count']}, GT kutu={datasets['model_b_clean_v2']['gt_boxes']}.", "Model A etiketleri değerlendirmede wild_boar=0 olarak eşlendi; veriler değiştirilmedi.", f"SHA256 görüntü kesişimleri: Model A/Model B={overlap['model_a_vs_model_b_clean']}, Model A/eski prepared={overlap['model_a_vs_legacy_prepared']}.", "KNN bankasının kaynak görüntü metadata'sı tam hash listesi sunmadığı için KNN bağımsızlığı kesin kanıtlanmamıştır.", "", "## Metrik yöntemi", "", "mAP, IoU 0.50–0.95 arasında 0.05 adımlı 101 noktalı interpolasyonlu AP ortalamasıdır. OOD açıkken yalnızca KNOWN kutular tahmine alınır; confidence sıralaması YOLO confidence değeridir."]
    (args.output / "comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
