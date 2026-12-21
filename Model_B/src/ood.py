"""Model B'nin tek ve sade OOD modülü.

Akış: YOLO kutusu -> BioCLIP embedding -> KNN/reference bank -> SpeciesNet
-> tek simple_fusion kararı. E2/E3/E4/E5-B zinciri bu teslim modülünün
parçası değildir.
"""
# YOLO tespitlerini BioCLIP, KNN ve SpeciesNet ile birleştirip OOD kararı üretir.
from __future__ import annotations

import hashlib
import csv
import json
import math
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "models/ood/e5b_v1"
BIOCLIP = ROOT / "bioclip"
YOLO_WEIGHTS = PROJECT / "models/multispecies_v0.3_demo/best.pt"
KNOWN_CLASSES = {"wild_boar", "wild_goat", "equus_quagga", "loxodonta_africana"}
CLASS_NAMES = ("wild_boar", "wild_goat", "equus_quagga", "loxodonta_africana")
DETECTOR_CONFIG = {"conf": 0.25, "iou": 0.70, "imgsz": 640, "max_det": 300, "quantize": None}

REQUIRED_FILES = {
    "yolo_weights": YOLO_WEIGHTS,
    "bioclip_config": BIOCLIP / "open_clip_config.json",
    "bioclip_weights": BIOCLIP / "open_clip_pytorch_model.bin",
    "reference_bank": ROOT / "reference_bank.npz",
    "speciesnet_info": ROOT / "speciesnet_model/info.json",
    "speciesnet_checkpoint": ROOT / "speciesnet_model/always_crop_99710272_22x8_v12_epoch_00148.pt",
    "speciesnet_labels": ROOT / "speciesnet_model/always_crop_99710272_22x8_v12_epoch_00148.labels.20260609.txt",
    "speciesnet_message": ROOT / "vendor/google/_upb/_message.pyd",
    "speciesnet_ml_dtypes": ROOT / "vendor/ml_dtypes/_ml_dtypes_ext.cp311-win_amd64.pyd",
    "speciesnet_onnx": ROOT / "vendor/onnx/onnx_cpp2py_export.cp311-win_amd64.pyd",
}


def require_runtime_assets():
    """Check required files and basic JSON/NPZ validity without hash gating."""
    missing = [name for name, path in REQUIRED_FILES.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Model B runtime files: " + ", ".join(missing))
    for name in ("bioclip_config", "speciesnet_info"):
        try:
            json.loads(REQUIRED_FILES[name].read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid Model B runtime metadata: {name}") from exc
    with np.load(REQUIRED_FILES["reference_bank"], allow_pickle=False) as bank:
        if bank["features"].ndim != 2 or bank["features"].shape[1] != 512:
            raise ValueError("Invalid KNN/reference bank shape")
    return {"required": [str(path.relative_to(PROJECT)) for path in REQUIRED_FILES.values()]}


def load_encoder(model_dir: Path, device: str):
    """Load the local BioCLIP model without network access."""
    import open_clip
    import torch
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        "local-dir:" + str(model_dir.resolve()), device=device)
    model.eval()
    return model, preprocess, device


def normalized(values):
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


class ReferenceBank:
    """Frozen BioCLIP bank and per-class KNN summaries."""
    def __init__(self, vectors, labels, k=5):
        self.vectors = normalized(vectors)
        self.labels = np.asarray(labels, dtype=str)
        self.classes = np.unique(self.labels)
        self.k = k
        prototypes, variances = [], []
        for name in self.classes:
            values = self.vectors[self.labels == name]
            if len(values) < max(k, 2):
                raise ValueError("Too few class references")
            prototypes.append(values.mean(axis=0))
            variance = values.var(axis=0)
            variances.append(.9 * variance + .1 * variance.mean() + 1e-6)
        self.prototypes = np.asarray(prototypes)
        self.variance = np.asarray(variances)
        self.fingerprint = hashlib.sha256(
            self.vectors.tobytes() + "\n".join(self.labels).encode()).hexdigest()

    def transform(self, vectors):
        query = normalized(vectors)
        features, predictions, raw = [], [], []
        prototypes = normalized(self.prototypes)
        for start in range(0, len(query), 128):
            x = query[start:start + 128]
            similarity = x @ self.vectors.T
            class_scores = np.stack([
                np.partition(similarity[:, self.labels == c], -self.k, axis=1)[:, -self.k:].mean(axis=1)
                for c in self.classes], axis=1)
            order = np.argsort(class_scores, axis=1)
            best, second = order[:, -1], order[:, -2]
            best_score = class_scores[np.arange(len(x)), best]
            second_score = class_scores[np.arange(len(x)), second]
            nn_ids = np.argsort(similarity, axis=1)[:, -10:]
            nn = np.take_along_axis(similarity, nn_ids, axis=1)
            vote = np.stack([(self.labels[nn_ids] == c).mean(axis=1) for c in self.classes], axis=1)
            entropy = -(vote * np.log(np.maximum(vote, 1e-8))).sum(axis=1)
            proto_cos = x @ prototypes.T
            mahal = np.stack([
                np.sqrt(np.mean((x - p) ** 2 / v, axis=1))
                for p, v in zip(self.prototypes, self.variance)], axis=1)
            summary = np.stack([
                best_score, second_score, best_score - second_score, nn[:, -1],
                nn[:, -5:].mean(axis=1), nn[:, -5], nn[:, -5:].std(axis=1),
                vote[np.arange(len(x)), best], entropy, proto_cos[np.arange(len(x)), best],
                np.sort(proto_cos, axis=1)[:, -1],
                np.sort(proto_cos, axis=1)[:, -1] - np.sort(proto_cos, axis=1)[:, -2],
                mahal[np.arange(len(x)), best], mahal.min(axis=1)], axis=1)
            features.append(np.concatenate([summary, 1 - class_scores, proto_cos, mahal], axis=1))
            predictions.extend(self.classes[best])
            raw.append(np.stack([np.clip(1 - best_score, 0, 2), best_score - second_score], axis=1))
        matrix = np.concatenate(features) if features else np.empty((0, 26), dtype=np.float32)
        if not np.isfinite(matrix).all():
            raise ValueError("Nonfinite KNN features")
        return matrix, np.array(predictions), {"distance": np.concatenate(raw)[:, 0], "margin": np.concatenate(raw)[:, 1]}


CATALOG = {"sus scrofa": "wild_boar", "capra aegagrus": "wild_goat",
           "equus quagga": "equus_quagga", "loxodonta africana": "loxodonta_africana"}


def interpret(label):
    parts = label.split(";")
    if len(parts) < 7:
        return {"status": "TAXON_GROUP", "catalog_class": None, "taxon": label}
    scientific = parts[4].strip().lower() + " " + parts[5].strip().lower()
    if scientific in CATALOG:
        return {"status": "IN_CATALOG", "catalog_class": CATALOG[scientific], "taxon": scientific}
    return {"status": "OUTSIDE_CATALOG", "catalog_class": None, "taxon": scientific}


class SpeciesNetOpinion:
    """SpeciesNet crop inference; the model is loaded once per runtime."""
    def __init__(self, device="cuda"):
        import torch
        sys.path.insert(0, str(ROOT / "vendor"))
        import onnx2torch  # noqa: F401
        torch.set_num_threads(2)
        info = json.loads((ROOT / "speciesnet_model/info.json").read_text(encoding="utf-8"))
        path = ROOT / "speciesnet_model" / info["classifier"]
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model = torch.load(path, map_location=self.device, weights_only=False).eval()
        self.labels = (ROOT / "speciesnet_model" / info["classifier_labels"]).read_text(encoding="utf-8").splitlines()

    def predict_batch(self, image, pixels_list, candidates):
        import torch
        import torchvision.transforms.functional as F
        if not pixels_list:
            return []
        tensors = []
        for pixels in pixels_list:
            crop = image.convert("RGB").crop(tuple(pixels))
            tensor = F.convert_image_dtype(F.pil_to_tensor(crop), torch.float32)
            tensor = F.resize(tensor, [480, 480], antialias=False)
            arr = F.convert_image_dtype(tensor, torch.uint8).permute(1, 2, 0).numpy()
            tensors.append(np.asarray(arr / 255., dtype=np.float32))
        batch = torch.from_numpy(np.stack(tensors, axis=0)).to(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            scores = torch.softmax(self.model(batch), dim=-1)
            values, indices = torch.topk(scores, 5, dim=-1)
        elapsed = (time.perf_counter() - started) / len(candidates)
        results = []
        for row, candidate in enumerate(candidates):
            labels = [self.labels[int(i)] for i in indices[row].cpu()]
            parsed = interpret(labels[0])
            results.append({**parsed, "raw_label": labels[0], "score": float(values[row, 0].cpu()),
                            "top5_labels": labels, "top5_scores": values[row].cpu().tolist(),
                            "agreement": parsed["catalog_class"] == candidate, "seconds": elapsed,
                            "device": self.device, "version": "4.0.3a", "verified_new_species": False})
        return results


class SimpleFusionPolicy:
    """Tek, sabit ve açıklanabilir KNOWN/REVIEW/UNKNOWN politikası."""
    KNN_KNOWN_DISTANCE = 0.2555461597442627
    KNN_UNKNOWN_DISTANCE = 0.26013439893722534
    KNN_MIN_MARGIN = 0.09915756583213803
    SPECIESNET_UNKNOWN_SCORE = 0.70
    YOLO_SUPPORT_CONFIDENCE = 0.50

    @classmethod
    def decide(cls, detector_class, detector_confidence, candidate, distance, margin, opinion):
        if candidate not in KNOWN_CLASSES:
            return "UNKNOWN", "candidate_outside_catalog"
        status = opinion.get("status") if opinion else None
        species_class = opinion.get("catalog_class") if opinion else None
        score = float(opinion.get("score", 0.0)) if opinion else 0.0
        knn_strong = distance <= cls.KNN_KNOWN_DISTANCE and margin >= cls.KNN_MIN_MARGIN
        knn_weak = distance > cls.KNN_UNKNOWN_DISTANCE or margin < cls.KNN_MIN_MARGIN
        species_exact = status == "IN_CATALOG" and species_class == candidate
        species_other = status == "IN_CATALOG" and species_class != candidate
        outside_strong = status == "OUTSIDE_CATALOG" and score >= cls.SPECIESNET_UNKNOWN_SCORE
        if knn_weak and outside_strong:
            return "UNKNOWN", "weak_knn_and_speciesnet_outside"
        if knn_strong and not species_other and not outside_strong:
            return "KNOWN", "strong_knn_without_serious_contradiction"
        if species_exact and (knn_strong or detector_confidence >= cls.YOLO_SUPPORT_CONFIDENCE):
            return "KNOWN", "speciesnet_agrees_with_candidate"
        if knn_strong and score < cls.SPECIESNET_UNKNOWN_SCORE:
            return "KNOWN", "low_speciesnet_confidence_does_not_veto"
        return "REVIEW", "insufficient_or_conflicting_evidence"


def pixel_box(xyxy, size):
    width, height = size
    if len(xyxy) != 4 or not all(math.isfinite(float(v)) for v in xyxy):
        raise ValueError("Invalid YOLO box")
    x1, y1, x2, y2 = xyxy
    result = [max(0, math.floor(x1)), max(0, math.floor(y1)), min(width, math.ceil(x2)), min(height, math.ceil(y2))]
    if not (result[0] < result[2] and result[1] < result[3]):
        raise ValueError("YOLO box has no visible pixels")
    return result


class SimpleFusionRuntime:
    """Gerçek YOLO -> BioCLIP -> KNN -> SpeciesNet çalışma zamanı."""
    def __init__(self, device="auto"):
        import torch
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; use --device cpu")
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        torch.manual_seed(42); torch.set_num_threads(2)
        with np.load(ROOT / "reference_bank.npz", allow_pickle=False) as data:
            self.bank = ReferenceBank(data["features"], data["labels"])
        self.detector = self.encoder = self.preprocess = self.speciesnet = None

    def detect(self, image, scratch):
        from ultralytics import YOLO
        if self.detector is None:
            self.detector = YOLO(str(YOLO_WEIGHTS))
        bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        result = self.detector.predict(source=bgr, device=self.device, verbose=False, save=False,
            save_txt=False, save_crop=False, augment=False, project=str(scratch), name="simple_detector", **DETECTOR_CONFIG)[0]
        boxes = []
        if result.boxes is not None:
            for index, (xyxy, confidence, cls) in enumerate(zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(), result.boxes.cls.cpu().tolist())):
                boxes.append({"detection_id": f"box_{index + 1:03d}", "xyxy": xyxy, "pixels": pixel_box(xyxy, image.size),
                              "detector_class": result.names[int(cls)], "detector_confidence": float(confidence)})
        return boxes

    def embed(self, image, pixels, batch_size=16):
        import torch
        if not pixels:
            return np.empty((0, 512), dtype=np.float32)
        if self.encoder is None:
            self.encoder, self.preprocess, _ = load_encoder(BIOCLIP, self.device)
        values = []
        with torch.inference_mode():
            for start in range(0, len(pixels), batch_size):
                tensor = torch.stack([self.preprocess(image.crop(box)) for box in pixels[start:start + batch_size]]).to(self.device)
                values.append(self.encoder.encode_image(tensor, normalize=True).float().cpu().numpy())
        return np.concatenate(values)

    def analyze(self, image_path):
        image_path = Path(image_path).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        started = time.perf_counter()
        with TemporaryDirectory(prefix="model_b_simple_fusion_") as temp:
            detector_started = time.perf_counter(); detections = self.detect(image, Path(temp))
            detector_seconds = time.perf_counter() - detector_started
            records = []; embed_seconds = knn_seconds = species_seconds = decision_seconds = 0.0
            if detections:
                embed_started = time.perf_counter(); vectors = self.embed(image, [d["pixels"] for d in detections]); embed_seconds = time.perf_counter() - embed_started
                knn_started = time.perf_counter(); _, candidates, raw = self.bank.transform(vectors); knn_seconds = time.perf_counter() - knn_started
                if self.speciesnet is None: self.speciesnet = SpeciesNetOpinion(device=self.device)
                species_started = time.perf_counter(); opinions = self.speciesnet.predict_batch(image, [d["pixels"] for d in detections], [str(c) for c in candidates]); species_seconds = time.perf_counter() - species_started
                decision_started = time.perf_counter()
                for i, (detection, candidate, opinion) in enumerate(zip(detections, candidates, opinions)):
                    decision, reason = SimpleFusionPolicy.decide(detection["detector_class"], detection["detector_confidence"], str(candidate), float(raw["distance"][i]), float(raw["margin"][i]), opinion)
                    records.append({**detection, "candidate": str(candidate), "knn_distance": float(raw["distance"][i]), "knn_margin": float(raw["margin"][i]), "speciesnet": opinion, "decision": decision, "decision_reason": reason})
                decision_seconds = time.perf_counter() - decision_started
        accepted = [r for r in records if r["decision"] == "KNOWN"]
        return {"input_path": str(image_path), "records": records, "predictions": [{"class_id": CLASS_NAMES.index(r["candidate"]), "class_name": r["candidate"], "box": r["xyxy"], "confidence": r["detector_confidence"]} for r in accepted], "timing": {"total_seconds": time.perf_counter() - started, "detector_seconds": detector_seconds, "embed_seconds": embed_seconds, "knn_seconds": knn_seconds, "speciesnet_seconds": species_seconds, "decision_seconds": decision_seconds}, "bank_fingerprint": self.bank.fingerprint}


def _output_font(size):
    from PIL import ImageFont
    for path in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _decision_color(decision):
    return {
        "KNOWN": (38, 170, 82),
        "REVIEW": (235, 145, 25),
        "UNKNOWN": (220, 48, 48),
    }.get(decision, (90, 90, 90))


def _record_text(record):
    speciesnet = record.get("speciesnet") or {}
    species_name = speciesnet.get("taxon") or speciesnet.get("raw_label") or "-"
    species_score = float(speciesnet.get("score", 0.0))
    return "\n".join((
        f"YOLO: {record['detector_class']} ({record['detector_confidence']:.2f})",
        f"KNN: {record['candidate']}",
        f"distance={record['knn_distance']:.4f} margin={record['knn_margin']:.4f}",
        f"SpeciesNet: {species_name} ({species_score:.2f})",
        f"DECISION: {record['decision']}",
        f"Reason: {record['decision_reason']}",
    ))


def _annotate_image(image_path, result, annotated_path):
    from PIL import ImageDraw

    image_path = Path(image_path).resolve()
    annotated_path = Path(annotated_path)
    annotated_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as source:
        annotated = source.convert("RGB")
    draw = ImageDraw.Draw(annotated)
    font = _output_font(max(16, min(24, annotated.width // 60)))
    small_font = _output_font(max(14, min(20, annotated.width // 72)))
    for record in result["records"]:
        x1, y1, x2, y2 = [int(round(value)) for value in record["xyxy"]]
        color = _decision_color(record["decision"])
        draw.rectangle((x1, y1, x2, y2), outline=color, width=max(3, annotated.width // 320))
        text = _record_text(record)
        bbox = draw.multiline_textbbox((0, 0), text, font=small_font, spacing=2)
        padding = 6
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        left = max(0, min(x1, annotated.width - text_width - 2 * padding))
        top = max(0, y1 - text_height - 2 * padding)
        panel = (left, top, left + text_width + 2 * padding, top + text_height + 2 * padding)
        draw.rounded_rectangle(panel, radius=5, fill=(20, 20, 20), outline=color, width=2)
        draw.multiline_text((left + padding, top + padding), text, font=small_font, fill=(255, 255, 255), spacing=2)
        draw.text((x1 + 4, y1 + 4), record["decision"], font=font, fill=color, stroke_width=2, stroke_fill=(0, 0, 0))
    annotated.save(annotated_path, quality=95)
    return annotated_path


def save_simple_fusion_artifacts(image_path, result, output_dir):
    """Persist the original image, per-box JSON and an annotated full image."""
    image_path = Path(image_path).resolve()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    original_path = output_dir / f"original_{image_path.name}"
    annotated_path = output_dir / f"prediction_{image_path.stem}.jpg"
    json_path = output_dir / "result.json"
    shutil.copy2(image_path, original_path)

    _annotate_image(image_path, result, annotated_path)

    persisted = dict(result)
    persisted["records"] = []
    for record in result["records"]:
        saved_record = dict(record)
        speciesnet = record.get("speciesnet") or {}
        saved_record["speciesnet_prediction"] = speciesnet.get("taxon") or speciesnet.get("raw_label")
        saved_record["speciesnet_confidence"] = float(speciesnet.get("score", 0.0))
        persisted["records"].append(saved_record)
    persisted["artifacts"] = {
        "original_image": str(original_path),
        "annotated_image": str(annotated_path),
        "json": str(json_path),
    }
    json_path.write_text(json.dumps(persisted, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return persisted


def _speciesnet_fields(record):
    opinion = record.get("speciesnet") or {}
    return {
        "speciesnet_class": opinion.get("catalog_class") or opinion.get("taxon") or opinion.get("raw_label"),
        "speciesnet_taxon": opinion.get("taxon"),
        "speciesnet_confidence": opinion.get("score"),
        "speciesnet_status": opinion.get("status"),
    }


def _detection_row(image_path, record=None):
    image_path = Path(image_path).resolve()
    if record is None:
        return {
            "source_image_name": image_path.name,
            "source_image_path": str(image_path),
            "detection_id": "",
            "box_number": "",
            "detection_status": "NO_DETECTION",
            "box_x1": "", "box_y1": "", "box_x2": "", "box_y2": "",
            "yolo_class": "", "yolo_confidence": "",
            "knn_candidate": "", "knn_distance": "", "knn_margin": "",
            "speciesnet_class": "", "speciesnet_taxon": "",
            "speciesnet_confidence": "", "speciesnet_status": "",
            "decision": "NO_DETECTION", "decision_reason": "no_yolo_detection",
        }
    species = _speciesnet_fields(record)
    x1, y1, x2, y2 = record["xyxy"]
    return {
        "source_image_name": image_path.name,
        "source_image_path": str(image_path),
        "detection_id": record["detection_id"],
        "box_number": record["detection_id"].replace("box_", ""),
        "detection_status": "DETECTION",
        "box_x1": x1, "box_y1": y1, "box_x2": x2, "box_y2": y2,
        "yolo_class": record["detector_class"],
        "yolo_confidence": record["detector_confidence"],
        "knn_candidate": record["candidate"],
        "knn_distance": record["knn_distance"],
        "knn_margin": record["knn_margin"],
        **species,
        "decision": record["decision"],
        "decision_reason": record["decision_reason"],
    }


def _run_metadata(runtime, device, run_id):
    policy = SimpleFusionPolicy
    return {
        "schema_version": 1,
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "runtime": "SimpleFusionRuntime",
        "models": {
            "yolo_weights": str(YOLO_WEIGHTS),
            "bioclip_directory": str(BIOCLIP),
            "reference_bank": str(ROOT / "reference_bank.npz"),
            "reference_bank_fingerprint": runtime.bank.fingerprint,
            "speciesnet_version": "4.0.3a",
        },
        "detector_config": dict(DETECTOR_CONFIG),
        "decision_thresholds": {
            "knn_known_distance": policy.KNN_KNOWN_DISTANCE,
            "knn_unknown_distance": policy.KNN_UNKNOWN_DISTANCE,
            "knn_min_margin": policy.KNN_MIN_MARGIN,
            "speciesnet_unknown_score": policy.SPECIESNET_UNKNOWN_SCORE,
            "yolo_support_confidence": policy.YOLO_SUPPORT_CONFIDENCE,
        },
    }


def save_simple_fusion_run(results, output_dir, runtime, device, run_id):
    """Save a complete multi-image Simple Fusion run without changing decisions."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("KNOWN", "REVIEW", "UNKNOWN", "NO_DETECTION", "visualizations"):
        (output_dir / name).mkdir(exist_ok=True)
    rows = []
    images = []
    for image_path, result in results:
        image_path = Path(image_path).resolve()
        annotated_path = output_dir / "visualizations" / f"{run_id}__{image_path.stem}.jpg"
        _annotate_image(image_path, result, annotated_path)
        records = result.get("records", [])
        image_entry = {
            "source_image_name": image_path.name,
            "source_image_path": str(image_path),
            "annotated_image": str(annotated_path),
            "records": records,
            "timing": result.get("timing", {}),
        }
        if not records:
            row = _detection_row(image_path)
            rows.append(row)
            shutil.copy2(annotated_path, output_dir / "NO_DETECTION" / annotated_path.name)
            image_entry["status"] = "NO_DETECTION"
        else:
            image_entry["status"] = "DETECTION"
            decisions = set()
            for record in records:
                row = _detection_row(image_path, record)
                rows.append(row)
                decisions.add(record["decision"])
            for decision in decisions:
                shutil.copy2(annotated_path, output_dir / decision / annotated_path.name)
        images.append(image_entry)

    fieldnames = list(rows[0]) if rows else list(_detection_row(Path("empty")))
    csv_path = output_dir / f"{run_id}.csv"
    json_path = output_dir / f"{run_id}.json"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    metadata = _run_metadata(runtime, device, run_id)
    payload = {**metadata, "output_dir": str(output_dir.resolve()), "image_count": len(images), "images": images, "detections": rows,
               "decision_counts": {decision: sum(1 for row in rows if row["decision"] == decision)
                                    for decision in ("KNOWN", "REVIEW", "UNKNOWN", "NO_DETECTION")}}
    payload["result_files"] = {"csv": str(csv_path.resolve()), "json": str(json_path.resolve())}
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload


__all__ = ["KNOWN_CLASSES", "SimpleFusionPolicy", "SimpleFusionRuntime", "ReferenceBank", "SpeciesNetOpinion", "require_runtime_assets", "save_simple_fusion_artifacts", "save_simple_fusion_run"]
