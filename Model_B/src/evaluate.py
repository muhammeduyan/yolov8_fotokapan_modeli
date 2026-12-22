"""Model B YOLO değerlendirme giriş noktası."""
# Model B modelini test veri kümesinde değerlendirir ve metrikleri kaydeder.
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

PROJECT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def load_config(path):
    config_path = project_path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    config["_path"] = str(config_path)
    return config


def device_value(value):
    if value != "auto":
        return value
    try:
        import torch
        return 0 if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _empty_analysis(model: Any, data_yaml: Path, evaluation: dict[str, Any], device: str):
    dataset = data_yaml.parent
    image_root = dataset / "images" / evaluation.get("split", "test")
    label_root = dataset / "labels" / evaluation.get("split", "test")
    empty_images = []
    for image in sorted(image_root.glob("*")):
        if image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = label_root / f"{image.stem}.txt"
        if label.exists() and not label.read_text(encoding="utf-8-sig").strip():
            empty_images.append(image)
    false_images = false_boxes = 0
    for image in empty_images:
        result = model.predict(source=str(image), conf=evaluation.get("conf", 0.25),
            iou=evaluation.get("iou", 0.50), imgsz=evaluation.get("imgsz", 640),
            max_det=evaluation.get("max_det", 300), device=device_value(device), verbose=False, save=False)[0]
        count = len(result.boxes) if result.boxes is not None else 0
        false_boxes += count; false_images += int(count > 0)
    total = len(empty_images)
    return {"empty_images": total, "images_with_false_positive": false_images,
            "false_positive_boxes": false_boxes,
            "correct_rejection_rate": (1 - false_images / total) if total else None}


def _metric(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_metric(item) for item in value]
    return value


def evaluate(config_path: str, data_override: str | None = None, output: str | None = None, device: str = "auto") -> Path:
    config = load_config(config_path)
    from ultralytics import YOLO
    weights = project_path(config["weights"])
    data_argument = data_override or config["data"]
    data = project_path(data_argument)
    if not weights.is_file(): raise FileNotFoundError(weights)
    if not data.is_file(): raise FileNotFoundError(data)
    evaluation = config["evaluation"]
    model = YOLO(str(weights))
    output_root = project_path(output or config.get("output_root", "results/experiments"))
    run_name = config["name"]; suffix = 2
    while (output_root / run_name).exists():
        run_name = f"{config['name']}_{suffix}"; suffix += 1
    metrics = model.val(data=str(data_argument), split=evaluation.get("split", "test"), imgsz=config["train"]["imgsz"],
        conf=evaluation.get("conf", 0.25), iou=evaluation.get("iou", 0.50), max_det=evaluation.get("max_det", 300),
        device=device_value(device), workers=0, plots=True, project=str(output_root), name=run_name, exist_ok=False)
    result = {"schema_version": 1, "model": config["name"], "config": str(project_path(config_path)),
        "weights": str(weights), "weights_sha256": sha256_file(weights), "data": str(data),
        "split": evaluation.get("split", "test"), "parameters": evaluation,
        "metrics": {"precision": _metric(metrics.box.mp), "recall": _metric(metrics.box.mr),
                     "mAP50": _metric(metrics.box.map50), "mAP50-95": _metric(metrics.box.map)},
        "per_class": {"precision": _metric(getattr(metrics.box, "p", [])), "recall": _metric(getattr(metrics.box, "r", [])),
                      "mAP50": _metric(getattr(metrics.box, "ap50", [])), "mAP50-95": _metric(getattr(metrics.box, "ap", []))},
        "names": {str(key): value for key, value in model.names.items()},
        "empty_image_analysis": _empty_analysis(model, data, evaluation, device),
        "save_dir": str(getattr(metrics, "save_dir", ""))}
    result_path = Path(getattr(metrics, "save_dir", project_path(output or "results/experiments"))) / "metrics.json"
    write_json(result_path, result)
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2)); print(f"results={result_path}")
    return result_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Model B on its declared test split.")
    parser.add_argument("--model", choices=("b",), default="b")
    parser.add_argument("--data", help="Optional data.yaml override.")
    parser.add_argument("--output")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    evaluate(f"configs/model_{args.model}.yaml", args.data, args.output, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
