"""Model B veri hazırlama ve kontrol giriş noktası."""
# Model B veri kümesini doğrular, raporlar ve gerekirse temiz kopya hazırlar.
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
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


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def image_files(root):
    return sorted(p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def _split_files(dataset, split):
    return image_files(Path(dataset) / "images" / split)


def _label_for(image, dataset, split):
    return Path(dataset) / "labels" / split / f"{Path(image).stem}.txt"


def validate_dataset(dataset: Path, names: dict[str, str]) -> dict[str, Any]:
    names = {str(key): value for key, value in names.items()}
    report = {"dataset": str(dataset), "splits": {}, "duplicates": [], "cross_dataset": []}
    seen = defaultdict(list)
    for split in ("train", "val", "test"):
        images = _split_files(dataset, split); classes = Counter(); boxes = empty = 0
        missing_labels = []; bad_labels = []
        for image in images:
            label = _label_for(image, dataset, split)
            if not label.exists(): missing_labels.append(str(image.relative_to(dataset))); continue
            lines = [line.strip() for line in label.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
            if not lines: empty += 1
            for line_number, line in enumerate(lines, 1):
                fields = line.split(); valid = len(fields) == 5
                if valid:
                    try:
                        class_id = str(int(fields[0])); values = [float(value) for value in fields[1:]]
                        valid = class_id in names and all(0 <= value <= 1 for value in values)
                    except ValueError: valid = False
                if not valid: bad_labels.append(f"{label.relative_to(dataset)}:{line_number}")
                else: classes[class_id] += 1; boxes += 1
            seen[sha256_file(image)].append({"split": split, "image": str(image.relative_to(dataset))})
        report["splits"][split] = {"images": len(images), "boxes": boxes, "empty_images": empty,
            "classes": dict(sorted(classes.items())), "missing_labels": missing_labels, "bad_labels": bad_labels}
    report["duplicates"] = [items for items in seen.values() if len({item["split"] for item in items}) > 1]
    report["valid"] = not report["duplicates"] and all(not values["missing_labels"] and not values["bad_labels"] for values in report["splits"].values())
    return report


def clean_copy(source: Path, destination: Path, names: dict[str, str]):
    names = {str(key): value for key, value in names.items()}
    if destination.exists(): raise FileExistsError(f"Temiz veri seti zaten var: {destination}")
    destination.mkdir(parents=True)
    for split in ("train", "val", "test"):
        (destination / "images" / split).mkdir(parents=True); (destination / "labels" / split).mkdir(parents=True)
    kept_hashes = {}; removed = []
    for split in ("train", "val", "test"):
        for image in _split_files(source, split):
            digest = sha256_file(image)
            if digest in kept_hashes:
                removed.append({"split": split, "image": str(image.relative_to(source)), "duplicate_of": kept_hashes[digest], "sha256": digest}); continue
            shutil.copy2(image, destination / "images" / split / image.name)
            source_label = _label_for(image, source, split)
            if source_label.exists(): shutil.copy2(source_label, destination / "labels" / split / f"{image.stem}.txt")
            kept_hashes[digest] = f"{split}/{image.name}"
    (destination / "data.yaml").write_text("train: images/train\nval: images/val\ntest: images/test\nnames:\n" + "\n".join(f"  {key}: {value}" for key, value in names.items()) + "\n", encoding="utf-8")
    report = validate_dataset(destination, names); report["source"] = str(source); report["removed"] = removed
    write_json(destination / "integrity_report.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Model B data and optionally create a clean copy.")
    parser.add_argument("--model", choices=("b",), default="b")
    parser.add_argument("--clean-model-b", action="store_true")
    args = parser.parse_args(argv)
    config = load_config("configs/model_b.yaml"); dataset = project_path(config["data"]).parent
    report = validate_dataset(dataset, config["classes"])
    print(f"B: {dataset}"); print(f"  valid={report['valid']} duplicates={len(report['duplicates'])}")
    for split, values in report["splits"].items(): print(f"  {split}: images={values['images']} boxes={values['boxes']} empty={values['empty_images']}")
    write_json(project_path("results/experiments") / "dataset_b_audit.json", report)
    if args.clean_model_b:
        destination = project_path("data/prepared/v0.3_multispecies_demo_clean_v2")
        clean = clean_copy(dataset, destination, config["classes"]); print(f"  clean_copy={destination} removed={len(clean['removed'])} valid={clean['valid']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
