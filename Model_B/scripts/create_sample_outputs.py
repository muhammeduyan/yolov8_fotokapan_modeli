"""Model B için kalıcı OOD kapalı/açık örnek görselleri üretir."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
CLASS_NAMES = {0: "wild_boar", 1: "wild_goat", 2: "equus_quagga", 3: "loxodonta_africana"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def select_samples(dataset_root: Path) -> list[tuple[Path, str, str]]:
    image_dir = dataset_root / "images" / "test"
    label_dir = dataset_root / "labels" / "test"
    selected: list[tuple[Path, str, str]] = []
    for class_id, class_name in CLASS_NAMES.items():
        candidates = []
        for image in sorted(image_dir.iterdir()):
            if image.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            label = label_dir / f"{image.stem}.txt"
            if not label.is_file():
                continue
            if any(line.split() and int(line.split()[0]) == class_id for line in label.read_text(encoding="utf-8").splitlines()):
                candidates.append(image)
        selected.extend((image, dataset_root.name, class_name) for image in candidates[:2])

    empty = []
    for image in sorted(image_dir.iterdir()):
        if image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = label_dir / f"{image.stem}.txt"
        if label.is_file() and not label.read_text(encoding="utf-8").strip():
            empty.append(image)
    selected.extend((image, dataset_root.name, "empty") for image in empty[:2])
    if len(selected) != 10:
        raise RuntimeError(f"10 örnek seçilemedi; bulunan örnek sayısı: {len(selected)}")
    return selected


def visualization_style(image_size):
    width, height = image_size
    line_width = max(4, int(round(min(width, height) / 500)))
    font_size = max(20, int(round(min(width, height) / 120)))
    font_path = Path("C:/Windows/Fonts/arialbd.ttf")
    font = ImageFont.truetype(str(font_path), font_size) if font_path.is_file() else ImageFont.load_default()
    return line_width, font


def draw_box(draw: ImageDraw.ImageDraw, box, label: str, color: str, line_width: int, font) -> None:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
    left, top, right, bottom = draw.textbbox((x1, y1), label, font=font)
    text_height = bottom - top
    label_y = y1 - text_height - line_width
    if label_y < 0:
        label_y = y1
    left, top, right, bottom = draw.textbbox((x1, label_y), label, font=font)
    draw.rectangle((left - line_width, top - line_width, right + line_width, bottom + line_width), fill=color)
    draw.text((x1, label_y), label, fill="white", font=font)


def annotate_ood(image_path: Path, records: list[dict], output_path: Path) -> None:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    line_width, font = visualization_style(image.size)
    for record in records:
        decision = record["decision"]
        color = {"KNOWN": "#16803c", "REVIEW": "#d97706", "UNKNOWN": "#b91c1c"}[decision]
        label = f"{record['candidate']} {record['detector_confidence']:.2f} {decision}"
        draw_box(draw, record["xyxy"], label, color, line_width, font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=95)


def annotate_yolo(runtime, image_path: Path, output_path: Path) -> None:
    """Use Ultralytics' own plot() so the OOD-off view matches YOLO output."""
    import cv2

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
    result = runtime.detector.predict(source=bgr, device=runtime.device, verbose=False, save=False,
                                      **__import__("src.ood", fromlist=["DETECTOR_CONFIG"]).DETECTOR_CONFIG)[0]
    line_width, font = visualization_style(image.size)
    plotted = result.plot(line_width=line_width, font_size=font.size if hasattr(font, "size") else None,
                          labels=True, conf=True, boxes=True)
    Image.fromarray(cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)).save(output_path, quality=95)


def main() -> int:
    parser = argparse.ArgumentParser(description="Model B için 10 kalıcı örnek tahmin çıktısı üretir.")
    parser.add_argument("--dataset", required=True, help="clean_v2 test veri kümesinin yolu")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="outputs")
    args = parser.parse_args()

    from src.ood import SimpleFusionRuntime

    dataset_root = resolve(args.dataset)
    output_root = resolve(args.output)
    samples = select_samples(dataset_root)
    runtime = SimpleFusionRuntime(args.device)
    rows = []
    for index, (image_path, dataset_name, ground_truth) in enumerate(samples, 1):
        analysis = runtime.analyze(image_path)
        records = analysis["records"]
        stem = f"sample_{index:02d}_{ground_truth}"
        annotate_yolo(runtime, image_path, output_root / "ood_off" / f"{stem}.jpg")
        annotate_ood(image_path, records, output_root / "ood_on" / f"{stem}.jpg")
        off = "; ".join(f"{r['detector_class']} ({r['detector_confidence']:.3f})" for r in records) or "tespit yok"
        on = "; ".join(f"{r['candidate']} / {r['decision']} ({r['detector_confidence']:.3f})" for r in records) or "tespit yok"
        decisions = ", ".join(r["decision"] for r in records) or "tespit yok"
        note = "Boş fotokapan görüntüsü." if ground_truth == "empty" else f"{ground_truth} sınıfından örnek. OOD kararları: {decisions}."
        rows.append({"sira_no": index, "kaynak_goruntu": str(image_path), "veri_seti": dataset_name,
                     "gercek_sinif": ground_truth, "ood_kapali_tahmin": off,
                     "ood_kapali_confidence": "; ".join(f"{r['detector_confidence']:.3f}" for r in records) or "",
                     "ood_acik_yolo_tahmini": on, "ood_acik_final_karar": decisions,
                     "ood_acik_final_sinif": "; ".join(r["candidate"] for r in records) or "",
                     "not": note})

    csv_path = output_root / "sample_summary.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    readme = ["# Model B örnek tahminleri", "", "Aynı 10 clean_v2 test görüntüsü OOD kapalı ve simple_fusion OOD açık olarak işlendi.", ""]
    for row in rows:
        readme.append(f"## {row['sira_no']:02d} — {row['gercek_sinif']}")
        readme.append(f"Kaynak: `{row['kaynak_goruntu']}`")
        readme.append(f"OOD kapalı: {row['ood_kapali_tahmin']}")
        readme.append(f"OOD açık: {row['ood_acik_yolo_tahmini']}")
        readme.append(f"Not: {row['not']}")
        readme.append("")
    (output_root / "README_samples.md").write_text("\n".join(readme), encoding="utf-8")
    print(f"samples={len(rows)} output={output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
