"""Tek görüntü veya klasör için Model B tahmini."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def load_config(path):
    with project_path(path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    config["_path"] = str(project_path(path))
    return config


def device_value(value):
    if value != "auto":
        return value
    import torch
    return 0 if torch.cuda.is_available() else "cpu"


def ordinary_predict(source, output, conf, device):
    from ultralytics import YOLO
    config = load_config("configs/model_b.yaml")
    weights = project_path(config["weights"])
    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = YOLO(str(weights))
    output = project_path(output)
    output.mkdir(parents=True, exist_ok=True)
    run_name = config["name"]
    suffix = 2
    while (output / run_name).exists():
        run_name = f"{config['name']}_{suffix}"
        suffix += 1
    results = model.predict(
        source=str(source), conf=conf, imgsz=config["train"]["imgsz"], max_det=300,
        device=device_value(device), save=True, project=str(output), name=run_name,
        exist_ok=False, verbose=False,
    )
    return results, output / run_name


def image_sources(source):
    source = Path(source)
    if source.is_file():
        return [source]
    files = sorted(
        path for path in source.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        raise ValueError(f"No supported images found in {source}")
    return files


def next_output_run(root):
    root.mkdir(parents=True, exist_ok=True)
    run_id = "results"
    suffix = 2
    while (root / f"{run_id}.csv").exists() or (root / f"{run_id}.json").exists():
        run_id = f"results_{suffix}"
        suffix += 1
    return root, run_id


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Predict one image or a folder with Model B.")
    parser.add_argument("source", type=Path)
    parser.add_argument("--model", choices=("b",), default="b")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=Path("results/predictions"))
    parser.add_argument("--ood", action="store_true", help="YOLO + BioCLIP + KNN + SpeciesNet kullan.")
    parser.add_argument("--ood-mode", choices=("simple",), default="simple", help="Simple Fusion OOD kararÄ±.")
    args = parser.parse_args(argv)
    source = args.source.resolve()
    if not source.exists():
        raise FileNotFoundError(source)

    if args.ood:
        from src.ood import SimpleFusionRuntime, save_simple_fusion_run

        sources = image_sources(source)
        output_root = project_path("outputs") if args.output == Path("results/predictions") else project_path(args.output)
        output_root, run_id = next_output_run(output_root)
        runtime = SimpleFusionRuntime(args.device)
        results = [(path, runtime.analyze(path)) for path in sources]
        payload = save_simple_fusion_run(results, output_root, runtime, runtime.device, run_id)
        counts = payload["decision_counts"]
        print(f"simple_fusion_images={len(sources)} output={output_root} run={run_id}")
        print(f"KNOWN={counts['KNOWN']} REVIEW={counts['REVIEW']} UNKNOWN={counts['UNKNOWN']} NO_DETECTION={counts['NO_DETECTION']}")
        return 0

    results, run_dir = ordinary_predict(source, args.output, args.conf, args.device)
    print(f"predictions={len(results)} output={run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
