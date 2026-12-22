"""Model B YOLO egitim giris noktasi."""

# Model B YOLO eğitimini config dosyasındaki ayarlarla başlatır.
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[1]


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Model B without overwriting an existing run.")
    parser.add_argument("--model", choices=("b",), default="b")
    parser.add_argument("--data", help="Optional data.yaml override.")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", help="New run name; required to avoid accidental overwrite.")
    args = parser.parse_args(argv)
    config = load_config(f"configs/model_{args.model}.yaml")
    data = project_path(args.data or config["data"])
    name = args.name or f"{config['name']}_new"
    run_root = project_path("runs/experiments")
    target = run_root / name
    if target.exists():
        raise FileExistsError(f"Run already exists; choose --name: {target}")
    from ultralytics import YOLO
    model = YOLO(str(project_path(config.get("base_model", "yolov8n.pt"))))
    train = config["train"]
    result = model.train(data=str(data), epochs=args.epochs or train["epochs"], batch=train["batch"], imgsz=train["imgsz"],
                         seed=train["seed"], deterministic=train["deterministic"], device=device_value(args.device),
                         workers=train["workers"], pretrained=train["pretrained"], optimizer=train["optimizer"],
                         lr0=train["lr0"], project=str(run_root), name=name, exist_ok=False, save=True, plots=True)
    print(f"run={result.save_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
