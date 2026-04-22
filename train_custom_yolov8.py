from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "dataset" / "Plate Detection" / "data.yaml"
DEFAULT_PROJECT = BASE_DIR / "runs" / "detect"
DEFAULT_RUN_NAME = "plate_detector_yolov8n_ryzen5"
DEFAULT_MODEL_DIR = BASE_DIR / "models"
APP_MODEL_PATH = DEFAULT_MODEL_DIR / "best.pt"
DEFAULT_THREADS = max(1, min(6, (os.cpu_count() or 2) - 1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a fast YOLOv8 license plate detector.")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="YOLO dataset YAML path.")
    parser.add_argument("--epochs", type=int, default=40, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=512, help="Training image size.")
    parser.add_argument("--batch", type=int, default=8, help="CPU-friendly batch size for 8 GB RAM.")
    parser.add_argument("--workers", type=int, default=2, help="Data-loader worker count.")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="CPU threads for PyTorch/OpenMP.")
    parser.add_argument("--device", default="cpu", help="Use cpu, 0, 1, etc.")
    parser.add_argument("--model-base", default="yolov8n.pt", help="Base YOLOv8 model.")
    parser.add_argument("--project", default=str(DEFAULT_PROJECT), help="Training output folder.")
    parser.add_argument("--name", default=DEFAULT_RUN_NAME, help="Training run name.")
    parser.add_argument("--patience", type=int, default=15, help="Early-stopping patience.")
    return parser.parse_args()


def configure_training_threads(thread_count: int) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", str(thread_count))
    os.environ.setdefault("MKL_NUM_THREADS", str(thread_count))
    torch.set_num_threads(thread_count)


def print_hardware_info(device: str) -> None:
    if device != "cpu" and torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        return

    print("Device: CPU")
    print("Tip: YOLOv8n with batch=8 and imgsz=512 is a good speed/accuracy starting point for 8 GB RAM.")


def copy_best_weights(project: Path, run_name: str) -> None:
    trained_weights = project / run_name / "weights" / "best.pt"
    if not trained_weights.exists():
        print(f"Best weights not found at {trained_weights}; nothing copied.")
        return

    DEFAULT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(trained_weights, APP_MODEL_PATH)
    print(f"Copied best weights to {APP_MODEL_PATH}")


def get_nested_metric(metrics: Any, path: list[str]) -> Any:
    current = metrics
    for name in path:
        if isinstance(current, dict):
            current = current.get(name)
        else:
            current = getattr(current, name, None)

        if current is None:
            return None

    return current


def format_metric(value: Any) -> str:
    if value is None:
        return "unavailable"

    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "unavailable"


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    project_path = Path(args.project)

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_path}")

    configure_training_threads(args.threads)
    print_hardware_info(args.device)
    print("Starting YOLOv8 license plate training...")

    model = YOLO(args.model_base)
    metrics = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(project_path),
        name=args.name,
        exist_ok=True,
        patience=args.patience,
        cache=False,
        amp=False,
    )

    copy_best_weights(project_path, args.name)

    map50 = get_nested_metric(metrics, ["box", "map50"])
    map50_95 = get_nested_metric(metrics, ["box", "map"])
    print(f"Final mAP50: {format_metric(map50)}")
    print(f"Final mAP50-95: {format_metric(map50_95)}")
    print("Training finished.")


if __name__ == "__main__":
    main()
