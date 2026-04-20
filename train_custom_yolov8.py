from __future__ import annotations

import argparse
import os
import shutil
from typing import Any

import torch
from ultralytics import YOLO

DATASET_CONFIG = os.path.join("data", "car_brands.yaml")
RUNS_DIR = os.path.join("runs", "detect")
RUN_NAME = "train"
TRAINED_WEIGHTS = os.path.join(RUNS_DIR, RUN_NAME, "weights", "best.pt")
MODEL_DIR = "models"
APP_MODEL_PATH = os.path.join(MODEL_DIR, "best.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 on the car brand dataset.")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--model-base", default="yolov8n.pt", help="Base YOLOv8 model or weights.")
    return parser.parse_args()


def print_gpu_info() -> None:
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        return

    print("GPU: CUDA not available, training will use CPU.")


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


def copy_best_weights() -> None:
    if not os.path.exists(TRAINED_WEIGHTS):
        print(f"Best weights not found at {TRAINED_WEIGHTS}; nothing copied.")
        return

    os.makedirs(MODEL_DIR, exist_ok=True)
    shutil.copy2(TRAINED_WEIGHTS, APP_MODEL_PATH)
    print(f"Copied best weights to {APP_MODEL_PATH}")


def main() -> None:
    args = parse_args()

    if not os.path.exists(DATASET_CONFIG):
        raise FileNotFoundError(
            f"Dataset config not found: {DATASET_CONFIG}. Run prepare_dataset.py first."
        )

    print_gpu_info()
    print("Starting YOLOv8 car brand training...")

    model = YOLO(args.model_base)
    metrics = model.train(
        data=DATASET_CONFIG,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=RUNS_DIR,
        name=RUN_NAME,
        exist_ok=True,
    )

    copy_best_weights()

    map50 = get_nested_metric(metrics, ["box", "map50"])
    map50_95 = get_nested_metric(metrics, ["box", "map"])
    print(f"Final mAP50: {format_metric(map50)}")
    print(f"Final mAP50-95: {format_metric(map50_95)}")
    print("Training finished.")


if __name__ == "__main__":
    main()
