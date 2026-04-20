from __future__ import annotations

import argparse
import os
from typing import Any, Optional

from ultralytics import YOLO

CAR_DETECTOR_MODEL = "yolov8n.pt"
BRAND_MODEL_PATH = os.path.join("models", "best.pt")
DEFAULT_OUTPUT_PATH = os.path.join("static", "results", "prediction.jpg")
VEHICLE_CLASS_IDS = {2, 5, 7}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run two-stage car brand prediction.")
    parser.add_argument("image", help="Image path to process.")
    parser.add_argument("--model", default=BRAND_MODEL_PATH, help="Brand model weights.")
    parser.add_argument("--conf", type=float, default=0.10, help="Confidence threshold.")
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        help="Annotated output image path.",
    )
    parser.add_argument(
        "--skip-stage1",
        action="store_true",
        help="Skip generic car detection and run the brand model directly.",
    )
    return parser.parse_args()


def has_vehicle_detection(result: Any) -> bool:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return False

    for box in boxes:
        if box.cls is None:
            continue

        class_id = int(box.cls[0].item())
        if class_id in VEHICLE_CLASS_IDS:
            return True

    return False


def collect_top_detection(result: Any) -> Optional[dict[str, Any]]:
    boxes = getattr(result, "boxes", None)
    names = getattr(result, "names", {})
    if boxes is None or len(boxes) == 0:
        return None

    top_box = max(boxes, key=lambda box: float(box.conf[0].item()) if box.conf is not None else 0.0)
    class_id = int(top_box.cls[0].item()) if top_box.cls is not None else -1
    confidence = float(top_box.conf[0].item()) if top_box.conf is not None else 0.0
    coordinates = [round(float(value), 2) for value in top_box.xyxy[0].tolist()]

    return {
        "brand": names.get(class_id, f"class_{class_id}"),
        "confidence": round(confidence, 2),
        "box": coordinates,
    }


def run_stage1(image_path: str, confidence: float) -> bool:
    car_detector = YOLO(CAR_DETECTOR_MODEL)
    car_results = car_detector.predict(source=image_path, conf=confidence, save=False)
    return has_vehicle_detection(car_results[0])


def run_stage2(image_path: str, model_path: str, confidence: float, output_path: str) -> bool:
    if not os.path.exists(model_path):
        print(f"Brand model not found: {model_path}")
        print("Train the brand model first so models/best.pt is available.")
        return False

    brand_classifier = YOLO(model_path)
    brand_results = brand_classifier.predict(source=image_path, conf=confidence, save=False)
    brand_result = brand_results[0]
    top_detection = collect_top_detection(brand_result)

    if top_detection is None:
        print("[Stage 2] Brand: NONE  Confidence: 0.00  Box: []")
        return False

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    brand_result.save(filename=output_path)

    print(
        "[Stage 2] "
        f"Brand: {top_detection['brand']}  "
        f"Confidence: {top_detection['confidence']:.2f}  "
        f"Box: {top_detection['box']}"
    )
    print(f"Saved result: {output_path}")
    return True


def main() -> None:
    args = parse_args()

    if not os.path.exists(args.image):
        raise FileNotFoundError(f"Image not found: {args.image}")

    if args.skip_stage1:
        print("[Stage 1] Car detected: SKIPPED")
        run_stage2(args.image, args.model, args.conf, args.output)
        return

    car_detected = run_stage1(args.image, args.conf)
    print(f"[Stage 1] Car detected: {'YES' if car_detected else 'NO'}")

    if not car_detected:
        print("[Stage 2] Skipped because no car was detected.")
        return

    run_stage2(args.image, args.model, args.conf, args.output)


if __name__ == "__main__":
    main()
