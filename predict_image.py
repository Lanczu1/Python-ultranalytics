from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2

from src.plate_pipeline import (
    append_record,
    assess_plate_quality,
    configure_cpu_runtime,
    crop_plate,
    detect_plates_robust,
    describe_model_classes,
    draw_plate_boxes,
    load_image_from_path,
    load_yolo_model,
    looks_like_plate_model,
    recommended_padding_ratio,
)
from src.strict_plate_reader import (
    DEFAULT_PLATE_REGEX,
    UNSURE_PLATE,
    load_easyocr_reader,
    read_plate_strict,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "best.pt"
DEFAULT_OUTPUT_DIR = BASE_DIR / "static" / "results"
DEFAULT_RECORD_PATH = BASE_DIR / "records" / "plate_detections.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect and read a license plate from one image.")
    parser.add_argument("image", help="Path to a vehicle image.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="YOLOv8 plate model path.")
    parser.add_argument("--conf", type=float, default=0.30, help="YOLO detection confidence.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size.")
    parser.add_argument("--max-det", type=int, default=3, help="Maximum plates to detect.")
    parser.add_argument(
        "--plate-regex",
        default=DEFAULT_PLATE_REGEX,
        help="Strict regex that the final plate must match.",
    )
    parser.add_argument(
        "--min-ocr-confidence",
        type=float,
        default=0.60,
        help="Minimum EasyOCR confidence required for a valid plate.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Folder where result images will be saved.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print debug paths and quality notes.")
    return parser.parse_args()


@contextlib.contextmanager
def suppress_native_output():
    """Silence noisy native-library logs when the CLI should return only JSON."""

    sys.stdout.flush()
    sys.stderr.flush()
    old_stdout = os.dup(1)
    old_stderr = os.dup(2)

    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), 1)
            os.dup2(devnull.fileno(), 2)
            yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(old_stdout, 1)
        os.dup2(old_stderr, 2)
        os.close(old_stdout)
        os.close(old_stderr)


def main() -> None:
    args = parse_args()
    configure_cpu_runtime()

    image_path = Path(args.image)
    model_path = Path(args.model)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Train a model or place best.pt in models/."
        )

    image_bgr = load_image_from_path(image_path)
    model = load_yolo_model(model_path)
    if not looks_like_plate_model(model):
        class_names = ", ".join(describe_model_classes(model))
        raise ValueError(
            "The selected model does not look like a license plate detector. "
            f"Model classes: {class_names}"
        )

    detections = detect_plates_robust(
        model=model,
        image_bgr=image_bgr,
        confidence=args.conf,
        image_size=args.imgsz,
        max_detections=args.max_det,
    )

    if not detections:
        print(json.dumps({"plate": "UNSURE", "confidence": 0.0}, indent=2))
        append_record(
            DEFAULT_RECORD_PATH,
            {
                "date_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "image_filename": image_path.name,
                "plate_number": "NO_PLATE_DETECTED",
                "detection_confidence": 0.0,
                "ocr_confidence": 0.0,
                "status": "no_plate_detected",
            },
        )
        return

    quiet_context = contextlib.nullcontext() if args.verbose else suppress_native_output()
    plate_results: list[dict[str, object]] = []
    with quiet_context:
        reader = load_easyocr_reader()
        for index, detection in enumerate(detections, start=1):
            crop_bgr = crop_plate(
                image_bgr,
                detection.xyxy,
                padding_ratio=recommended_padding_ratio(detection.xyxy),
            )
            plate_quality = assess_plate_quality(detection.xyxy)

            try:
                ocr_result = read_plate_strict(
                    ocr_reader=reader,
                    plate_bgr=crop_bgr,
                    plate_regex=args.plate_regex,
                    minimum_confidence=args.min_ocr_confidence,
                    reject_tiny=True,
                )
                plate_text = ocr_result.plate
                best_guess_text = ocr_result.best_guess
                ocr_status = ocr_result.status
                processed_image = ocr_result.processed_image if ocr_result.processed_image is not None else crop_bgr
                ocr_confidence = ocr_result.confidence
            except Exception:
                plate_text = UNSURE_PLATE
                best_guess_text = ""
                ocr_status = "ocr_failed"
                processed_image = crop_bgr
                ocr_confidence = 0.0

            plate_results.append(
                {
                    "index": index,
                    "detection": detection,
                    "crop_bgr": crop_bgr,
                    "plate_quality": plate_quality,
                    "plate_text": plate_text,
                    "best_guess_text": best_guess_text,
                    "ocr_status": ocr_status,
                    "processed_image": processed_image,
                    "ocr_confidence": ocr_confidence,
                }
            )

    primary_result = plate_results[0]
    best_detection = primary_result["detection"]
    plate_quality = primary_result["plate_quality"]
    crop_bgr = primary_result["crop_bgr"]
    plate_text = primary_result["plate_text"]
    best_guess_text = primary_result["best_guess_text"]
    ocr_status = primary_result["ocr_status"]
    processed_image = primary_result["processed_image"]
    ocr_confidence = primary_result["ocr_confidence"]

    annotated_bgr = draw_plate_boxes(
        image_bgr,
        detections,
        plate_texts=[str(result["plate_text"]) for result in plate_results],
    )
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    annotated_path = output_dir / f"{run_id}_annotated.jpg"
    crop_path = output_dir / f"{run_id}_crop.jpg"
    processed_path = output_dir / f"{run_id}_processed.jpg"

    cv2.imwrite(str(annotated_path), annotated_bgr)
    cv2.imwrite(str(crop_path), crop_bgr)
    cv2.imwrite(str(processed_path), processed_image)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for result in plate_results:
        detection = result["detection"]
        append_record(
            DEFAULT_RECORD_PATH,
            {
                "date_time": timestamp,
                "image_filename": image_path.name,
                "plate_number": result["plate_text"],
                "detection_confidence": round(detection.confidence, 4),
                "ocr_confidence": round(float(result["ocr_confidence"]), 4),
                "status": result["ocr_status"],
            },
        )

    print(
        json.dumps(
            {
                "plate": plate_text,
                "confidence": round(float(ocr_confidence), 4),
                "plates": [
                    {
                        "index": result["index"],
                        "text": result["plate_text"],
                        "confidence": round(float(result["ocr_confidence"]), 4),
                        "status": result["ocr_status"],
                    }
                    for result in plate_results
                ],
            },
            indent=2,
        )
    )
    if args.verbose:
        if plate_text == "UNSURE" and best_guess_text:
            print(f"Best OCR guess, not trusted: {best_guess_text}")
        print(f"Detection confidence: {best_detection.confidence:.2%}")
        print(f"OCR confidence: {float(ocr_confidence):.2%}")
        print(f"OCR status: {ocr_status}")
        print(
            "Plate box quality: "
            f"{plate_quality.status} ({plate_quality.box_width}x{plate_quality.box_height}px)"
        )
        if plate_quality.status != "ok":
            print(f"Quality warning: {plate_quality.message}")
        if len(plate_results) > 1:
            print("Detected plates:")
            for result in plate_results:
                detection = result["detection"]
                print(
                    f"  Plate {result['index']}: {result['plate_text']} | "
                    f"det={detection.confidence:.2%} | "
                    f"ocr={float(result['ocr_confidence']):.2%} | "
                    f"status={result['ocr_status']}"
                )
        print(f"Annotated image: {annotated_path}")
        print(f"Cropped plate: {crop_path}")
        print(f"Processed plate: {processed_path}")


if __name__ == "__main__":
    main()
