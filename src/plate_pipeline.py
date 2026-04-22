from __future__ import annotations

import csv
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class PlateDetection:
    """One detected license plate bounding box."""

    xyxy: tuple[int, int, int, int]
    confidence: float
    class_name: str


@dataclass(frozen=True)
class PlateQuality:
    """Simple quality signal for explaining OCR reliability to users."""

    status: str
    message: str
    box_width: int
    box_height: int


def configure_cpu_runtime(preferred_threads: Optional[int] = None) -> None:
    """Keep CPU inference responsive on 8 GB RAM machines."""

    cpu_count = os.cpu_count() or 2
    thread_count = preferred_threads or max(1, min(6, cpu_count - 1))
    os.environ.setdefault("OMP_NUM_THREADS", str(thread_count))
    os.environ.setdefault("MKL_NUM_THREADS", str(thread_count))
    yolo_config_dir = Path(tempfile.gettempdir()) / "Ultralytics"
    yolo_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_config_dir))
    cv2.setNumThreads(thread_count)

    try:
        import torch

        torch.set_num_threads(thread_count)
    except Exception:
        pass


def ensure_project_folders(paths: Iterable[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def safe_filename(filename: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(filename).name).strip("._")
    return cleaned or "uploaded_image.jpg"


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def load_image_from_bytes(file_bytes: bytes) -> np.ndarray:
    image_array = np.frombuffer(file_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("The uploaded file is not a readable image.")
    return image_bgr


def load_image_from_path(image_path: Path) -> np.ndarray:
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")
    return image_bgr


def load_yolo_model(model_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(f"YOLO model not found: {model_path}")

    from ultralytics import YOLO

    return YOLO(str(model_path))


def describe_model_classes(model) -> list[str]:
    names = getattr(model, "names", {}) or {}
    if isinstance(names, dict):
        return [str(name) for _, name in sorted(names.items())]
    return [str(name) for name in names]


def looks_like_plate_model(model) -> bool:
    """Avoid accidentally using a vehicle/brand model as the plate detector."""

    class_names = [name.lower().replace("-", "_").replace(" ", "_") for name in describe_model_classes(model)]
    plate_words = ("plate", "number_plate", "license_plate", "licence_plate")
    if any(any(word in class_name for word in plate_words) for class_name in class_names):
        return True

    return len(class_names) == 1


def get_sample_images(sample_dirs: Iterable[Path], base_dir: Path) -> list[str]:
    samples: list[str] = []
    for sample_dir in sample_dirs:
        if not sample_dir.exists():
            continue

        for image_path in sorted(sample_dir.iterdir()):
            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append(str(image_path.relative_to(base_dir)))

    return samples[:120]


def detect_plates(
    model,
    image_bgr: np.ndarray,
    confidence: float = 0.30,
    image_size: int = 640,
    max_detections: int = 3,
    iou: float = 0.45,
) -> list[PlateDetection]:
    """Run YOLO detection and return plate boxes sorted by confidence."""

    results = model.predict(
        source=image_bgr,
        conf=confidence,
        imgsz=image_size,
        iou=iou,
        max_det=max_detections,
        device="cpu",
        half=False,
        verbose=False,
    )
    result = results[0]
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    names = getattr(result, "names", {}) or {}
    detections: list[PlateDetection] = []
    image_height, image_width = image_bgr.shape[:2]

    for box in boxes:
        xyxy_float = box.xyxy[0].detach().cpu().numpy().tolist()
        x1, y1, x2, y2 = [int(round(value)) for value in xyxy_float]
        x1, y1, x2, y2 = clip_xyxy((x1, y1, x2, y2), image_width, image_height)

        if x2 <= x1 or y2 <= y1:
            continue

        class_id = int(box.cls[0].item()) if box.cls is not None else 0
        class_name = str(names.get(class_id, "number_plate"))
        box_confidence = float(box.conf[0].item()) if box.conf is not None else 0.0
        detections.append(
            PlateDetection(
                xyxy=(x1, y1, x2, y2),
                confidence=box_confidence,
                class_name=class_name,
            )
        )

    return sorted(detections, key=lambda detection: detection.confidence, reverse=True)


def detect_plates_robust(
    model,
    image_bgr: np.ndarray,
    confidence: float = 0.25,
    image_size: int = 640,
    max_detections: int = 3,
) -> list[PlateDetection]:
    """Run a normal pass plus larger-image fallback for small or distant plates."""

    attempts: list[tuple[np.ndarray, int, float]] = [
        (image_bgr, image_size, confidence),
    ]

    image_height, image_width = image_bgr.shape[:2]
    small_image = max(image_height, image_width) < 700
    fallback_confidence = max(0.08, confidence * 0.65)

    if small_image or image_size < 768:
        attempts.append((image_bgr, max(768, image_size), fallback_confidence))

    if small_image:
        attempts.append((enhance_for_detection(image_bgr), 960, fallback_confidence))
        attempts.append((image_bgr, 1024, max(0.05, fallback_confidence * 0.75)))

    all_detections: list[PlateDetection] = []
    for attempt_image, attempt_size, attempt_confidence in attempts:
        detections = detect_plates(
            model=model,
            image_bgr=attempt_image,
            confidence=attempt_confidence,
            image_size=attempt_size,
            max_detections=max_detections,
        )
        all_detections.extend(detections)

        if detections and not needs_high_detail_pass(detections[0].xyxy):
            break

    return deduplicate_detections(all_detections)[:max_detections]


def enhance_for_detection(image_bgr: np.ndarray) -> np.ndarray:
    """Light contrast/sharpness boost used only for fallback detection."""

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    boosted_lightness = clahe.apply(lightness)
    boosted = cv2.merge((boosted_lightness, channel_a, channel_b))
    boosted_bgr = cv2.cvtColor(boosted, cv2.COLOR_LAB2BGR)
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    return cv2.filter2D(boosted_bgr, ddepth=-1, kernel=sharpen_kernel)


def needs_high_detail_pass(xyxy: tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = xyxy
    return (x2 - x1) < 70 or (y2 - y1) < 18


def deduplicate_detections(
    detections: list[PlateDetection],
    iou_threshold: float = 0.55,
) -> list[PlateDetection]:
    kept: list[PlateDetection] = []

    for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
        if all(box_iou(detection.xyxy, kept_detection.xyxy) < iou_threshold for kept_detection in kept):
            kept.append(detection)

    return kept


def box_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_width = max(0, inter_x2 - inter_x1)
    inter_height = max(0, inter_y2 - inter_y1)
    intersection = inter_width * inter_height
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def clip_xyxy(
    xyxy: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = xyxy
    return (
        max(0, min(x1, image_width - 1)),
        max(0, min(y1, image_height - 1)),
        max(0, min(x2, image_width - 1)),
        max(0, min(y2, image_height - 1)),
    )


def crop_plate(
    image_bgr: np.ndarray,
    xyxy: tuple[int, int, int, int],
    padding_ratio: float = 0.10,
) -> np.ndarray:
    """Crop a detected plate with a little padding around the YOLO box."""

    x1, y1, x2, y2 = xyxy
    box_width = max(1, x2 - x1)
    box_height = max(1, y2 - y1)
    pad_x = int(box_width * padding_ratio)
    pad_y = int(box_height * padding_ratio)
    image_height, image_width = image_bgr.shape[:2]

    padded_box = clip_xyxy(
        (x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y),
        image_width=image_width,
        image_height=image_height,
    )
    crop_x1, crop_y1, crop_x2, crop_y2 = padded_box
    return image_bgr[crop_y1:crop_y2, crop_x1:crop_x2].copy()


def recommended_padding_ratio(xyxy: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = xyxy
    width = x2 - x1
    height = y2 - y1

    if width < 45 or height < 14:
        return 0.35
    if width < 80 or height < 24:
        return 0.22
    return 0.12


def assess_plate_quality(xyxy: tuple[int, int, int, int]) -> PlateQuality:
    x1, y1, x2, y2 = xyxy
    width = max(0, x2 - x1)
    height = max(0, y2 - y1)

    if width < 45 or height < 14:
        return PlateQuality(
            status="tiny_plate",
            message=(
                "The detected plate is very small in the source image. OCR may miss "
                "characters; use a closer or higher-resolution image for reliable reading."
            ),
            box_width=width,
            box_height=height,
        )

    if width < 80 or height < 24:
        return PlateQuality(
            status="small_plate",
            message=(
                "The detected plate is small. The box is usable, but the OCR result "
                "should be manually checked."
            ),
            box_width=width,
            box_height=height,
        )

    return PlateQuality(
        status="ok",
        message="Plate crop has enough pixels for normal OCR.",
        box_width=width,
        box_height=height,
    )


def draw_plate_boxes(
    image_bgr: np.ndarray,
    detections: list[PlateDetection],
    plate_texts: Optional[list[str]] = None,
) -> np.ndarray:
    annotated = image_bgr.copy()
    colors = [(255, 190, 0), (0, 185, 255), (80, 220, 120), (230, 90, 210), (0, 120, 255)]

    for index, detection in enumerate(detections):
        x1, y1, x2, y2 = detection.xyxy
        color = colors[index % len(colors)]
        label_text = f"PLATE {index + 1}"
        if plate_texts and index < len(plate_texts) and plate_texts[index]:
            label_text = f"{label_text}: {plate_texts[index]}"
        label = f"{label_text} {detection.confidence:.2f}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        draw_label(annotated, label, x1, y1, color)

    return annotated


def draw_label(image_bgr: np.ndarray, label: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.62
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    label_y1 = max(0, y - text_height - baseline - 8)
    label_y2 = label_y1 + text_height + baseline + 8
    label_x2 = min(image_bgr.shape[1] - 1, x + text_width + 12)

    cv2.rectangle(image_bgr, (x, label_y1), (label_x2, label_y2), (0, 0, 0), -1)
    cv2.putText(
        image_bgr,
        label,
        (x + 6, label_y2 - baseline - 4),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def append_record(record_path: Path, record: dict[str, object]) -> None:
    record_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "date_time",
        "image_filename",
        "plate_number",
        "detection_confidence",
        "ocr_confidence",
        "status",
    ]
    write_header = not record_path.exists()

    with record_path.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({field: record.get(field, "") for field in fieldnames})
