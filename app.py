from __future__ import annotations

import os
from typing import Any, Optional
from uuid import uuid4

from flask import Flask, flash, redirect, render_template, request, send_from_directory, url_for
from ultralytics import YOLO
from werkzeug.utils import secure_filename

UPLOAD_DIR = "uploads"
RESULT_DIR = os.path.join("static", "results")
MODEL_DIR = "models"
BRAND_MODEL_FILENAME = "best.pt"
BRAND_MODEL_PATH = os.path.join(MODEL_DIR, BRAND_MODEL_FILENAME)
BRAND_MODEL_DISPLAY_PATH = "models/best.pt"
CAR_DETECTOR_MODEL = "yolov8n.pt"
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}
DEFAULT_CONFIDENCE = 0.10
VEHICLE_CLASS_IDS = {2, 5, 7}
NO_CAR_MESSAGE = "No car detected in the uploaded image. Please upload a photo of a car."
BRAND_MODEL_MISSING_MESSAGE = (
    "A car was detected, but the brand model is missing. Train the model first so "
    "models/best.pt is available."
)
NO_BRAND_MESSAGE = (
    "A car was detected, but no supported brand was identified at the selected confidence."
)


def stage_context(
    stage1_status: str,
    stage1_state: str,
    stage2_status: str,
    stage2_state: str,
) -> dict[str, str]:
    return {
        "stage1_status": stage1_status,
        "stage1_state": stage1_state,
        "stage2_status": stage2_status,
        "stage2_state": stage2_state,
    }


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "dev-secret-change-me")
    app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    car_detector = YOLO(CAR_DETECTOR_MODEL)
    brand_model_path = resolve_brand_model_path()
    brand_classifier = YOLO(brand_model_path) if brand_model_path else None
    model_name = (
        os.path.basename(brand_model_path) if brand_model_path else BRAND_MODEL_DISPLAY_PATH
    )

    @app.route("/")
    def home() -> str:
        return render_template(
            "index.html",
            confidence_threshold=DEFAULT_CONFIDENCE,
            model_name=model_name,
            **stage_context(
                "Waiting for an image upload.",
                "idle",
                "Brand check starts after a vehicle is found.",
                "idle",
            ),
        )

    @app.route("/uploads/<path:filename>")
    def uploaded_file(filename: str):
        return send_from_directory(UPLOAD_DIR, filename)

    @app.route("/predict", methods=["POST"])
    def predict():
        uploaded = request.files.get("image")

        if uploaded is None or uploaded.filename == "":
            flash("Please choose an image file before running detection.")
            return redirect(url_for("home"))

        if not is_allowed_file(uploaded.filename):
            flash("Unsupported file type. Please upload JPG, PNG, BMP, or WEBP.")
            return redirect(url_for("home"))

        confidence = parse_confidence(request.form.get("confidence"))
        upload_name = build_unique_filename(uploaded.filename)
        upload_path = os.path.join(UPLOAD_DIR, upload_name)
        uploaded.save(upload_path)
        original_image = url_for("uploaded_file", filename=upload_name)

        car_results = car_detector.predict(source=upload_path, conf=confidence, save=False)
        car_detected = has_vehicle_detection(car_results[0])
        if not car_detected:
            return render_template(
                "index.html",
                confidence_threshold=confidence,
                error="no_car",
                message=NO_CAR_MESSAGE,
                model_name=model_name,
                original_image=original_image,
                stage1_result=False,
                **stage_context(
                    "No vehicle detected in the image.",
                    "error",
                    "Skipped because stage 1 did not find a vehicle.",
                    "idle",
                ),
            )

        if brand_classifier is None:
            return render_template(
                "index.html",
                confidence_threshold=confidence,
                error="brand_model_missing",
                message=BRAND_MODEL_MISSING_MESSAGE,
                model_name=model_name,
                original_image=original_image,
                stage1_result=True,
                **stage_context(
                    "Vehicle detected successfully.",
                    "success",
                    "Brand check could not start because the brand model is missing.",
                    "error",
                ),
            )

        brand_results = brand_classifier.predict(source=upload_path, conf=confidence, save=False)
        brand_result = brand_results[0]
        top_detection = collect_top_detection(brand_result)

        if top_detection is None:
            return render_template(
                "index.html",
                confidence_threshold=confidence,
                error="no_brand",
                message=NO_BRAND_MESSAGE,
                model_name=model_name,
                original_image=original_image,
                stage1_result=True,
                **stage_context(
                    "Vehicle detected successfully.",
                    "success",
                    "Brand check ran, but no supported brand matched the image.",
                    "warning",
                ),
            )

        result_name = f"detected_{upload_name}"
        result_path = os.path.join(RESULT_DIR, result_name)
        brand_result.save(filename=result_path)
        result_image = url_for("static", filename=f"results/{result_name}")

        return render_template(
            "index.html",
            box=top_detection["box"],
            brand=top_detection["brand"],
            confidence=top_detection["confidence"],
            confidence_threshold=confidence,
            model_name=model_name,
            original_image=original_image,
            result_image=result_image,
            stage1_result=True,
            **stage_context(
                "Vehicle detected successfully.",
                "success",
                f"Brand identified as {top_detection['brand']}.",
                "success",
            ),
        )

    return app


def resolve_brand_model_path() -> Optional[str]:
    override = os.getenv("YOLO_MODEL_PATH")
    if override:
        if os.path.exists(override):
            return override

        print(f"Warning: YOLO_MODEL_PATH does not exist: {override}")
        return None

    if os.path.exists(BRAND_MODEL_PATH):
        return BRAND_MODEL_PATH

    print(
        f"Warning: {BRAND_MODEL_DISPLAY_PATH} is missing; brand detection will not work until "
        "training produces custom weights."
    )
    return None


def is_allowed_file(filename: str) -> bool:
    suffix = os.path.splitext(filename)[1].lower().lstrip(".")
    return suffix in ALLOWED_EXTENSIONS


def build_unique_filename(filename: str) -> str:
    safe_name = secure_filename(filename)
    stem, suffix = os.path.splitext(safe_name)
    return f"{stem or 'image'}_{uuid4().hex[:10]}{suffix.lower()}"


def parse_confidence(raw_value: Optional[str]) -> float:
    if raw_value is None:
        return DEFAULT_CONFIDENCE

    try:
        confidence = float(raw_value)
    except ValueError:
        return DEFAULT_CONFIDENCE

    return min(max(confidence, 0.05), 0.95)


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


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)
