from __future__ import annotations

import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
RESULT_DIR = BASE_DIR / "static" / "results"
MODEL_DIR = BASE_DIR / "models"
BRAND_MODEL_FILENAME = "best.pt"
BRAND_MODEL_PATH = MODEL_DIR / BRAND_MODEL_FILENAME
BRAND_MODEL_DISPLAY_PATH = "models/best.pt"
CAR_DETECTOR_MODEL_FILENAME = "yolov8n.pt"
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
_brand_model_warning_emitted = False
_brand_model_override_warning_emitted = False


def configure_yolo_config_dir() -> None:
    configured_dir = os.getenv("YOLO_CONFIG_DIR")
    if configured_dir:
        ensure_directory(Path(configured_dir))
        return

    candidate_dirs = [
        BASE_DIR / ".cache" / "Ultralytics",
        Path(tempfile.gettempdir()) / "Ultralytics",
    ]

    for candidate_dir in candidate_dirs:
        try:
            ensure_directory(candidate_dir)
        except OSError:
            continue

        os.environ["YOLO_CONFIG_DIR"] = str(candidate_dir)
        return


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    probe_file = path / ".write_test"
    probe_file.write_text("ok", encoding="utf-8")
    probe_file.unlink()


configure_yolo_config_dir()


def get_yolo_class():
    # Import Ultralytics only when inference is needed so web-service startup stays light.
    from ultralytics import YOLO

    return YOLO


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


def get_brand_model_name() -> str:
    brand_model_path = resolve_brand_model_path()
    return Path(brand_model_path).name if brand_model_path else BRAND_MODEL_DISPLAY_PATH


def ensure_runtime_directories() -> None:
    for directory in (UPLOAD_DIR, RESULT_DIR, MODEL_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def resolve_car_detector_source() -> str:
    override = os.getenv("YOLO_CAR_MODEL_PATH")
    if override:
        return override

    local_weights = BASE_DIR / CAR_DETECTOR_MODEL_FILENAME
    if local_weights.exists():
        return str(local_weights)

    # Keeping the default model name lets Ultralytics download it automatically
    # when the file is not bundled with the deployment.
    return CAR_DETECTOR_MODEL_FILENAME


@lru_cache(maxsize=1)
def get_car_detector() -> Any:
    return get_yolo_class()(resolve_car_detector_source())


@lru_cache(maxsize=4)
def get_brand_classifier(model_path: str) -> Any:
    return get_yolo_class()(model_path)


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "dev-secret-change-me")
    app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

    ensure_runtime_directories()

    @app.route("/")
    def home() -> str:
        return render_template(
            "index.html",
            confidence_threshold=DEFAULT_CONFIDENCE,
            model_name=get_brand_model_name(),
            **stage_context(
                "Waiting for an image upload.",
                "idle",
                "Brand check starts after a vehicle is found.",
                "idle",
            ),
        )

    @app.route("/healthz")
    def healthz():
        return jsonify(
            {
                "status": "ok",
                "brand_model_available": resolve_brand_model_path() is not None,
                "yolo_config_dir": os.getenv("YOLO_CONFIG_DIR"),
            }
        )

    @app.route("/uploads/<path:filename>")
    def uploaded_file(filename: str):
        return send_from_directory(str(UPLOAD_DIR), filename)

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
        upload_path = UPLOAD_DIR / upload_name
        uploaded.save(str(upload_path))
        original_image = url_for("uploaded_file", filename=upload_name)

        car_results = get_car_detector().predict(
            source=str(upload_path),
            conf=confidence,
            save=False,
        )
        car_detected = has_vehicle_detection(car_results[0])
        if not car_detected:
            return render_template(
                "index.html",
                confidence_threshold=confidence,
                error="no_car",
                message=NO_CAR_MESSAGE,
                model_name=get_brand_model_name(),
                original_image=original_image,
                stage1_result=False,
                **stage_context(
                    "No vehicle detected in the image.",
                    "error",
                    "Skipped because stage 1 did not find a vehicle.",
                    "idle",
                ),
            )

        brand_model_path = resolve_brand_model_path()
        if brand_model_path is None:
            return render_template(
                "index.html",
                confidence_threshold=confidence,
                error="brand_model_missing",
                message=BRAND_MODEL_MISSING_MESSAGE,
                model_name=get_brand_model_name(),
                original_image=original_image,
                stage1_result=True,
                **stage_context(
                    "Vehicle detected successfully.",
                    "success",
                    "Brand check could not start because the brand model is missing.",
                    "error",
                ),
            )

        brand_classifier = get_brand_classifier(brand_model_path)
        brand_results = brand_classifier.predict(
            source=str(upload_path),
            conf=confidence,
            save=False,
        )
        brand_result = brand_results[0]
        top_detection = collect_top_detection(brand_result)

        if top_detection is None:
            return render_template(
                "index.html",
                confidence_threshold=confidence,
                error="no_brand",
                message=NO_BRAND_MESSAGE,
                model_name=get_brand_model_name(),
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
        result_path = RESULT_DIR / result_name
        brand_result.save(filename=str(result_path))
        result_image = url_for("static", filename=f"results/{result_name}")

        return render_template(
            "index.html",
            box=top_detection["box"],
            brand=top_detection["brand"],
            confidence=top_detection["confidence"],
            confidence_threshold=confidence,
            model_name=get_brand_model_name(),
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
    global _brand_model_override_warning_emitted, _brand_model_warning_emitted

    override = os.getenv("YOLO_MODEL_PATH")
    if override:
        if Path(override).exists():
            return override

        if not _brand_model_override_warning_emitted:
            print(f"Warning: YOLO_MODEL_PATH does not exist: {override}")
            _brand_model_override_warning_emitted = True
        return None

    if BRAND_MODEL_PATH.exists():
        return str(BRAND_MODEL_PATH)

    if not _brand_model_warning_emitted:
        print(
            f"Warning: {BRAND_MODEL_DISPLAY_PATH} is missing; brand detection will not work until "
            "training produces custom weights."
        )
        _brand_model_warning_emitted = True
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
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", "5000")),
        debug=os.getenv("FLASK_DEBUG", "0") == "1",
    )
