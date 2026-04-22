from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from src.plate_pipeline import (
    append_record,
    assess_plate_quality,
    bgr_to_rgb,
    configure_cpu_runtime,
    crop_plate,
    detect_plates,
    detect_plates_robust,
    draw_plate_boxes,
    ensure_project_folders,
    get_sample_images,
    load_image_from_bytes,
    load_image_from_path,
    load_yolo_model,
    describe_model_classes,
    looks_like_plate_model,
    recommended_padding_ratio,
    safe_filename,
)
from src.strict_plate_reader import (
    DEFAULT_PLATE_REGEX,
    UNSURE_PLATE,
    load_easyocr_reader,
    read_plate_strict,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best.pt"
UPLOAD_DIR = BASE_DIR / "uploads"
RESULT_DIR = BASE_DIR / "static" / "results"
RECORD_PATH = BASE_DIR / "records" / "plate_detections.csv"
SAMPLE_DIRS = (
    BASE_DIR / "dataset" / "Plate Detection" / "images" / "val",
    BASE_DIR / "dataset" / "Plate Detection" / "images" / "train",
)
ACCURACY_DEFAULT_CONFIDENCE = 0.25
ACCURACY_DEFAULT_IMAGE_SIZE = 640
ACCURACY_DEFAULT_MAX_PLATES = 5
ACCURACY_DEFAULT_HIGH_DETAIL = True
ACCURACY_DEFAULT_MIN_OCR_CONFIDENCE = 0.60


@st.cache_resource(show_spinner=False)
def get_cached_model(model_path: str):
    return load_yolo_model(Path(model_path))


@st.cache_resource(show_spinner=False)
def get_cached_reader():
    return load_easyocr_reader()


def save_result_images(run_id: str, annotated_bgr, crop_bgr, processed_gray) -> dict[str, Path]:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    annotated_path = RESULT_DIR / f"{run_id}_annotated.jpg"
    crop_path = RESULT_DIR / f"{run_id}_crop.jpg"
    processed_path = RESULT_DIR / f"{run_id}_processed.jpg"

    cv2.imwrite(str(annotated_path), annotated_bgr)
    cv2.imwrite(str(crop_path), crop_bgr)
    cv2.imwrite(str(processed_path), processed_gray)

    return {
        "annotated_path": annotated_path,
        "crop_path": crop_path,
        "processed_path": processed_path,
    }


def show_recent_records() -> None:
    if not RECORD_PATH.exists():
        return

    records = pd.read_csv(RECORD_PATH)
    if records.empty:
        return

    st.subheader("Recent Records")
    st.dataframe(records.tail(10).iloc[::-1], use_container_width=True, hide_index=True)


def read_selected_image(uploaded_file, selected_sample: str):
    if uploaded_file is not None:
        image_bgr = load_image_from_bytes(uploaded_file.getvalue())
        filename = safe_filename(uploaded_file.name)
        upload_path = UPLOAD_DIR / filename
        cv2.imwrite(str(upload_path), image_bgr)
        return image_bgr, filename

    if selected_sample != "None":
        sample_path = BASE_DIR / selected_sample
        return load_image_from_path(sample_path), sample_path.name

    return None, ""


def main() -> None:
    st.set_page_config(page_title="License Plate Detection + OCR", layout="wide")
    ensure_project_folders((UPLOAD_DIR, RESULT_DIR, RECORD_PATH.parent))
    configure_cpu_runtime()

    custom_ui = """
    <style>
    /* Dark theme adjustments and neon accents */
    .stApp {
        background-color: #0b0f19;
        background-image: radial-gradient(circle at 50% 50%, #111827 0%, #0b0f19 100%);
        color: #e2e8f0;
    }
    [data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.8) !important;
        border-right: 1px solid rgba(0, 243, 255, 0.2);
    }
    .stButton>button, [data-testid="stFormSubmitButton"]>button, [data-testid="baseButton-secondary"], [data-testid="stFileUploaderDropzone"] button {
        background: transparent !important;
        border: 1px solid #00f3ff !important;
        color: #00f3ff !important;
        transition: all 0.3s ease;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
    }
    .stButton>button:hover, [data-testid="stFormSubmitButton"]>button:hover, [data-testid="baseButton-secondary"]:hover, [data-testid="stFileUploaderDropzone"] button:hover {
        background: rgba(0, 243, 255, 0.1) !important;
        animation: buttonPulse 1s infinite alternate !important;
    }
    @keyframes buttonPulse {
        0% { box-shadow: 0 0 5px rgba(0, 243, 255, 0.4); }
        100% { box-shadow: 0 0 20px rgba(0, 243, 255, 0.8), inset 0 0 10px rgba(0, 243, 255, 0.3); }
    }
    h1, h2, h3 {
        color: #00f3ff !important;
    }
    /* Sidebar Text & Inputs */
    [data-testid="stSidebar"] label, 
    [data-testid="stSidebar"] p, 
    [data-testid="stSidebar"] span, 
    [data-testid="stSidebar"] div.stMarkdown {
        color: #e2e8f0 !important;
    }
    [data-testid="stSidebar"] input, 
    [data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: rgba(15, 23, 42, 0.9) !important;
        color: #00f3ff !important;
        border: 1px solid rgba(0, 243, 255, 0.3) !important;
    }
    /* Background Animation */
    .bg-animation {
        position: fixed;
        top: 0; left: 0; width: 100vw; height: 100vh;
        z-index: -1;
        pointer-events: none;
    }
    .scan-line {
        position: absolute;
        width: 100%; height: 2px;
        background: #00f3ff; opacity: 0.15;
        box-shadow: 0 0 10px #00f3ff, 0 0 20px #00f3ff;
        animation: scanVertical 8s linear infinite;
    }
    @keyframes scanVertical {
        0% { top: -10%; }
        100% { top: 110%; }
    }
    .box {
        position: absolute; border: 1px solid rgba(0, 243, 255, 0.3);
        box-shadow: inset 0 0 10px rgba(0, 243, 255, 0.1);
        opacity: 0; animation: floatBox 6s infinite ease-in-out;
    }
    .box-1 { top: 20%; left: 10%; width: 60px; height: 30px; animation-delay: 0s; }
    .box-2 { top: 60%; left: 80%; width: 100px; height: 40px; animation-delay: 2s; }
    .box-3 { top: 80%; left: 30%; width: 80px; height: 35px; animation-delay: 4s; }
    .box-4 { top: 30%; left: 60%; width: 50px; height: 25px; animation-delay: 1s; }
    @keyframes floatBox {
        0%, 100% { transform: translateY(0) scale(1); opacity: 0; }
        50% { transform: translateY(-20px) scale(1.05); opacity: 0.4; }
    }
    /* Logo */
    .custom-logo {
        display: flex; align-items: center; gap: 15px; margin-bottom: 30px; margin-top: 10px;
    }
    .logo-icon {
        font-family: monospace; font-size: 2.5rem; color: #00f3ff;
        animation: pulseIcon 2s infinite;
    }
    .logo-text { font-size: 2.5rem; font-weight: 300; letter-spacing: 2px; color: white; margin: 0; }
    .logo-highlight { font-weight: 700; color: #00f3ff; text-shadow: 0 0 15px rgba(0, 243, 255, 0.5); }
    @keyframes pulseIcon {
        0%, 100% { text-shadow: 0 0 5px #00f3ff; opacity: 0.8; }
        50% { text-shadow: 0 0 20px #00f3ff, 0 0 30px #00f3ff; opacity: 1; }
    }
    /* Hide Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {background-color: transparent !important;}
    </style>
    
    <div class="bg-animation">
        <div class="scan-line"></div>
        <div class="box box-1"></div>
        <div class="box box-2"></div>
        <div class="box box-3"></div>
        <div class="box box-4"></div>
    </div>
    
    <div class="custom-logo">
        <span class="logo-icon">[ ]</span>
        <h1 class="logo-text">Plate<span class="logo-highlight">DETECTOR</span></h1>
    </div>
    """
    st.markdown(custom_ui, unsafe_allow_html=True)

    sample_images = get_sample_images(SAMPLE_DIRS, BASE_DIR)

    with st.sidebar:
        st.header("Settings")
        with st.form("config_form"):
            model_path = st.text_input("YOLOv8 model", value=str(MODEL_PATH))
            confidence = st.slider(
                "Detection confidence",
                0.05,
                0.95,
                ACCURACY_DEFAULT_CONFIDENCE,
                0.05,
            )
            image_size = st.select_slider(
                "YOLO image size",
                options=[416, 512, 640, 768],
                value=ACCURACY_DEFAULT_IMAGE_SIZE,
            )
            max_detections = st.slider("Max plates", 1, 5, ACCURACY_DEFAULT_MAX_PLATES)
            high_detail = st.checkbox("High-detail fallback", value=ACCURACY_DEFAULT_HIGH_DETAIL)
            min_ocr_confidence = st.slider(
                "Minimum OCR confidence",
                0.50,
                0.98,
                ACCURACY_DEFAULT_MIN_OCR_CONFIDENCE,
                0.01,
            )
            plate_regex = st.text_input("Plate regex", value=DEFAULT_PLATE_REGEX)
            selected_sample = st.selectbox("Sample image", options=["None"] + sample_images)
            config_applied = st.form_submit_button("Apply Configuration", use_container_width=True)

        if config_applied:
            st.success("Accuracy-focused configuration applied.")


    uploaded_file = st.file_uploader(
        "Vehicle image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Maximum upload size is 20 MB, controlled by .streamlit/config.toml.",
    )

    image_bgr, image_filename = read_selected_image(uploaded_file, selected_sample)

    if image_bgr is None:
        st.info("Upload a vehicle image or choose a sample image from the sidebar.")
        st.warning("Make sure your uploaded image is in high resolution.")
        show_recent_records()
        return

    image_height, image_width = image_bgr.shape[:2]
    preview_width = min(image_width, 1100)
    st.image(bgr_to_rgb(image_bgr), caption=image_filename, width=preview_width)
    st.caption(
        f"Original resolution: {image_width} x {image_height}px. "
        "Detection and OCR use the original uploaded pixels."
    )

    if not Path(model_path).exists():
        st.error(
            "YOLOv8 plate model not found. Put your trained model at models/best.pt "
            "or enter the correct .pt path in the sidebar."
        )
        return

    if st.button("Detect and Read Plate", type="primary", use_container_width=True):
        with st.spinner("Detecting license plate..."):
            try:
                model = get_cached_model(model_path)
                if not looks_like_plate_model(model):
                    class_names = ", ".join(describe_model_classes(model))
                    st.error(
                        "The selected YOLO model does not look like a license plate detector. "
                        f"Model classes: {class_names}. Train a plate model and save it as models/best.pt."
                    )
                    return

                detector = detect_plates_robust if high_detail else detect_plates
                detections = detector(
                    model=model,
                    image_bgr=image_bgr,
                    confidence=confidence,
                    image_size=image_size,
                    max_detections=max_detections,
                )
            except Exception as exc:
                st.error(f"Detection failed: {exc}")
                return

        if not detections:
            st.warning("No license plate was detected. Try a clearer image or lower confidence.")
            append_record(
                RECORD_PATH,
                {
                    "date_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "image_filename": image_filename,
                    "plate_number": "NO_PLATE_DETECTED",
                    "detection_confidence": 0.0,
                    "ocr_confidence": 0.0,
                    "status": "no_plate_detected",
                },
            )
            show_recent_records()
            return

        ocr_loading = st.empty()
        ocr_loading.markdown("""
        <style>
        .custom-loader-container {
            display: flex; flex-direction: column; align-items: center; justify-content: center;
            padding: 40px; background: rgba(15, 23, 42, 0.8);
            border: 1px solid rgba(0, 243, 255, 0.5); border-radius: 10px;
            box-shadow: 0 0 20px rgba(0, 243, 255, 0.2); margin: 20px 0;
        }
        .custom-loader {
            width: 50px; height: 50px; border: 4px solid rgba(0, 243, 255, 0.1);
            border-top-color: #00f3ff; border-radius: 50%;
            animation: customSpin 1s linear infinite;
        }
        .custom-loading-text {
            margin-top: 20px; color: #00f3ff; letter-spacing: 3px; font-size: 14px;
            text-shadow: 0 0 10px rgba(0, 243, 255, 0.5); animation: customPulse 1.5s infinite alternate;
        }
        @keyframes customSpin { to { transform: rotate(360deg); } }
        @keyframes customPulse { from { opacity: 0.6; } to { opacity: 1; } }
        </style>
        <div class="custom-loader-container">
            <div class="custom-loader"></div>
        <div class="custom-loading-text">READING PLATE NUMBER WITH EASYOCR...</div>
        </div>
        """, unsafe_allow_html=True)

        plate_results: list[dict[str, object]] = []
        ocr_reader = None
        ocr_failures: list[str] = []
        try:
            ocr_reader = get_cached_reader()
        except Exception as exc:
            st.warning(f"EasyOCR could not run: {exc}")

        for index, detection in enumerate(detections, start=1):
            crop_bgr = crop_plate(
                image_bgr,
                detection.xyxy,
                padding_ratio=recommended_padding_ratio(detection.xyxy),
            )
            plate_quality = assess_plate_quality(detection.xyxy)
            ocr_result = None

            if ocr_reader is not None:
                try:
                    ocr_result = read_plate_strict(
                        ocr_reader=ocr_reader,
                        plate_bgr=crop_bgr,
                        plate_regex=plate_regex,
                        minimum_confidence=min_ocr_confidence,
                        reject_tiny=True,
                    )
                except Exception as exc:
                    ocr_failures.append(f"Plate {index}: {exc}")

            plate_text = UNSURE_PLATE
            best_guess_text = ""
            ocr_confidence = 0.0
            ocr_status = "ocr_failed"
            processed_image = crop_bgr
            if ocr_result is not None:
                plate_text = ocr_result.plate
                best_guess_text = ocr_result.best_guess
                ocr_confidence = ocr_result.confidence
                ocr_status = ocr_result.status
                processed_image = (
                    ocr_result.processed_image if ocr_result.processed_image is not None else crop_bgr
                )

            plate_results.append(
                {
                    "index": index,
                    "detection": detection,
                    "crop_bgr": crop_bgr,
                    "plate_quality": plate_quality,
                    "plate_text": plate_text,
                    "best_guess_text": best_guess_text,
                    "ocr_confidence": ocr_confidence,
                    "ocr_status": ocr_status,
                    "processed_image": processed_image,
                }
            )

        ocr_loading.empty()

        for failure_message in ocr_failures:
            st.warning(f"EasyOCR could not run for {failure_message}")

        unsure_count = sum(1 for result in plate_results if result["plate_text"] == UNSURE_PLATE)
        if unsure_count:
            if len(plate_results) == 1:
                st.warning("OCR result is invalid or low confidence. Returning UNSURE.")
            else:
                st.warning(
                    f"{unsure_count} of {len(plate_results)} detected plates returned UNSURE."
                )

        for result in plate_results:
            plate_quality = result["plate_quality"]
            if plate_quality.status != "ok":
                st.warning(f"Plate {result['index']}: {plate_quality.message}")

        primary_result = plate_results[0]
        best_detection = primary_result["detection"]
        plate_quality = primary_result["plate_quality"]
        crop_bgr = primary_result["crop_bgr"]
        plate_text = primary_result["plate_text"]
        best_guess_text = primary_result["best_guess_text"]
        ocr_confidence = primary_result["ocr_confidence"]
        ocr_status = primary_result["ocr_status"]
        processed_image = primary_result["processed_image"]

        annotated_bgr = draw_plate_boxes(
            image_bgr,
            detections,
            plate_texts=[str(result["plate_text"]) for result in plate_results],
        )
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        saved_paths = save_result_images(
            run_id=run_id,
            annotated_bgr=annotated_bgr,
            crop_bgr=crop_bgr,
            processed_gray=processed_image,
        )

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for result in plate_results:
            detection = result["detection"]
            append_record(
                RECORD_PATH,
                {
                    "date_time": timestamp,
                    "image_filename": image_filename,
                    "plate_number": result["plate_text"],
                    "detection_confidence": round(detection.confidence, 4),
                    "ocr_confidence": round(float(result["ocr_confidence"]), 4),
                    "status": result["ocr_status"],
                },
            )

        left, right = st.columns([1.45, 1])
        with left:
            st.subheader("Detection Result")
            st.image(bgr_to_rgb(annotated_bgr), use_container_width=True)
        with right:
            st.subheader("Plate Details")
            detail_heading = "Plate number" if len(plate_results) == 1 else "Plate 1 number"
            st.metric(detail_heading, plate_text)
            st.metric("Detection confidence", f"{best_detection.confidence:.2%}")
            st.metric("OCR confidence", f"{ocr_confidence:.2%}")
            if plate_text == UNSURE_PLATE and best_guess_text:
                st.caption(f"Best OCR guess for Plate 1, not trusted: {best_guess_text}")
            st.caption(
                f"Plate 1 box: {plate_quality.box_width} x {plate_quality.box_height}px "
                f"({plate_quality.status})."
            )

            crop_col, processed_col = st.columns(2)
            with crop_col:
                crop_caption = "Cropped plate" if len(plate_results) == 1 else "Cropped Plate 1"
                st.image(bgr_to_rgb(crop_bgr), caption=crop_caption, use_container_width=True)
            with processed_col:
                processed_caption = (
                    "Processed plate" if len(plate_results) == 1 else "Processed Plate 1"
                )
                st.image(
                    bgr_to_rgb(processed_image),
                    caption=processed_caption,
                    use_container_width=True,
                    clamp=True,
                )

        st.caption(
            "Saved: "
            f"{saved_paths['annotated_path'].relative_to(BASE_DIR)} | "
            f"{saved_paths['crop_path'].relative_to(BASE_DIR)} | "
            f"{saved_paths['processed_path'].relative_to(BASE_DIR)}"
        )

        if plate_results:
            st.subheader("All Detected Plates")
            st.dataframe(
                [
                    {
                        "plate": f"PLATE {result['index']}",
                        "text": result["plate_text"],
                        "best_guess": result["best_guess_text"],
                        "detection_confidence": round(result["detection"].confidence, 4),
                        "ocr_confidence": round(float(result["ocr_confidence"]), 4),
                        "status": result["ocr_status"],
                        "box_xyxy": result["detection"].xyxy,
                    }
                    for result in plate_results
                ],
                use_container_width=True,
                hide_index=True,
            )

        show_recent_records()
    else:
        show_recent_records()


if __name__ == "__main__":
    main()
