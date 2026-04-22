from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

import cv2
import numpy as np

DEFAULT_PLATE_REGEX = r"^[A-Z0-9]{5,10}$"
UNSURE_PLATE = "UNSURE"
OCR_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


@dataclass(frozen=True)
class OcrCandidate:
    """One raw OCR reading plus its cleaned/normalized forms."""

    raw_text: str
    cleaned_text: str
    normalized_text: str
    confidence: float
    variant_name: str
    valid: bool


@dataclass(frozen=True)
class StrictPlateResult:
    """Strict output returned by the license-plate reader."""

    plate: str
    confidence: float
    status: str
    raw_text: str = ""
    best_guess: str = ""
    variant_name: str = ""
    processed_image: Optional[np.ndarray] = None
    candidates: list[OcrCandidate] = field(default_factory=list)


def load_easyocr_reader():
    """Load EasyOCR with CPU-friendly defaults."""

    import easyocr

    return easyocr.Reader(
        ["en"],
        gpu=False,
        quantize=True,
        verbose=False,
    )


# Backward-compatible alias for older imports in the repo.
load_paddle_ocr_reader = load_easyocr_reader


def read_plate_strict(
    ocr_reader,
    plate_bgr: np.ndarray,
    plate_regex: str = DEFAULT_PLATE_REGEX,
    minimum_confidence: float = 0.60,
    reject_tiny: bool = True,
) -> StrictPlateResult:
    """Return the most accurate validated plate, or UNSURE if not trustworthy."""

    if plate_bgr.size == 0:
        return StrictPlateResult(UNSURE_PLATE, 0.0, "empty_crop")

    if reject_tiny and is_tiny_plate_crop(plate_bgr):
        variants = build_strong_preprocessing_variants(plate_bgr)
        best_guess = read_best_unvalidated_guess(ocr_reader, variants)
        return StrictPlateResult(
            plate=UNSURE_PLATE,
            confidence=0.0,
            status="tiny_plate",
            raw_text=best_guess.raw_text,
            best_guess=best_guess.normalized_text or best_guess.cleaned_text,
            variant_name=best_guess.variant_name,
            processed_image=variants.get("sharp_otsu"),
            candidates=[best_guess] if best_guess.raw_text else [],
        )

    variants = build_strong_preprocessing_variants(plate_bgr)
    regex = re.compile(plate_regex)
    all_candidates: list[OcrCandidate] = []
    valid_candidates: list[OcrCandidate] = []

    for variant_name, variant_image in variants.items():
        raw_candidates = run_easyocr(ocr_reader, variant_image)
        for raw_text, confidence in raw_candidates:
            for normalized_text in normalize_plate_candidates(raw_text):
                candidate = OcrCandidate(
                    raw_text=raw_text,
                    cleaned_text=clean_plate_text(raw_text),
                    normalized_text=normalized_text,
                    confidence=float(confidence),
                    variant_name=variant_name,
                    valid=bool(regex.fullmatch(normalized_text)),
                )
                all_candidates.append(candidate)

                if candidate.valid and candidate.confidence >= minimum_confidence:
                    valid_candidates.append(candidate)

    if valid_candidates:
        best = max(valid_candidates, key=lambda item: item.confidence)
        return StrictPlateResult(
            plate=best.normalized_text,
            confidence=round(best.confidence, 4),
            status="ok",
            raw_text=best.raw_text,
            best_guess=best.normalized_text,
            variant_name=best.variant_name,
            processed_image=variants.get(best.variant_name),
            candidates=all_candidates,
        )

    best_guess = choose_best_guess(all_candidates)
    return StrictPlateResult(
        plate=UNSURE_PLATE,
        confidence=0.0,
        status="invalid_or_low_confidence",
        raw_text=best_guess.raw_text if best_guess else "",
        best_guess=best_guess.normalized_text if best_guess else "",
        variant_name=best_guess.variant_name if best_guess else "",
        processed_image=variants.get(best_guess.variant_name) if best_guess else variants.get("sharp_otsu"),
        candidates=all_candidates,
    )


def build_strong_preprocessing_variants(plate_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """Create OCR-ready variants using strong OpenCV preprocessing."""

    isolated = isolate_plate_region(plate_bgr)
    upscaled = upscale_plate(isolated, scale=2.0, min_width=900)

    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    gray = normalize_illumination(gray)
    filtered = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    contrast = clahe.apply(filtered)

    sharpened = sharpen_image(contrast)
    otsu = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    adaptive = cv2.adaptiveThreshold(
        sharpened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35,
        9,
    )
    edges = cv2.Canny(sharpened, 80, 180)

    # EasyOCR accepts numpy images. We keep grayscale variants as BGR so every
    # preprocessing branch uses the same channel shape.
    return {
        "perspective_color": upscaled,
        "contrast_gray": gray_to_bgr(contrast),
        "sharp_gray": gray_to_bgr(sharpened),
        "sharp_otsu": gray_to_bgr(otsu),
        "sharp_otsu_inv": gray_to_bgr(cv2.bitwise_not(otsu)),
        "adaptive": gray_to_bgr(adaptive),
        "adaptive_inv": gray_to_bgr(cv2.bitwise_not(adaptive)),
        "canny_edges": gray_to_bgr(edges),
    }


def isolate_plate_region(plate_bgr: np.ndarray) -> np.ndarray:
    """Find the plate contour and deskew it with a perspective transform."""

    working = upscale_plate(plate_bgr, scale=2.0, min_width=500)
    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    gray = normalize_illumination(gray)
    filtered = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    sharpened = sharpen_image(filtered)
    edges = cv2.Canny(sharpened, 60, 180)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    image_area = working.shape[0] * working.shape[1]
    best_quad: Optional[np.ndarray] = None
    best_score = 0.0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < image_area * 0.05:
            continue

        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.03 * perimeter, True)
        rect = cv2.minAreaRect(contour)
        width, height = rect[1]
        if width <= 1 or height <= 1:
            continue

        aspect_ratio = max(width, height) / min(width, height)
        if not 2.0 <= aspect_ratio <= 7.0:
            continue

        if len(approx) == 4:
            quad = approx.reshape(4, 2).astype(np.float32)
        else:
            quad = cv2.boxPoints(rect).astype(np.float32)

        score = area * (1.0 - min(abs(aspect_ratio - 4.4) / 4.4, 0.9))
        if score > best_score:
            best_score = score
            best_quad = quad

    if best_quad is None:
        return working

    return four_point_transform(working, best_quad)


def four_point_transform(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    rect = order_points(points)
    top_left, top_right, bottom_right, bottom_left = rect

    width_a = np.linalg.norm(bottom_right - bottom_left)
    width_b = np.linalg.norm(top_right - top_left)
    max_width = max(1, int(round(max(width_a, width_b))))

    height_a = np.linalg.norm(top_right - bottom_right)
    height_b = np.linalg.norm(top_left - bottom_left)
    max_height = max(1, int(round(max(height_a, height_b))))

    destination = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(rect, destination)
    return cv2.warpPerspective(image, matrix, (max_width, max_height))


def order_points(points: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1)

    rect[0] = points[np.argmin(sums)]
    rect[2] = points[np.argmax(sums)]
    rect[1] = points[np.argmin(diffs)]
    rect[3] = points[np.argmax(diffs)]
    return rect


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Reduce shadows before thresholding."""

    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    corrected = cv2.divide(gray, background, scale=255)
    return cv2.normalize(corrected, None, 0, 255, cv2.NORM_MINMAX)


def sharpen_image(gray: np.ndarray) -> np.ndarray:
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    return cv2.filter2D(gray, ddepth=-1, kernel=kernel)


def upscale_plate(image_bgr: np.ndarray, scale: float = 2.0, min_width: int = 700) -> np.ndarray:
    height, width = image_bgr.shape[:2]
    target_width = max(int(round(width * scale)), min_width)
    resize_scale = target_width / max(width, 1)
    target_height = max(40, int(round(height * resize_scale)))
    return cv2.resize(image_bgr, (target_width, target_height), interpolation=cv2.INTER_CUBIC)


def gray_to_bgr(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def is_tiny_plate_crop(plate_bgr: np.ndarray) -> bool:
    height, width = plate_bgr.shape[:2]
    return width < 65 or height < 18


def run_easyocr(ocr_reader, image: np.ndarray) -> list[tuple[str, float]]:
    """Run EasyOCR and normalize the output into text-confidence pairs."""

    try:
        raw_result = ocr_reader.readtext(
            image,
            detail=1,
            paragraph=False,
            decoder="greedy",
            batch_size=1,
            allowlist=OCR_ALLOWLIST,
            min_size=3,
            contrast_ths=0.05,
            adjust_contrast=0.7,
            text_threshold=0.4,
            low_text=0.25,
            link_threshold=0.2,
            width_ths=0.7,
        )
    except TypeError:
        raw_result = ocr_reader.readtext(image)
    except Exception:
        return []

    return extract_text_confidence_pairs(raw_result)


def extract_text_confidence_pairs(raw_result: Any) -> list[tuple[str, float]]:
    pairs: list[tuple[str, float]] = []

    def visit(value: Any) -> None:
        if value is None:
            return

        if isinstance(value, dict):
            text_keys = ("rec_text", "text", "label")
            score_keys = ("rec_score", "score", "confidence")
            for text_key in text_keys:
                if text_key in value:
                    text_value = value[text_key]
                    score = next((value[key] for key in score_keys if key in value), 0.0)
                    add_pair(text_value, score)

            if "rec_texts" in value and "rec_scores" in value:
                for text_value, score in zip(value["rec_texts"], value["rec_scores"]):
                    add_pair(text_value, score)

            for nested_value in value.values():
                visit(nested_value)
            return

        if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str):
            add_pair(value[0], value[1])
            return

        if isinstance(value, (list, tuple)) and len(value) >= 3 and isinstance(value[1], str):
            add_pair(value[1], value[2])
            return

        if (
            isinstance(value, (list, tuple))
            and len(value) == 2
            and isinstance(value[1], (list, tuple))
            and len(value[1]) >= 2
            and isinstance(value[1][0], str)
        ):
            add_pair(value[1][0], value[1][1])
            return

        if hasattr(value, "json"):
            try:
                visit(value.json)
            except Exception:
                pass

        if hasattr(value, "to_json"):
            try:
                visit(value.to_json())
            except Exception:
                pass

        if isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    def add_pair(text_value: Any, confidence_value: Any) -> None:
        text = str(text_value)
        if not text:
            return
        try:
            confidence = float(confidence_value)
        except (TypeError, ValueError):
            confidence = 0.0
        pairs.append((text, max(0.0, min(confidence, 1.0))))

    visit(raw_result)
    return pairs


def read_best_unvalidated_guess(
    ocr_reader,
    variants: dict[str, np.ndarray],
) -> OcrCandidate:
    candidates: list[OcrCandidate] = []
    for variant_name, variant_image in variants.items():
        for raw_text, confidence in run_easyocr(ocr_reader, variant_image):
            cleaned = clean_plate_text(raw_text)
            normalized = normalize_plate_candidates(raw_text)
            candidates.append(
                OcrCandidate(
                    raw_text=raw_text,
                    cleaned_text=cleaned,
                    normalized_text=normalized[0] if normalized else cleaned,
                    confidence=float(confidence),
                    variant_name=variant_name,
                    valid=False,
                )
            )

    return choose_best_guess(candidates) or OcrCandidate("", "", "", 0.0, "", False)


def choose_best_guess(candidates: Iterable[OcrCandidate]) -> Optional[OcrCandidate]:
    candidates = list(candidates)
    if not candidates:
        return None

    return max(
        candidates,
        key=lambda item: (
            item.valid,
            5 <= len(item.normalized_text) <= 10,
            item.confidence,
            len(item.normalized_text),
        ),
    )


def clean_plate_text(raw_text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", raw_text.upper())


def normalize_plate_candidates(raw_text: str) -> list[str]:
    """Clean OCR text and fix common mistakes based on expected plate positions."""

    cleaned = clean_plate_text(raw_text)
    if not cleaned:
        return []

    normalized: set[str] = {cleaned}
    candidate_windows = [cleaned]
    if len(cleaned) > 10:
        for window_size in range(5, 11):
            candidate_windows.extend(
                cleaned[index : index + window_size]
                for index in range(len(cleaned) - window_size + 1)
            )

    for candidate in candidate_windows:
        if len(candidate) != 10:
            continue

        choices_by_position = [
            letter_choices(candidate[0]),
            letter_choices(candidate[1]),
            digit_choices(candidate[2]),
            digit_choices(candidate[3]),
            letter_choices(candidate[4]),
            letter_choices(candidate[5]),
            digit_choices(candidate[6]),
            digit_choices(candidate[7]),
            digit_choices(candidate[8]),
            digit_choices(candidate[9]),
        ]

        for choice_tuple in itertools.product(*choices_by_position):
            normalized.add("".join(choice_tuple))

    return sorted(normalized)


def letter_choices(character: str) -> list[str]:
    mapping = {
        "0": ["O"],
        "1": ["I"],
        "8": ["B"],
        "5": ["S"],
    }
    if character in mapping:
        return mapping[character]
    return [character] if "A" <= character <= "Z" else []


def digit_choices(character: str) -> list[str]:
    mapping = {
        "O": ["0"],
        "I": ["1"],
        "L": ["1"],
        "B": ["8"],
        "S": ["5"],
    }
    if character in mapping:
        return mapping[character]
    return [character] if character.isdigit() else []
