# Requirements: ultralytics, icrawler (optional, only for --download-missing)
from __future__ import annotations

import argparse
import os
import random
import re
import shutil
import sys
from typing import Any, Optional

BRANDS = [
    "Toyota",
    "Honda",
    "Ford",
    "BMW",
    "Mercedes-Benz",
    "Hyundai",
    "Nissan",
    "Chevrolet",
    "Volkswagen",
    "Kia",
]

SOURCE_DIR = os.path.join("dataset", "imgs_zip", "imgs")
DATA_DIR = "data"
RAW_DIR = os.path.join(DATA_DIR, "raw")
TRAIN_IMAGE_DIR = os.path.join(DATA_DIR, "images", "train")
VAL_IMAGE_DIR = os.path.join(DATA_DIR, "images", "val")
TRAIN_LABEL_DIR = os.path.join(DATA_DIR, "labels", "train")
VAL_LABEL_DIR = os.path.join(DATA_DIR, "labels", "val")
CAR_DETECTOR_MODEL = "yolov8n.pt"
VEHICLE_CLASS_IDS = {2, 5, 7}
DOWNLOAD_LIMIT = 100
TRAIN_RATIO = 0.8
RANDOM_SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BRAND_TO_CLASS = {brand: index for index, brand in enumerate(BRANDS)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare local car brand folders as a YOLO detection dataset."
    )
    parser.add_argument(
        "--source-dir",
        default=SOURCE_DIR,
        help="Folder containing one subfolder per car brand.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned split without copying images or creating labels.",
    )
    parser.add_argument(
        "--download-missing",
        action="store_true",
        help="Download missing brand folders with icrawler before preparing the dataset.",
    )
    parser.add_argument(
        "--download-limit",
        type=int,
        default=DOWNLOAD_LIMIT,
        help="Images to download per missing brand when --download-missing is used.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Vehicle detection confidence threshold used for automatic labels.",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random split seed.")
    return parser.parse_args()


def slugify_brand(brand: str) -> str:
    normalized = brand.lower().replace("-", " ")
    return re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")


def ensure_directories() -> None:
    for directory in [
        TRAIN_IMAGE_DIR,
        VAL_IMAGE_DIR,
        TRAIN_LABEL_DIR,
        VAL_LABEL_DIR,
    ]:
        os.makedirs(directory, exist_ok=True)


def reset_output_directories() -> None:
    for directory in [
        os.path.join(DATA_DIR, "images"),
        os.path.join(DATA_DIR, "labels"),
    ]:
        if os.path.isdir(directory):
            shutil.rmtree(directory)

    ensure_directories()


def load_bing_crawler():
    try:
        from icrawler.builtin import BingImageCrawler
    except ImportError:
        print("icrawler is required only when using --download-missing.")
        print("Install it with: pip install icrawler")
        sys.exit(1)

    return BingImageCrawler


def load_yolo_model():
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics is required to auto-label the local brand images.")
        print("Install it with: pip install ultralytics")
        sys.exit(1)

    return YOLO(CAR_DETECTOR_MODEL)


def list_brand_images(source_dir: str, brand: str) -> list[str]:
    brand_dir = os.path.join(source_dir, brand)
    if not os.path.isdir(brand_dir):
        return []

    images = []
    for filename in os.listdir(brand_dir):
        path = os.path.join(brand_dir, filename)
        extension = os.path.splitext(filename)[1].lower()
        if os.path.isfile(path) and extension in IMAGE_EXTENSIONS:
            images.append(path)

    return sorted(images)


def download_brand_images(brand: str, limit: int) -> str:
    BingImageCrawler = load_bing_crawler()
    raw_dir = os.path.join(RAW_DIR, brand)
    query = f"{brand} car front view logo"
    os.makedirs(raw_dir, exist_ok=True)
    print(f"Downloading {limit} images for {brand}: {query}")
    crawler = BingImageCrawler(storage={"root_dir": raw_dir})
    crawler.crawl(keyword=query, max_num=limit)
    return raw_dir


def split_images(images: list[str], seed: int) -> tuple[list[str], list[str]]:
    shuffled = images[:]
    random.Random(seed).shuffle(shuffled)
    split_index = int(len(shuffled) * TRAIN_RATIO)
    return shuffled[:split_index], shuffled[split_index:]


def get_result_shape(result: Any) -> tuple[int, int]:
    shape = getattr(result, "orig_shape", None)
    if shape:
        return int(shape[0]), int(shape[1])

    raise ValueError("Could not determine image shape from YOLO result.")


def find_best_vehicle_box(result: Any) -> Optional[Any]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return None

    vehicle_boxes = []
    for box in boxes:
        if box.cls is None:
            continue

        class_id = int(box.cls[0].item())
        if class_id in VEHICLE_CLASS_IDS:
            vehicle_boxes.append(box)

    if not vehicle_boxes:
        return None

    return max(
        vehicle_boxes,
        key=lambda box: float(box.conf[0].item()) if box.conf is not None else 0.0,
    )


def build_yolo_label(box: Any, image_height: int, image_width: int, class_id: int) -> str:
    x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
    x_center = ((x1 + x2) / 2) / image_width
    y_center = ((y1 + y2) / 2) / image_height
    width = (x2 - x1) / image_width
    height = (y2 - y1) / image_height
    values = [x_center, y_center, width, height]
    clipped_values = [min(max(value, 0.0), 1.0) for value in values]
    return "{} {:.6f} {:.6f} {:.6f} {:.6f}\n".format(class_id, *clipped_values)


def write_auto_label(
    detector: Any,
    image_path: str,
    label_path: str,
    class_id: int,
    conf: float,
) -> bool:
    result = detector.predict(source=image_path, conf=conf, save=False, verbose=False)[0]
    box = find_best_vehicle_box(result)
    if box is None:
        return False

    image_height, image_width = get_result_shape(result)
    label = build_yolo_label(box, image_height, image_width, class_id)
    with open(label_path, "w", encoding="utf-8") as label_file:
        label_file.write(label)
    return True


def copy_and_label_split(
    detector: Any,
    images: list[str],
    brand: str,
    image_dir: str,
    label_dir: str,
    conf: float,
) -> tuple[int, int]:
    class_id = BRAND_TO_CLASS[brand]
    slug = slugify_brand(brand)
    copied_count = 0
    skipped_count = 0

    for source in images:
        copied_count += 1
        destination_name = f"{slug}_{copied_count}.jpg"
        destination_image = os.path.join(image_dir, destination_name)
        destination_label = os.path.join(label_dir, f"{slug}_{copied_count}.txt")

        shutil.copy2(source, destination_image)
        has_label = write_auto_label(detector, destination_image, destination_label, class_id, conf)
        if has_label:
            continue

        os.remove(destination_image)
        skipped_count += 1

    return copied_count - skipped_count, skipped_count


def print_summary(summary: list[tuple[str, int, int, int]]) -> None:
    print()
    print("Brand | Train count | Val count | Skipped")
    print("--- | ---: | ---: | ---:")
    for brand, train_count, val_count, skipped_count in summary:
        print(f"{brand} | {train_count} | {val_count} | {skipped_count}")


def get_brand_images(args: argparse.Namespace, brand: str) -> list[str]:
    images = list_brand_images(args.source_dir, brand)
    if images or not args.download_missing:
        return images

    raw_dir = download_brand_images(brand, args.download_limit)
    return list_brand_images(os.path.dirname(raw_dir), brand)


def run_dry_run(args: argparse.Namespace) -> None:
    summary = []
    for brand in BRANDS:
        images = list_brand_images(args.source_dir, brand)
        train_images, val_images = split_images(images, args.seed)
        if not images and args.download_missing:
            print(f"[Dry run] Would download {args.download_limit} images for {brand}")
            train_count = int(args.download_limit * TRAIN_RATIO)
            val_count = args.download_limit - train_count
        else:
            train_count = len(train_images)
            val_count = len(val_images)

        print(f"[Dry run] {brand}: found {len(images)} local images")
        print(f"[Dry run] {brand}: would split {train_count} train, {val_count} val")
        summary.append((brand, train_count, val_count, 0))

    print_summary(summary)


def main() -> None:
    args = parse_args()

    if args.dry_run:
        run_dry_run(args)
        return

    reset_output_directories()
    detector = load_yolo_model()

    summary = []
    for brand in BRANDS:
        images = get_brand_images(args, brand)
        if not images:
            print(f"No images found for {brand}; skipping.")
            summary.append((brand, 0, 0, 0))
            continue

        train_images, val_images = split_images(images, args.seed)
        train_count, skipped_train = copy_and_label_split(
            detector,
            train_images,
            brand,
            TRAIN_IMAGE_DIR,
            TRAIN_LABEL_DIR,
            args.conf,
        )
        val_count, skipped_val = copy_and_label_split(
            detector,
            val_images,
            brand,
            VAL_IMAGE_DIR,
            VAL_LABEL_DIR,
            args.conf,
        )
        summary.append((brand, train_count, val_count, skipped_train + skipped_val))

    print_summary(summary)


if __name__ == "__main__":
    main()
