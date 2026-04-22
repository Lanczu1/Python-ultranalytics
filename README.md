# License Plate Detection and Plate Number Reading

This project is a beginner-friendly Automatic Number Plate Recognition (ANPR)
system built with:

- Python
- Ultralytics YOLOv8
- OpenCV
- EasyOCR
- Streamlit
- CSV logging

The app detects the license plate area from a vehicle image, draws a bounding
box, crops the plate, applies OpenCV preprocessing, reads the plate text with
OCR, and saves the result to a simple log file.

Accuracy is not 100%. Real-world results depend on blur, distance, lighting,
camera angle, plate style, and the quality of the trained YOLOv8 model.

## Main Features

- Upload a vehicle image or choose a sample image
- Detect the license plate with YOLOv8
- Draw the detected bounding box on the original image
- Label each detected box as `PLATE 1`, `PLATE 2`, and so on with its OCR text
- Crop the detected plate region
- Preprocess the plate crop with:
  - resize
  - grayscale
  - Gaussian blur
  - Otsu thresholding
- Read the plate number with EasyOCR
- Show:
  - original image with bounding box
  - cropped plate
  - processed plate
  - detected plate text
  - detection confidence
  - OCR confidence
- Save each result to a CSV record

## Folder Structure

```text
Python-ultranalytics/
  .streamlit/
    config.toml                    # Streamlit upload size and theme
  app.py                           # Streamlit web app
  predict_image.py                 # Command-line single-image prediction
  train_custom_yolov8.py           # YOLOv8 training script
  requirements.txt
  README.md
  yolov8n.pt                       # Base YOLOv8 nano model used for training
  models/
    best.pt                        # Place your trained license-plate model here
  src/
    __init__.py
    plate_pipeline.py              # Detection, crop, helpers, CSV logging
    strict_plate_reader.py         # Preprocessing + EasyOCR + text cleanup
  dataset/
    Plate Detection/
      data.yaml
      images/
        train/
        val/
      labels/
        train/
        val/
  uploads/                         # Uploaded vehicle images
  static/
    results/                       # Saved annotated/cropped/processed images
  records/
    plate_detections.csv           # Auto-created result log
  runs/
    detect/                        # YOLO training output
```

## Installation

Use Python 3.10 or newer.

```powershell
py -m venv .venv
.\.venv\Scripts\activate
py -m pip install --upgrade pip
pip install -r requirements.txt
```

If `py` does not work on your machine, use `python` instead.

EasyOCR downloads its recognition files the first time it runs, so the first OCR
attempt can be slower than the next ones.

## Where To Place The YOLOv8 Model

Place your trained YOLOv8 license-plate detector here:

```text
models/best.pt
```

The Streamlit sidebar also lets you enter a different `.pt` path if you want to
test another model.

Important:

- `yolov8n.pt` is only the base YOLOv8 model
- `yolov8n.pt` is not already trained for license plates
- the app expects a trained plate detector such as `models/best.pt`

This workspace already contains a trained starter model at `models/best.pt`.

## How The System Works

1. The user uploads a vehicle image.
2. YOLOv8 detects the plate bounding box.
3. The app ranks detections by confidence and keeps up to the selected plate count.
4. Each plate area is cropped with a small padding.
5. Each crop is preprocessed with OpenCV.
6. EasyOCR reads text for each detected plate.
7. Each bounding box is labeled with its own plate index and OCR result, or `UNSURE`.
8. The results are saved to `records/plate_detections.csv`.

## Run The Streamlit App

```powershell
py -m streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

## Step-By-Step App Usage

1. Run `streamlit run app.py`
2. Upload a car or motorcycle image, or choose a sample image from the sidebar
3. Check that the model path points to `models/best.pt`
4. Click `Detect and Read Plate`
5. View:
   - original image with the plate box
   - cropped plate image
   - processed plate image
   - detected text
   - detection confidence
   - OCR confidence
6. Check the CSV log in `records/plate_detections.csv`

## Output Log

Each detection is saved to:

```text
records/plate_detections.csv
```

Columns:

- `date_time`
- `image_filename`
- `plate_number`
- `detection_confidence`
- `ocr_confidence`
- `status`

Possible status examples:

- `ok`
- `no_plate_detected`
- `invalid_or_low_confidence`
- `tiny_plate`

## Beginner Notes About OCR

The default plate regex is:

```text
^[A-Z0-9]{5,10}$
```

This is a general default for many plate styles. If your country or dataset uses
a stricter format, change the regex in the Streamlit sidebar.

If OCR cannot read the plate clearly, the app returns:

```text
UNSURE
```

That is intentional. It is better to say "not confident" than to return a wrong
plate number.

## Recommended Settings For AMD Ryzen 5 7000 Series + 8 GB RAM

For inference in the app:

- Detection confidence: `0.25`
- YOLO image size: `640`
- Max plates: `5`
- High-detail fallback: `On`
- Minimum OCR confidence: `0.60`
- Plate regex: `^[A-Z0-9]{5,10}$`

These settings are the best balance of speed and accuracy for a CPU-only laptop
or desktop with limited RAM.

## Train A Fast YOLOv8 Model

This project already includes `train_custom_yolov8.py`.

### Fast starter training

Good when you want a quick model on Ryzen 5:

```powershell
py train_custom_yolov8.py --epochs 15 --imgsz 416 --batch 8 --workers 2 --threads 6 --device cpu --name plate_detector_fast
```

### Balanced training

Good default for your hardware:

```powershell
py train_custom_yolov8.py
```

Current defaults:

- epochs: `40`
- image size: `512`
- batch: `8`
- workers: `2`
- threads: `6` or lower depending on CPU

### Higher accuracy training

Slower, but usually better:

```powershell
py train_custom_yolov8.py --epochs 60 --imgsz 640 --batch 4 --workers 2 --threads 6 --device cpu --name plate_detector_accurate
```

After training, the script automatically copies the best weights to:

```text
models/best.pt
```

## Test From The Terminal

Run one image from the command line:

```powershell
py predict_image.py "dataset\Plate Detection\images\val\Cars102.png"
```

Example with custom regex:

```powershell
py predict_image.py "path\to\vehicle.jpg" --plate-regex "^[A-Z0-9]{5,10}$" --min-ocr-confidence 0.60
```

Verbose mode:

```powershell
py predict_image.py "path\to\vehicle.jpg" --verbose
```

## Error Handling Included

The project already handles these cases:

- model file is missing
- image file is unreadable
- no license plate is detected
- plate crop is too small for reliable OCR
- OCR runs but cannot read a valid plate clearly

## Tips To Improve Accuracy

- Use clear vehicle images
- Keep the plate visible and not too far away
- Avoid very dark, blurry, or heavily tilted images
- Train on images from the same country and camera style as your real data
- Use more labeled training images if you want better YOLO detection accuracy
- If OCR keeps failing, try a stricter regex that matches your real plate format

## Important Reminder

This is a student-friendly project, not a law-enforcement-grade ANPR system.
Always manually verify important OCR results.
