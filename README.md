# YOLOv8 Flask Object Detection App

This project implements the Flask web application requested in
`PT-Week_12_Image_Recognition.md`, excluding the presentation slides.

It includes:

- Home page with an image upload form
- YOLOv8 prediction route using Ultralytics
- Result display with uploaded image, detected image, labels, confidence, and box coordinates
- Custom dataset folder structure for YOLOv8 training
- Training and command-line prediction helper scripts

## System Structure

```text
YOLO-FLASK/
  app.py
  predict_image.py
  train_custom_yolov8.py
  requirements.txt
  pyproject.toml
  dataset/
    data.yaml
    images/
      train/
      val/
    labels/
      train/
      val/
  models/
  static/
    css/
      styles.css
    results/
  templates/
    index.html
  uploads/
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run the Flask App

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

If `models/best.pt` exists, the app uses it. Otherwise, it falls back to
`yolov8n.pt`.

You can also point to a specific model:

```bash
$env:YOLO_MODEL_PATH = "runs/detect/custom_train/weights/best.pt"
python app.py
```

## Add a Custom Dataset

1. Put training images in `dataset/images/train/`.
2. Put validation images in `dataset/images/val/`.
3. Put matching YOLO label files in `dataset/labels/train/` and `dataset/labels/val/`.
4. Edit `dataset/data.yaml` and replace `custom_object` with your class names.

YOLO label format:

```text
class_id x_center y_center width height
```

Values must be normalized from `0` to `1`.

## Train YOLOv8

```bash
python train_custom_yolov8.py --data dataset/data.yaml --epochs 20 --imgsz 640
```

After training, copy the best weights:

```bash
Copy-Item -LiteralPath runs\detect\custom_train\weights\best.pt -Destination models\best.pt
```

Then restart the Flask app.

## Test Prediction from the Terminal

```bash
python predict_image.py path\to\image.jpg
```

The result image is saved to `static/results/prediction.jpg`.
