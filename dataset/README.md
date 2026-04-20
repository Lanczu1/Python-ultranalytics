# Custom Dataset Format

Place your custom YOLOv8 detection dataset here before training.

Expected structure:

```text
dataset/
  data.yaml
  images/
    train/
    val/
  labels/
    train/
    val/
```

Each image must have a matching text label file with the same base filename.
YOLO label rows use this format:

```text
class_id x_center y_center width height
```

Coordinates must be normalized from `0` to `1`.

Example:

```text
0 0.512 0.438 0.221 0.336
```

After adding your dataset, edit `data.yaml` so `names` matches your classes.
