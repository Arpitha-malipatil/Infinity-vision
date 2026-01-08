# Training Instructions for 55-Class Object Detection Model

## Overview
This guide will help you train a YOLOv8 model to detect all 55 object classes defined in `labels.txt`.

## Prerequisites

1. **Install Dependencies**
   ```bash
   pip install ultralytics opencv-python
   ```

2. **Prepare Your Dataset**

   You need to create a dataset with images and labels for all 55 classes.

## Dataset Structure

Your dataset should be organized like this:

```
dataset/
├── images/
│   ├── train/          # Training images
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │   └── ...
│   └── val/            # Validation images
│       ├── img1.jpg
│       ├── img2.jpg
│       └── ...
└── labels/
    ├── train/          # Training labels (YOLO format)
    │   ├── img1.txt
    │   ├── img2.txt
    │   └── ...
    └── val/            # Validation labels (YOLO format)
        ├── img1.txt
        ├── img2.txt
        └── ...
```

## Label Format (YOLO Format)

Each label file (`.txt`) should contain one line per object in the image:

```
class_id center_x center_y width height
```

Where:
- `class_id`: Integer from 0-54 (matching the class index in `labels.txt`)
- `center_x`, `center_y`, `width`, `height`: Normalized values (0.0 to 1.0)

Example (`img1.txt`):
```
19 0.5 0.5 0.3 0.4    # person at center
14 0.2 0.3 0.15 0.2   # car
0 0.8 0.6 0.1 0.15    # door
```

## Class IDs Reference

```
0: door                19: person             38: cash
1: stairs_up           20: handbag            39: coin
2: stairs_down         21: backpack           40: credit_card
3: elevator            22: clothing           41: debit_card
4: crosswalk           23: shoes              42: document
5: traffic_light_red   24: chair              43: printed_text
6: traffic_light_green 25: table              44: handwritten_text
7: sidewalk_edge       26: sofa               45: label
8: bus_stop            27: bed                46: trash_bin
9: train_platform      28: stove              47: pothole
10: street_sign        29: microwave          48: open_hole
11: wall               30: fridge             49: drain
12: window             31: refrigerator       50: pole
13: emergency_exit     32: bottle             51: signpost
14: car                33: cup                52: fire
15: bicycle            34: medicine_bottle    53: smoke
16: motorcycle         35: keys               54: water
17: bus                36: phone
18: truck              37: light_switch
```

## Training Steps

### Step 1: Prepare Your Dataset

1. Collect images containing the objects you want to detect
2. Annotate images using a tool like:
   - [LabelImg](https://github.com/tzutalin/labelImg) (Windows/Mac/Linux)
   - [Roboflow](https://roboflow.com/) (Online)
   - [CVAT](https://cvat.org/) (Advanced)

3. Export annotations in YOLO format
4. Organize images and labels into the dataset structure above

### Step 2: Update data.yaml

The `data.yaml` file is already configured with all 55 classes. Make sure it points to your dataset:

```yaml
path: ./dataset
train: images/train
val: images/val
```

### Step 3: Train the Model

Run the training script:

```bash
python train_model.py
```

This will:
- Load pretrained YOLOv8n weights
- Train for 100 epochs
- Save checkpoints every 10 epochs
- Save best model to `runs/detect/custom_55classes/weights/best.pt`

**Training Time:**
- Small dataset (100-500 images): 1-3 hours
- Medium dataset (500-2000 images): 3-8 hours
- Large dataset (2000+ images): 8+ hours

### Step 4: Validate the Model

After training, validate the model:

```python
from ultralytics import YOLO

model = YOLO('runs/detect/custom_55classes/weights/best.pt')
metrics = model.val()
print(f"mAP50: {metrics.box.map50}")
print(f"mAP50-95: {metrics.box.map}")
```

### Step 5: Export to TFLite

Export the trained model to TFLite format for Android:

```bash
python export_to_tflite.py
```

This will:
- Convert `.pt` model to `.tflite`
- Copy to Android assets folder automatically

### Step 6: Test the Model

Test the exported model:

```bash
python webcam_detection.py
```

## Tips for Better Training

1. **Dataset Size**: Aim for at least 100-200 images per class for good results
2. **Image Diversity**: Include images with different:
   - Lighting conditions
   - Angles and perspectives
   - Backgrounds
   - Object sizes

3. **Data Augmentation**: YOLOv8 automatically applies augmentation, but you can adjust in `train_model.py`

4. **Training Parameters**: 
   - Increase `epochs` for better accuracy (but longer training)
   - Adjust `batch` size based on GPU memory
   - Use `device=0` for GPU, `device='cpu'` for CPU training

5. **Early Stopping**: Training stops automatically if no improvement for 50 epochs

## Troubleshooting

**Out of Memory Error:**
- Reduce `batch` size (try 8 or 4)
- Reduce `imgsz` (try 416 instead of 640)

**Poor Detection Results:**
- Add more training images
- Check label quality and accuracy
- Increase training epochs
- Try a larger model (yolov8s.pt or yolov8m.pt)

**Model Not Exporting:**
- Ensure TensorFlow is installed: `pip install tensorflow`
- Check that the model trained successfully

## Quick Start (Minimal Dataset)

If you just want to test the training pipeline:

1. Use the existing sample dataset in `dataset/images/train/` and `dataset/labels/train/`
2. Run: `python train_model.py`
3. This will train on the sample data (may not detect all 55 classes well)

For production use, you need a proper dataset with all 55 classes!

