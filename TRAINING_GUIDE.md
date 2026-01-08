# Training Guide for Accurate Object Detection

## Current Issues
1. **Fan detected as airplane**: The COCO model doesn't have a "fan" class, so it misclassifies fans
2. **Yellow objects detected as banana**: Low confidence threshold causes false positives

## Quick Fix (Already Applied)
- Increased confidence threshold to 0.65
- Added class-specific thresholds (banana: 0.75)
- Added minimum box area filter
- Excluded airplane class to reduce fan misclassification

## Long-term Solution: Train Custom Model with Fan Class

### Step 1: Prepare Your Dataset

Create a dataset folder structure:
```
dataset/
├── images/
│   ├── train/
│   │   ├── fan_001.jpg
│   │   ├── fan_002.jpg
│   │   ├── banana_001.jpg
│   │   └── ...
│   └── val/
│       ├── fan_101.jpg
│       └── ...
└── labels/
    ├── train/
    │   ├── fan_001.txt
    │   ├── fan_002.txt
    │   └── ...
    └── val/
        └── ...
```

### Step 2: Annotate Your Images

Use tools like:
- **LabelImg** (https://github.com/HumanSignal/labelImg)
- **Roboflow** (https://roboflow.com) - online annotation tool
- **CVAT** (https://cvat.org) - advanced annotation

Annotation format (YOLO format - one .txt file per image):
```
class_id center_x center_y width height
```
All values normalized (0-1).

Example for a fan in the center:
```
0 0.5 0.5 0.3 0.3
```

### Step 3: Create data.yaml

Create a `data.yaml` file:
```yaml
path: ./dataset  # dataset root dir
train: images/train  # train images (relative to 'path')
val: images/val  # val images (relative to 'path')

# Classes
names:
  0: fan
  1: banana
  2: apple
  # Add other classes you want to detect
```

### Step 4: Train the Model

Update `train_export_yolov8_model.ipynb`:

```python
from ultralytics import YOLO

# Load a pretrained model
model = YOLO('yolov8n.pt')  # or yolov8s.pt for better accuracy

# Train the model
results = model.train(
    data='data.yaml',
    epochs=100,
    imgsz=640,
    device=0,  # 0 for GPU, 'cpu' for CPU
    batch=16,
    conf=0.25,  # confidence threshold during training
    iou=0.7,
    patience=50,  # early stopping patience
    save=True,
    project='custom_detection',
    name='fan_detection'
)
```

### Step 5: Validate the Model

```python
# Load trained model
model = YOLO('runs/detect/fan_detection/weights/best.pt')

# Validate
metrics = model.val()
print(f"mAP50: {metrics.box.map50}")
print(f"mAP50-95: {metrics.box.map}")
```

### Step 6: Export to TFLite

```python
# Export to TFLite
model.export(format='tflite', imgsz=640)
```

The exported model will be at:
`runs/detect/fan_detection/weights/best_saved_model/best_float32.tflite`

### Step 7: Create Labels File

Create `labels.txt` with your classes (in order):
```
fan
banana
apple
```

### Step 8: Update Android App

1. Copy the `.tflite` model to:
   `android_app/android_app/app/src/main/assets/model.tflite`

2. Copy the `labels.txt` to:
   `android_app/android_app/app/src/main/assets/labels.txt`

3. Rebuild the app in Android Studio

## Tips for Better Accuracy

1. **More Data = Better Accuracy**
   - Aim for at least 100-200 images per class
   - Include various angles, lighting, backgrounds
   - Include edge cases (fans from different angles, different types)

2. **Data Quality**
   - Clear, well-lit images
   - Proper annotations (tight bounding boxes)
   - Balanced dataset (similar number of images per class)

3. **Training Parameters**
   - More epochs (100-200) for better learning
   - Use data augmentation (already enabled by default)
   - Use larger model (yolov8s.pt or yolov8m.pt) for better accuracy

4. **Validation**
   - Keep 20% of data for validation
   - Monitor validation metrics during training
   - Stop if overfitting (val loss increases while train loss decreases)

## Testing Your Model

Before deploying to Android:
```python
# Test on images
model = YOLO('runs/detect/fan_detection/weights/best.pt')
results = model.predict('test_images', conf=0.5, save=True)
```

## Current App Improvements

The app now has:
- ✅ Higher confidence threshold (0.65)
- ✅ Class-specific thresholds (banana: 0.75)
- ✅ Minimum box area filter
- ✅ Airplane class exclusion

These improvements will reduce false positives, but for accurate fan detection, you need to train a custom model.

