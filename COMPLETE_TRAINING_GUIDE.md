# Complete Training Guide - All 55 Classes

## Your Detection Classes

### Building & Infrastructure (15 classes)
1. door
2. stairs_up
3. stairs_down
4. elevator
5. crosswalk
6. traffic_light_red
7. traffic_light_green
8. sidewalk_edge
9. bus_stop
10. train_platform
11. street_sign
12. wall
13. window
14. emergency_exit

### Vehicles (5 classes)
15. car
16. bicycle
17. motorcycle
18. bus
19. truck

### People & Personal Items (5 classes)
20. person
21. handbag
22. backpack
23. clothing
24. shoes

### Furniture & Appliances (8 classes)
25. chair
26. table
27. sofa
28. bed
29. stove
30. microwave
31. fridge
32. refrigerator

### Household Items (6 classes)
33. bottle
34. cup
35. medicine_bottle
36. keys
37. phone
38. light_switch

### Currency & Documents (8 classes)
39. cash
40. coin
41. credit_card
42. debit_card
43. document
44. printed_text
45. handwritten_text
46. label

### Outdoor Objects (6 classes)
47. trash_bin
48. pothole
49. open_hole
50. drain
51. pole
52. signpost

### Safety Hazards (3 classes)
53. fire
54. smoke
55. water

**Total: 55 classes**

## Step-by-Step Training Process

### Step 1: Prepare Your Dataset

You need images with labels for ALL 55 classes.

#### Dataset Requirements:
- **Minimum**: 50-100 images per class = 2,750-5,500 total images
- **Recommended**: 100-200 images per class = 5,500-11,000 total images
- **Split**: 80% training, 20% validation

#### Dataset Structure:
```
dataset/
├── images/
│   ├── train/          # 80% of your images
│   │   ├── img001.jpg
│   │   ├── img002.jpg
│   │   └── ...
│   └── val/            # 20% of your images
│       ├── img001.jpg
│       ├── img002.jpg
│       └── ...
└── labels/
    ├── train/          # Training labels (YOLO format)
    │   ├── img001.txt
    │   ├── img002.txt
    │   └── ...
    └── val/            # Validation labels
        ├── img001.txt
        ├── img002.txt
        └── ...
```

### Step 2: Label Your Images

#### Option A: Use LabelImg (Recommended)
1. Download: https://github.com/tzutalin/labelImg
2. Open LabelImg
3. Open directory: `dataset/images/train/`
4. Set output directory: `dataset/labels/train/`
5. Change format to YOLO (not PascalVOC)
6. Label each object in each image
7. Save (creates .txt file automatically)

#### Option B: Use Roboflow (Easiest - Online)
1. Go to: https://roboflow.com/
2. Create free account
3. Upload images
4. Label online (drag boxes, type class names)
5. Export in YOLO format
6. Download and extract to `dataset/` folder

#### Label Format (YOLO):
Each `.txt` file should contain one line per object:
```
class_id center_x center_y width height
```

Example (`img001.txt`):
```
19 0.5 0.5 0.3 0.4    # person at center
14 0.2 0.3 0.15 0.2   # car
0 0.8 0.6 0.1 0.15    # door
```

All values are normalized (0.0 to 1.0).

### Step 3: Verify Dataset

Run the dataset checker:
```bash
python prepare_dataset.py
```

This will show:
- Number of images
- Number of labels
- Matching status
- Any issues

### Step 4: Train the Model

Once you have your dataset ready:

```bash
python train_model.py
```

**Training Parameters:**
- Model: YOLOv8n (nano - fastest, good for mobile)
- Epochs: 100 (will stop early if no improvement)
- Image size: 640x640
- Batch size: 8 (CPU) or 16 (GPU)
- Device: Auto-detects (CPU or GPU)

**Training Time:**
- Small dataset (2,750 images): 2-4 hours (GPU) or 8-12 hours (CPU)
- Medium dataset (5,500 images): 4-8 hours (GPU) or 12-24 hours (CPU)
- Large dataset (11,000+ images): 8+ hours (GPU) or 24+ hours (CPU)

**During Training:**
- Model saves checkpoints every 10 epochs
- Best model saved to: `runs/detect/custom_55classes/weights/best.pt`
- Training graphs saved automatically
- You can stop anytime (Ctrl+C) and resume later

### Step 5: Validate the Model

After training, check the results:

```python
from ultralytics import YOLO

model = YOLO('runs/detect/custom_55classes/weights/best.pt')
metrics = model.val()

print(f"mAP50: {metrics.box.map50:.4f}")
print(f"mAP50-95: {metrics.box.map:.4f}")
```

**Good Results:**
- mAP50 > 0.7 = Excellent
- mAP50 > 0.5 = Good
- mAP50 > 0.3 = Acceptable (may need more data)

### Step 6: Export to TFLite

Convert the trained model for Android:

```bash
python export_to_tflite.py
```

This will:
1. Convert `.pt` to `.tflite`
2. Copy to Android assets folder automatically
3. Ready to use in Android app!

### Step 7: Test the Model

Test on your laptop:
```bash
python webcam_detection.py
```

Test on images:
```bash
python test_detection_auto.py
```

## Quick Start (If You Have No Dataset Yet)

### Option 1: Download Public Datasets

1. **Roboflow Universe** (Free datasets):
   - https://universe.roboflow.com/
   - Search for: "door", "stairs", "person", "car", etc.
   - Download multiple datasets
   - Combine them

2. **COCO Dataset** (Has many of your classes):
   - https://cocodataset.org/#download
   - Has: person, car, bicycle, motorcycle, bus, truck, chair, table, bed, etc.
   - Convert to your 55-class format

3. **Open Images Dataset**:
   - https://storage.googleapis.com/openimages/web/index.html
   - Large dataset with many classes

### Option 2: Start Small

Train with just 5-10 classes first:
1. Pick classes you have images for (e.g., person, car, chair, door, phone)
2. Update `data.yaml` to only include those classes
3. Train and test
4. Gradually add more classes as you get more data

### Option 3: Use Your Own Photos

1. Take photos with your phone of:
   - Doors, stairs, elevators in your building
   - People, cars, bicycles on the street
   - Furniture, appliances in your home
   - Objects you want to detect

2. Transfer to computer
3. Label using LabelImg or Roboflow
4. Organize in dataset folder
5. Train!

## Tips for Better Results

### 1. Image Quality
- Use clear, well-lit images
- Avoid blurry or dark images
- Include objects at different angles
- Vary backgrounds

### 2. Label Accuracy
- Draw bounding boxes tightly around objects
- Don't include too much background
- Label ALL visible objects in each image
- Double-check class names match exactly

### 3. Dataset Diversity
- Different lighting (day, night, indoor, outdoor)
- Different angles and perspectives
- Different object sizes (close, far)
- Different backgrounds
- Different weather conditions (for outdoor objects)

### 4. Training Tips
- Start with YOLOv8n (fastest)
- If results are poor, try YOLOv8s (small) or YOLOv8m (medium)
- Increase epochs if model is still improving
- Use data augmentation (enabled by default)

## Troubleshooting

### "No valid images found"
- Check image formats (JPG, PNG)
- Ensure labels match image filenames
- Verify label format (YOLO, not PascalVOC)

### "Out of memory"
- Reduce batch size (try 4 or 2)
- Reduce image size (try 416 instead of 640)
- Use smaller model (yolov8n)

### "Poor detection results"
- Add more training images
- Check label quality
- Increase training epochs
- Try larger model (yolov8s or yolov8m)

### "Model not detecting my classes"
- Verify labels.txt matches data.yaml
- Check class IDs are correct (0-54)
- Ensure model was trained on your dataset

## Next Steps

1. **Collect images** for all 55 classes
2. **Label images** using LabelImg or Roboflow
3. **Organize dataset** in correct structure
4. **Run training**: `python train_model.py`
5. **Export model**: `python export_to_tflite.py`
6. **Test**: `python webcam_detection.py`

## Files You Need

- ✅ `data.yaml` - Already configured with 55 classes
- ✅ `labels.txt` - Already has 55 classes (backed up)
- ✅ `train_model.py` - Training script ready
- ✅ `export_to_tflite.py` - Export script ready
- ⚠️ **You need**: Dataset with images and labels

Good luck! 🚀

