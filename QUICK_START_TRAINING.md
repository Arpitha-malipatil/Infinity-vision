# Quick Start: Training Your 55-Class Model

## Current Status
❌ **You only have 1 training image** - This is not enough to train a model!

## What You Need

To train a model that detects all 55 classes, you need:

1. **At least 50-100 images per class** (minimum 2,750+ total images)
2. **Properly annotated images** in YOLO format
3. **Training and validation sets** (80% train, 20% validation)

## Quick Solutions

### Option 1: Use Public Datasets (Fastest Start)

Download existing datasets that contain your classes:

1. **COCO Dataset** (has many of your classes):
   - Person, car, bicycle, motorcycle, bus, truck, chair, table, bed, etc.
   - Download: https://cocodataset.org/#download
   - Convert to your 55-class format

2. **Roboflow Universe** (Free datasets):
   - Website: https://universe.roboflow.com/
   - Search for: "door", "stairs", "elevator", "traffic light", etc.
   - Many free datasets available

3. **Open Images Dataset**:
   - Website: https://storage.googleapis.com/openimages/web/index.html
   - Has many object classes

### Option 2: Create Your Own Dataset (Best Results)

1. **Collect Images**:
   - Take photos of doors, stairs, elevators, people, cars, etc.
   - Use diverse angles, lighting, backgrounds
   - Aim for 50-100 images per class

2. **Label Images**:
   - Use **LabelImg**: https://github.com/tzutalin/labelImg
   - Or use **Roboflow** online: https://roboflow.com/
   - Export in YOLO format

3. **Organize Dataset**:
   ```
   dataset/
   ├── images/
   │   ├── train/    (80% of images)
   │   └── val/      (20% of images)
   └── labels/
       ├── train/    (matching label files)
       └── val/      (matching label files)
   ```

### Option 3: Start Small (For Testing)

Train with fewer classes first to test the pipeline:

1. Pick 5-10 classes you have images for
2. Update `data.yaml` to only include those classes
3. Train and test
4. Gradually add more classes

## Next Steps

1. **Get images** (use one of the options above)
2. **Annotate images** (use LabelImg or Roboflow)
3. **Run training**: `python train_model.py`
4. **Export model**: `python export_to_tflite.py`

## Need Help?

- Check `TRAINING_INSTRUCTIONS.md` for detailed guide
- Run `python prepare_dataset.py` to check your dataset
- Label images using LabelImg: https://github.com/tzutalin/labelImg

## Important Notes

- **Training takes time**: Even with GPU, expect 2-8 hours
- **CPU training is slow**: May take 10+ hours
- **More data = better results**: Don't skip on dataset size
- **Quality matters**: Bad labels = bad model

Good luck! 🚀

