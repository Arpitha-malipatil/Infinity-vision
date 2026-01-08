# Object Detection Test App - Python

A Python application to test your TFLite object detection model on your laptop before deploying to Android.

## Features

- ✅ Tests the same TFLite model used in Android app
- ✅ Supports all 55 detection classes from labels.txt
- ✅ Displays bounding boxes with class names and confidence scores
- ✅ Calculates estimated distance to objects
- ✅ Works with images and webcam
- ✅ Color-coded detection boxes (safety hazards=red, people=green, vehicles=blue, etc.)

## Installation

Install required dependencies:

```bash
pip install opencv-python tensorflow numpy
```

Or use the requirements file:

```bash
pip install -r requirements_test.txt
```

## Usage

### Automatic Test (Recommended)

Run the auto test script that automatically tests all images in `test_images/` folder:

```bash
python test_detection_auto.py
```

This will:
1. Load the TFLite model from `android_app/android_app/app/src/main/assets/model.tflite`
2. Load labels from `android_app/android_app/app/src/main/assets/labels.txt`
3. Test all images in `test_images/` directory
4. Save results to `test_results/` directory
5. Display results in a window

### Interactive Test

Run the interactive version for more control:

```bash
python test_detection.py
```

Then choose:
1. Test on image file
2. Test on webcam
3. Exit

## Detection Classes

The app supports all 55 detection classes:

**Building & Infrastructure:**
- door, stairs_up, stairs_down, elevator, crosswalk
- traffic_light_red, traffic_light_green, sidewalk_edge
- bus_stop, train_platform, street_sign, wall, window, emergency_exit

**Vehicles:**
- car, bicycle, motorcycle, bus, truck

**People & Personal Items:**
- person, handbag, backpack, clothing, shoes

**Furniture & Appliances:**
- chair, table, sofa, bed, stove, microwave, fridge, refrigerator

**Household Items:**
- bottle, cup, medicine_bottle, keys, phone, light_switch

**Currency & Documents:**
- cash, coin, credit_card, debit_card, document
- printed_text, handwritten_text, label

**Outdoor Objects:**
- trash_bin, pothole, open_hole, drain, pole, signpost

**Safety Hazards:**
- fire, smoke, water

## Output

The app will:
- Print detection results to console
- Save annotated images to `test_results/` folder
- Display results in a window (if display available)

Example output:
```
Detection Results
============================================================
Inference time: 224.82ms
Detected 5 objects:
  1. person              | Confidence: 0.85 | Distance: 2.3m
  2. car                 | Confidence: 0.92 | Distance: 5.1m
  3. traffic_light_red   | Confidence: 0.78 | Distance: 10.0m
```

## Notes

- The model needs to be trained with your custom dataset to detect all these classes
- Current model may detect different classes if it was trained on COCO dataset
- Distance calculation is estimated based on bounding box size
- Confidence threshold can be adjusted in the code (default: 0.3-0.5)

## Troubleshooting

**Model not found:**
- Ensure `model.tflite` exists in `android_app/android_app/app/src/main/assets/`
- Or update the path in the script

**Labels not found:**
- Ensure `labels.txt` exists in `android_app/android_app/app/src/main/assets/`
- Check that labels match your model's classes

**No detections:**
- Try lowering the confidence threshold
- Ensure your model was trained on similar images
- Check that the model input/output format matches YOLOv8

## Next Steps

1. Train your YOLOv8 model with a dataset containing all 55 classes
2. Export the model to TFLite format
3. Replace `model.tflite` in the assets folder
4. Test with this Python app
5. Build and deploy to Android

