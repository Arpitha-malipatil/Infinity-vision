"""
Check what classes the model is actually trained on
Diagnoses the mismatch between model and labels
"""

import tensorflow as tf
import numpy as np
import os

def check_model():
    print("=" * 60)
    print("Model Class Check")
    print("=" * 60)
    
    model_path = "android_app/android_app/app/src/main/assets/model.tflite"
    
    if not os.path.exists(model_path):
        alt_path = "android_app/android_app/app/build/intermediates/assets/debug/model.tflite"
        if os.path.exists(alt_path):
            model_path = alt_path
        else:
            print("[ERROR] Model file not found!")
            return
    
    print(f"\nLoading model: {model_path}")
    
    # Load model
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    
    # Get input/output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"\nModel Info:")
    print(f"  Input shape: {input_details[0]['shape']}")
    print(f"  Output shape: {output_details[0]['shape']}")
    
    # Analyze output shape
    output_shape = output_details[0]['shape']
    # YOLOv8 format: [batch, num_classes+4, num_boxes]
    num_classes = output_shape[1] - 4
    num_boxes = output_shape[2]
    
    print(f"\nModel Output Analysis:")
    print(f"  Number of classes: {num_classes}")
    print(f"  Number of detection boxes: {num_boxes}")
    
    # Check labels
    labels_path = "android_app/android_app/app/src/main/assets/labels.txt"
    if os.path.exists(labels_path):
        with open(labels_path, 'r') as f:
            labels = [line.strip() for line in f if line.strip() and not line.startswith('#')]
        
        print(f"\nLabels File:")
        print(f"  Number of classes: {len(labels)}")
        
        print(f"\n[PROBLEM DETECTED!]")
        print(f"  Model has {num_classes} classes")
        print(f"  Labels file has {len(labels)} classes")
        print(f"  Mismatch: {abs(num_classes - len(labels))} classes")
        
        if num_classes > len(labels):
            print(f"\n[ISSUE] Model outputs class IDs 0-{num_classes-1}")
            print(f"        But labels.txt only has classes 0-{len(labels)-1}")
            print(f"        Classes {len(labels)}-{num_classes-1} will show as 'class_XX'")
        
        # Show COCO classes if it's 80 classes
        if num_classes == 80:
            print(f"\n[INFO] Your model appears to be trained on COCO dataset (80 classes)")
            print(f"       COCO classes include: person, car, bicycle, etc.")
            print(f"       But your labels.txt has 55 custom classes")
            print(f"\n[SOLUTION] You need to:")
            print(f"  1. Train a new model with your 55 classes, OR")
            print(f"  2. Update labels.txt to match COCO classes")
        
    print("\n" + "=" * 60)
    print("Why you see wrong detections:")
    print("=" * 60)
    print("When model detects 'person' (COCO class 0),")
    print("it outputs class_id=0")
    print("But labels.txt[0] = 'door'")
    print("So it shows 'door' instead of 'person'!")
    print("\nWhen model detects something with class_id >= 55,")
    print("labels.txt doesn't have that index,")
    print("so it shows 'class_79' or similar")
    print("=" * 60)


if __name__ == "__main__":
    check_model()

