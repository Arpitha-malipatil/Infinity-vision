"""
Create COCO labels file to match the 80-class model
This will fix the detection display temporarily
"""

coco_classes = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
    'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
    'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush'
]

def create_coco_labels():
    """Create labels.txt with COCO classes"""
    labels_path = "android_app/android_app/app/src/main/assets/labels.txt"
    backup_path = "android_app/android_app/app/src/main/assets/labels_55classes_backup.txt"
    
    # Backup original
    if os.path.exists(labels_path):
        import shutil
        shutil.copy2(labels_path, backup_path)
        print(f"[OK] Backed up original labels to: {backup_path}")
    
    # Write COCO labels
    with open(labels_path, 'w') as f:
        for i, class_name in enumerate(coco_classes):
            f.write(f"{class_name}\n")
    
    print(f"\n[OK] Created COCO labels file with {len(coco_classes)} classes")
    print(f"     Saved to: {labels_path}")
    print(f"\nNow your detections should show correct class names!")
    print(f"Try running: python webcam_detection.py")
    print(f"\nNote: This is temporary. To detect your 55 custom classes,")
    print(f"      you need to train a new model with your dataset.")

if __name__ == "__main__":
    import os
    print("=" * 60)
    print("Create COCO Labels File")
    print("=" * 60)
    print("\nThis will update labels.txt to match the 80-class COCO model")
    print("Your original 55-class labels will be backed up")
    print("=" * 60)
    
    create_coco_labels()

