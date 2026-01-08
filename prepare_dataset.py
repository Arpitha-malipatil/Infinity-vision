"""
Dataset Preparation Helper
Helps you prepare or download a dataset for training
"""

import os
import shutil
from pathlib import Path

def check_dataset():
    """Check current dataset status"""
    print("=" * 60)
    print("Dataset Status Check")
    print("=" * 60)
    
    dataset_path = "dataset"
    train_images = os.path.join(dataset_path, "images", "train")
    val_images = os.path.join(dataset_path, "images", "val")
    train_labels = os.path.join(dataset_path, "labels", "train")
    val_labels = os.path.join(dataset_path, "labels", "val")
    
    # Check directories
    print("\nDirectory Structure:")
    for path, name in [(train_images, "Train Images"), 
                       (val_images, "Val Images"),
                       (train_labels, "Train Labels"),
                       (val_labels, "Val Labels")]:
        exists = os.path.exists(path)
        status = "[OK]" if exists else "[MISSING]"
        print(f"  {status} {name}: {path}")
        
        if exists:
            files = [f for f in os.listdir(path) if not f.startswith('.')]
            print(f"      Files: {len(files)}")
    
    # Count valid images
    print("\nValid Images:")
    train_imgs = []
    val_imgs = []
    
    if os.path.exists(train_images):
        train_imgs = [f for f in os.listdir(train_images) 
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if os.path.exists(val_images):
        val_imgs = [f for f in os.listdir(val_images) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    print(f"  Training: {len(train_imgs)} images")
    print(f"  Validation: {len(val_imgs)} images")
    
    # Check labels
    train_lbls = []
    val_lbls = []
    
    if os.path.exists(train_labels):
        train_lbls = [f for f in os.listdir(train_labels) 
                     if f.endswith('.txt')]
    
    if os.path.exists(val_labels):
        val_lbls = [f for f in os.listdir(val_labels) 
                   if f.endswith('.txt')]
    
    print(f"\nLabels:")
    print(f"  Training: {len(train_lbls)} label files")
    print(f"  Validation: {len(val_lbls)} label files")
    
    # Check matching
    print("\nLabel-Image Matching:")
    train_matched = sum(1 for img in train_imgs 
                       if os.path.splitext(img)[0] + '.txt' in train_lbls)
    val_matched = sum(1 for img in val_imgs 
                     if os.path.splitext(img)[0] + '.txt' in val_lbls)
    
    print(f"  Training: {train_matched}/{len(train_imgs)} images have labels")
    print(f"  Validation: {val_matched}/{len(val_imgs)} images have labels")
    
    # Summary
    print("\n" + "=" * 60)
    if len(train_imgs) == 0:
        print("[ERROR] No training images found!")
        print("\nYou need to:")
        print("1. Add images to dataset/images/train/")
        print("2. Create corresponding label files in dataset/labels/train/")
        print("3. Label files should be in YOLO format")
    elif train_matched < len(train_imgs):
        print(f"[WARNING] {len(train_imgs) - train_matched} images missing labels!")
        print("Each image needs a corresponding .txt file with annotations")
    elif len(train_imgs) < 50:
        print(f"[WARNING] Only {len(train_imgs)} training images")
        print("For good results, you need at least 50-100 images per class")
        print(f"With 55 classes, aim for 2,750+ total images minimum")
    else:
        print("[OK] Dataset looks ready for training!")
    
    print("=" * 60)
    
    return len(train_imgs), train_matched


def create_sample_structure():
    """Create sample dataset structure"""
    print("\nCreating dataset structure...")
    
    dirs = [
        "dataset/images/train",
        "dataset/images/val",
        "dataset/labels/train",
        "dataset/labels/val"
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"  Created: {dir_path}")
    
    print("\n[OK] Dataset structure created!")
    print("\nNext steps:")
    print("1. Add your images to dataset/images/train/ and dataset/images/val/")
    print("2. Annotate images using LabelImg (https://github.com/tzutalin/labelImg)")
    print("3. Save labels in YOLO format to dataset/labels/train/ and dataset/labels/val/")
    print("4. Each label file should match image filename (e.g., img1.jpg -> img1.txt)")


def download_coco_sample():
    """Download COCO128 sample dataset"""
    print("\n" + "=" * 60)
    print("Download COCO128 Sample Dataset")
    print("=" * 60)
    print("\nThis will download a sample dataset with 80 COCO classes")
    print("It's useful for testing but won't match your 55 custom classes")
    print("\nFor your 55 classes, you need to create your own dataset")
    
    response = input("\nDownload COCO128 sample? (y/n): ").strip().lower()
    
    if response == 'y':
        try:
            from ultralytics.data.utils import download
            print("\nDownloading COCO128...")
            # This will download to a default location
            # We'll need to copy it to our dataset structure
            print("[INFO] Use: from ultralytics import YOLO; YOLO('yolov8n.pt').train(data='coco128.yaml')")
            print("This downloads COCO128 automatically")
        except Exception as e:
            print(f"[ERROR] {e}")
            print("\nYou can manually download datasets from:")
            print("- Roboflow: https://roboflow.com/")
            print("- Kaggle: https://www.kaggle.com/datasets")
            print("- Open Images: https://storage.googleapis.com/openimages/web/index.html")


def show_labeling_tools():
    """Show information about labeling tools"""
    print("\n" + "=" * 60)
    print("Image Labeling Tools")
    print("=" * 60)
    print("\n1. LabelImg (Recommended for beginners)")
    print("   - Free, open-source")
    print("   - Download: https://github.com/tzutalin/labelImg")
    print("   - Supports YOLO format export")
    print("   - Works on Windows/Mac/Linux")
    
    print("\n2. Roboflow (Online, easiest)")
    print("   - Free tier available")
    print("   - Website: https://roboflow.com/")
    print("   - Upload images, label online")
    print("   - Auto-exports in YOLO format")
    
    print("\n3. CVAT (Advanced)")
    print("   - Professional tool")
    print("   - Website: https://cvat.org/")
    print("   - More features, steeper learning curve")
    
    print("\n4. Label Studio (Open source)")
    print("   - Website: https://labelstud.io/")
    print("   - Flexible annotation tool")


def main():
    print("=" * 60)
    print("Dataset Preparation Helper")
    print("=" * 60)
    
    # Check current status
    train_count, matched = check_dataset()
    
    print("\nOptions:")
    print("1. Create dataset structure")
    print("2. Show labeling tools info")
    print("3. Check dataset again")
    print("4. Exit")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == "1":
        create_sample_structure()
    elif choice == "2":
        show_labeling_tools()
    elif choice == "3":
        check_dataset()
    elif choice == "4":
        print("Exiting...")
    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()

