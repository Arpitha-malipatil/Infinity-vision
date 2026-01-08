import os
import zipfile
import requests
from tqdm import tqdm

def download_file(url, filename):
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        total_size = int(r.headers.get('content-length', 0))
        block_size = 1024  # 1 Kibibyte
        t = tqdm(total=total_size, unit='iB', unit_scale=True)
        with open(filename, 'wb') as f:
            for data in r.iter_content(block_size):
                t.update(len(data))
                f.write(data)
        t.close()

def main():
    # Create dataset directory structure
    os.makedirs('dataset/images/train', exist_ok=True)
    os.makedirs('dataset/images/val', exist_ok=True)
    os.makedirs('dataset/labels/train', exist_ok=True)
    os.makedirs('dataset/labels/val', exist_ok=True)
    
    # Download a small sample dataset (COCO128)
    print("Downloading sample dataset (COCO128)...")
    url = "https://github.com/ultralytics/yolov5/releases/download/v1.0/coco128.zip"
    zip_path = "coco128.zip"
    
    # Download the dataset
    download_file(url, zip_path)
    
    # Extract the dataset
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall('dataset')
    
    # Clean up
    os.remove(zip_path)
    
    # Move files to the correct directory structure
    os.rename('dataset/coco128/images/train2017', 'dataset/images/train')
    os.rename('dataset/coco128/labels/train2017', 'dataset/labels/train')
    
    # For this example, we'll use the same images for validation
    # In a real scenario, you should have separate validation data
    print("Preparing validation data...")
    import shutil
    from glob import glob
    
    # Copy a subset of training data to validation
    train_images = sorted(glob('dataset/images/train/*.jpg'))
    val_images = train_images[:20]  # Use first 20 images for validation
    
    for img_path in val_images:
        # Move image to val folder
        img_name = os.path.basename(img_path)
        shutil.move(img_path, f'dataset/images/val/{img_name}')
        
        # Move corresponding label
        label_name = os.path.splitext(img_name)[0] + '.txt'
        src_label = f'dataset/labels/train/{label_name}'
        if os.path.exists(src_label):
            shutil.move(src_label, f'dataset/labels/val/{label_name}')
    
    # Remove the empty coco128 directory
    shutil.rmtree('dataset/coco128', ignore_errors=True)
    
    print("\nSample dataset downloaded and prepared!")
    print("Dataset structure:")
    print("dataset/")
    print("├── images/")
    print("│   ├── train/     # Training images")
    print("│   └── val/       # Validation images")
    print("└── labels/")
    print("    ├── train/     # Training labels")
    print("    └── val/       # Validation labels")
    print("\nNote: This is a sample dataset. For your actual project, you should:")
    print("1. Replace the images in dataset/images/train and dataset/images/val with your own images")
    print("2. Annotate them in YOLO format and place the .txt files in the corresponding labels folders")
    print("3. Update the class names in data.yaml to match your classes")

if __name__ == "__main__":
    main()
