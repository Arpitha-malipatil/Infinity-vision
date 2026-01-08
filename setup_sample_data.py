import os
import shutil

# Create directories
os.makedirs('dataset/images/train', exist_ok=True)
os.makedirs('dataset/images/val', exist_ok=True)
os.makedirs('dataset/labels/train', exist_ok=True)
os.makedirs('dataset/labels/val', exist_ok=True)

# Create a sample image (empty file for now)
with open('dataset/images/train/sample1.jpg', 'w') as f:
    f.write('')

# Create a sample label file
with open('dataset/labels/train/sample1.txt', 'w') as f:
    f.write('0 0.5 0.5 0.2 0.2')  # class_id x_center y_center width height

# Copy to validation set
shutil.copy('dataset/images/train/sample1.jpg', 'dataset/images/val/sample1.jpg')
shutil.copy('dataset/labels/train/sample1.txt', 'dataset/labels/val/sample1.txt')

print("Sample dataset structure created!")
print("\nNote: This is just a placeholder dataset structure.")
print("For actual training, you should:")
print("1. Replace the sample images with your actual training images")
print("2. Create corresponding label files in YOLO format")
print("3. Update the class names in data.yaml")
