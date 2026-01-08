from ultralytics import YOLO
import os

def train_yolov8():
    # Load a pretrained YOLOv8n model
    model = YOLO('yolov8n.pt')  # Load a pretrained model (recommended for training)
    
    # Train the model with your dataset
    results = model.train(
        data='data.yaml',  # Path to your data.yaml
        epochs=100,        # Number of training epochs
        imgsz=640,        # Input image size
        batch=16,         # Batch size (adjust based on your GPU memory)
        device=0,         # 0 for GPU, 'cpu' for CPU
        project='runs',   # Save results to project/runs
        name='train',     # Save results to project/name
        exist_ok=True,    # Overwrite existing project/name if exists
        pretrained=True,  # Whether to use a pretrained model
        optimizer='auto', # Optimizer to use, choices=[SGD, Adam, AdamW, RMSProp, RAdam, auto]
        lr0=0.01,        # Initial learning rate
        lrf=0.01,        # Final learning rate (lr0 * lrf)
        momentum=0.937,   # SGD momentum/Adam beta1
        weight_decay=0.0005,  # Optimizer weight decay 5e-4
        warmup_epochs=3.0,   # Warmup epochs (fractions ok)
        warmup_momentum=0.8,  # Warmup initial momentum
        warmup_bias_lr=0.1,   # Warmup initial bias lr
        box=7.5,         # Box loss gain
        cls=0.5,         # Class loss gain
        dfl=1.5,         # Distribution Focal Loss gain (for classification)
        hsv_h=0.015,     # Image HSV-Hue augmentation (fraction)
        hsv_s=0.7,       # Image HSV-Saturation augmentation (fraction)
        hsv_v=0.4,       # Image HSV-Value augmentation (fraction)
        degrees=0.0,     # Image rotation (+/- deg)
        translate=0.1,   # Image translation (+/- fraction)
        scale=0.5,       # Image scale (+/- gain)
        shear=0.0,       # Image shear (+/- deg)
        perspective=0.0,  # Image perspective (+/- fraction), range 0-0.001
        flipud=0.0,      # Image flip up-down (probability)
        fliplr=0.5,      # Image flip left-right (probability)
        mosaic=1.0,      # Image mosaic (probability)
        mixup=0.0,       # Image mixup (probability)
        copy_paste=0.0,  # Segment copy-paste (probability)
    )
    
    print("Training completed!")

if __name__ == "__main__":
    train_yolov8()
