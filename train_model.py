"""
Train YOLOv8 Model for Object Detection
Trains a custom YOLOv8 model with 55 detection classes
"""

from ultralytics import YOLO
import os

def main():
    print("=" * 60)
    print("YOLOv8 Custom Model Training")
    print("=" * 60)
    
    # Check if data.yaml exists
    if not os.path.exists('data.yaml'):
        print("[ERROR] data.yaml not found!")
        print("Please ensure data.yaml exists in the current directory")
        return
    
    # Check dataset structure
    dataset_path = "dataset"
    train_images = os.path.join(dataset_path, "images", "train")
    val_images = os.path.join(dataset_path, "images", "val")
    
    if not os.path.exists(train_images):
        print(f"[ERROR] Training images directory not found: {train_images}")
        print("\nDataset structure should be:")
        print("dataset/")
        print("  images/")
        print("    train/  (training images)")
        print("    val/    (validation images)")
        print("  labels/")
        print("    train/  (training labels in YOLO format)")
        print("    val/    (validation labels in YOLO format)")
        return
    
    # Count images
    train_count = len([f for f in os.listdir(train_images) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    val_count = len([f for f in os.listdir(val_images) if os.path.exists(val_images) and f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    
    print(f"\nDataset Info:")
    print(f"  Training images: {train_count}")
    print(f"  Validation images: {val_count}")
    
    if train_count == 0:
        print("\n[WARNING] No training images found!")
        print("Please add training images to dataset/images/train/")
        print("And corresponding labels to dataset/labels/train/")
        return
    
    # Check for GPU
    import torch
    if torch.cuda.is_available():
        device = 0
        device_name = "GPU (CUDA)"
    else:
        device = 'cpu'
        device_name = "CPU"
        print(f"\n[INFO] No GPU detected, using CPU (training will be slower)")
    
    # Load pretrained model
    print("\nLoading pretrained YOLOv8n model...")
    model = YOLO('yolov8n.pt')  # This will download if not exists
    
    print("\n" + "=" * 60)
    print("Starting Training...")
    print("=" * 60)
    print("\nTraining Parameters:")
    print("  Model: YOLOv8n (nano - fastest)")
    print("  Epochs: 100")
    print("  Image size: 640x640")
    print("  Batch size: 8" if device == 'cpu' else "  Batch size: 16")
    print(f"  Device: {device_name}")
    print("\nNote: Training may take several hours depending on dataset size")
    if device == 'cpu':
        print("      CPU training is slower - consider using fewer epochs for testing")
    print("=" * 60)
    
    # Train the model
    try:
        results = model.train(
            data='data.yaml',      # Dataset configuration
            epochs=100,            # Number of training epochs
            imgsz=640,             # Image size
            batch=8 if device == 'cpu' else 16,  # Smaller batch for CPU
            device=device,         # Auto-detect device
            workers=8,             # Number of worker threads
            patience=50,           # Early stopping patience
            save=True,             # Save checkpoints
            save_period=10,        # Save checkpoint every N epochs
            project='runs/detect', # Project directory
            name='custom_55classes', # Experiment name
            exist_ok=True,         # Overwrite existing experiment
            pretrained=True,       # Use pretrained weights
            optimizer='auto',      # Optimizer
            verbose=True,         # Verbose output
            seed=0,                # Random seed
            deterministic=True,   # Deterministic mode
            single_cls=False,     # Multi-class detection
            rect=False,           # Rectangular training
            cos_lr=False,         # Cosine LR scheduler
            close_mosaic=10,      # Disable mosaic augmentation for last N epochs
            resume=False,          # Resume training
            amp=True,             # Automatic Mixed Precision
            fraction=1.0,         # Dataset fraction to use
            profile=False,        # Profile ONNX and TensorRT speeds
            freeze=None,          # Freeze layers
            lr0=0.01,            # Initial learning rate
            lrf=0.01,            # Final learning rate
            momentum=0.937,       # SGD momentum
            weight_decay=0.0005,  # Weight decay
            warmup_epochs=3.0,    # Warmup epochs
            warmup_momentum=0.8,  # Warmup momentum
            warmup_bias_lr=0.1,   # Warmup bias learning rate
            box=7.5,              # Box loss gain
            cls=0.5,              # Class loss gain
            dfl=1.5,              # DFL loss gain
        )
        
        print("\n" + "=" * 60)
        print("Training Completed!")
        print("=" * 60)
        print(f"\nBest model saved to: runs/detect/custom_55classes/weights/best.pt")
        print(f"Last model saved to: runs/detect/custom_55classes/weights/last.pt")
        print("\nNext steps:")
        print("1. Validate the model: python validate_model.py")
        print("2. Export to TFLite: python export_to_tflite.py")
        print("3. Copy model.tflite to android_app/android_app/app/src/main/assets/")
        
    except Exception as e:
        print(f"\n[ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

