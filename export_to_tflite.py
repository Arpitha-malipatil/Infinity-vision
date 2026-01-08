"""
Export Trained YOLOv8 Model to TFLite Format
Converts the trained .pt model to .tflite for Android deployment
"""

from ultralytics import YOLO
import os
import shutil

def main():
    print("=" * 60)
    print("Export YOLOv8 Model to TFLite")
    print("=" * 60)
    
    # Find the best model
    model_paths = [
        "runs/detect/custom_55classes/weights/best.pt",
        "runs/detect/train3/weights/best.pt",
    ]
    
    model_path = None
    for path in model_paths:
        if os.path.exists(path):
            model_path = path
            break
    
    if not model_path:
        print("[ERROR] No trained model found!")
        print("Please train a model first using: python train_model.py")
        print("\nLooking for models in:")
        for path in model_paths:
            print(f"  - {path}")
        return
    
    print(f"\nLoading model: {model_path}")
    
    try:
        # Load the trained model
        model = YOLO(model_path)
        
        print("\nExporting to TFLite format...")
        print("This may take a few minutes...")
        
        # Export to TFLite
        model.export(
            format='tflite',      # Export format
            imgsz=640,           # Image size
            int8=False,          # INT8 quantization (set True for smaller model)
            data='data.yaml',    # Dataset config
            keras=False,         # Export as Keras model
            optimize=False,      # Graph optimization
        )
        
        # Find the exported TFLite file
        export_dir = os.path.dirname(model_path)
        tflite_files = []
        
        # Look for TFLite files in the export directory
        for root, dirs, files in os.walk(export_dir):
            for file in files:
                if file.endswith('.tflite'):
                    tflite_files.append(os.path.join(root, file))
        
        if not tflite_files:
            # Check if it's in a saved_model subdirectory
            saved_model_dir = os.path.join(export_dir, "best_saved_model")
            if os.path.exists(saved_model_dir):
                for file in os.listdir(saved_model_dir):
                    if file.endswith('.tflite'):
                        tflite_files.append(os.path.join(saved_model_dir, file))
        
        if tflite_files:
            # Use the first TFLite file found
            tflite_path = tflite_files[0]
            print(f"\n[OK] TFLite model exported: {tflite_path}")
            
            # Copy to Android assets folder
            android_assets = "android_app/android_app/app/src/main/assets"
            if os.path.exists(android_assets):
                dest_path = os.path.join(android_assets, "model.tflite")
                shutil.copy2(tflite_path, dest_path)
                print(f"[OK] Model copied to Android assets: {dest_path}")
            else:
                print(f"\n[WARNING] Android assets folder not found: {android_assets}")
                print("Please manually copy the model to:")
                print(f"  {android_assets}/model.tflite")
        else:
            print("\n[WARNING] Could not find exported TFLite file")
            print("Please check the export directory manually:")
            print(f"  {export_dir}")
        
        print("\n" + "=" * 60)
        print("Export Complete!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n[ERROR] Export failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

