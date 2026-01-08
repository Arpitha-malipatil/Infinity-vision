"""
Test Model Accuracy - Check if model is working correctly
"""

import cv2
import numpy as np
import tensorflow as tf
import os

def test_model():
    print("=" * 60)
    print("Model Accuracy Test")
    print("=" * 60)
    
    model_path = "android_app/android_app/app/src/main/assets/model.tflite"
    
    if not os.path.exists(model_path):
        alt_path = "android_app/android_app/app/build/intermediates/assets/debug/model.tflite"
        if os.path.exists(alt_path):
            model_path = alt_path
    
    print(f"\nLoading model: {model_path}")
    
    # Load model
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"Input shape: {input_details[0]['shape']}")
    print(f"Output shape: {output_details[0]['shape']}")
    
    # Create a test image (simple colored square)
    test_image = np.ones((640, 640, 3), dtype=np.uint8) * 128  # Gray image
    test_image = test_image.astype(np.float32) / 255.0
    test_input = np.expand_dims(test_image, axis=0)
    
    print("\nRunning inference on test image...")
    interpreter.set_tensor(input_details[0]['index'], test_input)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.4f}, {output.max():.4f}]")
    
    # Check if output looks reasonable
    output_flat = output.flatten()
    non_zero = np.count_nonzero(output_flat)
    print(f"Non-zero values: {non_zero}/{len(output_flat)} ({100*non_zero/len(output_flat):.2f}%)")
    
    # Check for NaN or Inf
    has_nan = np.isnan(output).any()
    has_inf = np.isinf(output).any()
    print(f"Has NaN: {has_nan}")
    print(f"Has Inf: {has_inf}")
    
    if has_nan or has_inf:
        print("\n[ERROR] Model output contains NaN or Inf values!")
        print("Model may be corrupted or incompatible")
    
    print("\n" + "=" * 60)
    print("Recommendations:")
    print("=" * 60)
    print("1. Try increasing confidence threshold (0.7-0.8)")
    print("2. Check if model file is correct/complete")
    print("3. Try a different model or retrain")
    print("4. Ensure good lighting and clear objects in view")
    print("=" * 60)

if __name__ == "__main__":
    test_model()

