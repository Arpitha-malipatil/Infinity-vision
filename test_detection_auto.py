"""
Object Detection Test App - Auto Run Version
Automatically tests the TFLite model on test images
"""

import cv2
import numpy as np
import tensorflow as tf
import os
import sys
import time
import math
from typing import List, Tuple

class ObjectDetector:
    def __init__(self, model_path: str, labels_path: str):
        """Initialize the TFLite detector"""
        self.model_path = model_path
        self.labels_path = labels_path
        self.interpreter = None
        self.labels = []
        self.input_details = None
        self.output_details = None
        self.input_shape = None
        
        self.load_model()
        self.load_labels()
    
    def load_model(self):
        """Load the TFLite model"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        print(f"Loading model from: {self.model_path}")
        self.interpreter = tf.lite.Interpreter(model_path=self.model_path)
        self.interpreter.allocate_tensors()
        
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        # Get input shape
        self.input_shape = self.input_details[0]['shape']
        print(f"[OK] Model loaded successfully")
        print(f"  Input shape: {self.input_shape}")
    
    def load_labels(self):
        """Load class labels from file"""
        if not os.path.exists(self.labels_path):
            raise FileNotFoundError(f"Labels file not found: {self.labels_path}")
        
        print(f"\nLoading labels from: {self.labels_path}")
        with open(self.labels_path, 'r') as f:
            for line in f:
                line = line.strip()
                # Skip comments and empty lines
                if line and not line.startswith('#'):
                    self.labels.append(line)
        
        print(f"[OK] Loaded {len(self.labels)} labels:")
        for i, label in enumerate(self.labels):
            print(f"  {i}: {label}")
        return self.labels
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for model input"""
        # Get model input size
        input_height = self.input_shape[1]
        input_width = self.input_shape[2]
        
        # Resize image
        resized = cv2.resize(image, (input_width, input_height))
        
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1] and convert to float32
        normalized = rgb_image.astype(np.float32) / 255.0
        
        # Add batch dimension
        input_data = np.expand_dims(normalized, axis=0)
        
        return input_data
    
    def postprocess_output(self, output: np.ndarray, 
                          original_height: int, 
                          original_width: int,
                          conf_threshold: float = 0.5) -> List[dict]:
        """Post-process model output to get bounding boxes"""
        detections = []
        
        # YOLOv8 output format: [batch, num_classes+4, num_boxes]
        # Each box: [x_center, y_center, width, height, class1_conf, class2_conf, ...]
        
        output = output[0]  # Remove batch dimension
        
        num_boxes = output.shape[1]
        num_classes = output.shape[0] - 4
        
        print(f"\nProcessing output: {output.shape}")
        print(f"  Number of boxes: {num_boxes}")
        print(f"  Number of classes: {num_classes}")
        
        for i in range(num_boxes):
            # Extract box coordinates (normalized 0-1)
            x_center = output[0, i]
            y_center = output[1, i]
            width = output[2, i]
            height = output[3, i]
            
            # Extract class confidences
            class_scores = output[4:, i]
            
            # Get best class
            class_id = np.argmax(class_scores)
            confidence = class_scores[class_id]
            
            if confidence < conf_threshold:
                continue
            
            # Convert normalized coordinates to pixel coordinates
            x1 = int((x_center - width / 2) * original_width)
            y1 = int((y_center - height / 2) * original_height)
            x2 = int((x_center + width / 2) * original_width)
            y2 = int((y_center + height / 2) * original_height)
            
            # Clamp to image boundaries
            x1 = max(0, min(x1, original_width))
            y1 = max(0, min(y1, original_height))
            x2 = max(0, min(x2, original_width))
            y2 = max(0, min(y2, original_height))
            
            # Calculate distance (similar to Android app)
            box_area = width * height
            distance = self.calculate_distance(box_area)
            
            # Get class name
            class_name = self.labels[class_id] if class_id < len(self.labels) else f"class_{class_id}"
            
            detections.append({
                'bbox': [x1, y1, x2, y2],
                'class_id': class_id,
                'class_name': class_name,
                'confidence': float(confidence),
                'distance': distance
            })
        
        return detections
    
    def calculate_distance(self, box_area: float) -> float:
        """Calculate estimated distance in centimeters based on bounding box area"""
        # Reference: average object area at 100cm distance (calibrated value)
        reference_area = 0.15  # Normalized area at 1 meter
        reference_distance = 100.0  # 100 cm = 1 meter
        
        # Prevent division by zero
        if box_area <= 0.001:
            return 1000.0
        
        # Simple inverse relationship: distance = referenceDistance * sqrt(referenceArea / boxArea)
        distance = reference_distance * math.sqrt(reference_area / box_area)
        
        # Clamp distance to reasonable range (20cm to 1000cm)
        return max(20.0, min(1000.0, distance))
    
    def detect(self, image: np.ndarray, conf_threshold: float = 0.5) -> Tuple[List[dict], float]:
        """Run detection on an image"""
        original_height, original_width = image.shape[:2]
        
        # Preprocess
        input_data = self.preprocess_image(image)
        
        # Run inference
        start_time = time.time()
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        
        # Get output
        output = self.interpreter.get_tensor(self.output_details[0]['index'])
        inference_time = (time.time() - start_time) * 1000  # Convert to ms
        
        # Post-process
        detections = self.postprocess_output(output, original_height, original_width, conf_threshold)
        
        return detections, inference_time
    
    def draw_detections(self, image: np.ndarray, detections: List[dict]) -> np.ndarray:
        """Draw bounding boxes and labels on image"""
        result_image = image.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class_name']
            confidence = det['confidence']
            distance = det['distance']
            
            # Choose color based on class
            color = self.get_color_for_class(class_name)
            
            # Draw bounding box
            cv2.rectangle(result_image, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label text
            distance_text = self.format_distance(distance)
            label = f"{class_name} {confidence:.2f} ({distance_text})"
            
            # Draw label background
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                result_image,
                (x1, y1 - text_height - baseline - 5),
                (x1 + text_width, y1),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                result_image,
                label,
                (x1, y1 - baseline - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )
        
        return result_image
    
    def get_color_for_class(self, class_name: str) -> Tuple[int, int, int]:
        """Get color for different class categories"""
        # Safety hazards - red
        if class_name in ['fire', 'smoke', 'pothole', 'open_hole']:
            return (0, 0, 255)
        
        # People - green
        if class_name == 'person':
            return (0, 255, 0)
        
        # Vehicles - blue
        if class_name in ['car', 'bicycle', 'motorcycle', 'bus', 'truck']:
            return (255, 0, 0)
        
        # Building infrastructure - yellow
        if class_name in ['door', 'stairs_up', 'stairs_down', 'elevator', 'emergency_exit']:
            return (0, 255, 255)
        
        # Default - cyan
        return (255, 255, 0)
    
    def format_distance(self, distance_cm: float) -> str:
        """Format distance for display"""
        if distance_cm < 100:
            return f"{int(distance_cm)}cm"
        else:
            meters = distance_cm / 100.0
            if meters < 10:
                return f"{meters:.1f}m"
            else:
                return f"{int(meters)}m"


def test_image(image_path: str, model_path: str, labels_path: str):
    """Test detection on a single image"""
    print("\n" + "=" * 60)
    print(f"Testing image: {image_path}")
    print("=" * 60)
    
    # Load detector
    detector = ObjectDetector(model_path, labels_path)
    
    # Load image
    if not os.path.exists(image_path):
        print(f"[ERROR] Image file not found: {image_path}")
        return
    
    print(f"\nLoading image: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print(f"[ERROR] Could not load image: {image_path}")
        return
    
    print(f"[OK] Image loaded: {image.shape[1]}x{image.shape[0]} pixels")
    
    # Run detection
    print("\nRunning detection...")
    detections, inference_time = detector.detect(image, conf_threshold=0.3)
    
    # Print results
    print(f"\n{'=' * 60}")
    print(f"Detection Results")
    print(f"{'=' * 60}")
    print(f"Inference time: {inference_time:.2f}ms")
    print(f"Detected {len(detections)} objects:")
    
    if detections:
        for i, det in enumerate(detections, 1):
            distance_text = detector.format_distance(det['distance'])
            print(f"  {i}. {det['class_name']:20s} | Confidence: {det['confidence']:.2f} | Distance: {distance_text}")
    else:
        print("  No objects detected (try lowering confidence threshold)")
    
    # Draw results
    result_image = detector.draw_detections(image, detections)
    
    # Save result
    output_dir = "test_results"
    os.makedirs(output_dir, exist_ok=True)
    
    filename = os.path.basename(image_path)
    name, ext = os.path.splitext(filename)
    output_path = os.path.join(output_dir, f"{name}_detected{ext}")
    
    cv2.imwrite(output_path, result_image)
    print(f"\n[OK] Result saved to: {output_path}")
    
    # Display result (if display available)
    try:
        cv2.imshow("Detection Result", result_image)
        print("\nPress any key to close the window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except:
        print("(Display not available, but image saved)")


def main():
    """Main function"""
    print("=" * 60)
    print("Object Detection Test App - Auto Run")
    print("=" * 60)
    
    # Default paths
    model_path = "android_app/android_app/app/src/main/assets/model.tflite"
    labels_path = "android_app/android_app/app/src/main/assets/labels.txt"
    
    # Check if model exists, try alternative paths
    if not os.path.exists(model_path):
        # Try build path
        alt_path = "android_app/android_app/app/build/intermediates/assets/debug/model.tflite"
        if os.path.exists(alt_path):
            model_path = alt_path
            print(f"Using model from build directory")
        else:
            print("[ERROR] Model file not found!")
            print("Please ensure model.tflite exists in the assets folder")
            return
    
    if not os.path.exists(labels_path):
        print("[ERROR] Labels file not found!")
        print("Please ensure labels.txt exists in the assets folder")
        return
    
    # Test on available images
    test_images_dir = "test_images"
    if os.path.exists(test_images_dir):
        image_files = [f for f in os.listdir(test_images_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        if image_files:
            print(f"\nFound {len(image_files)} test image(s)")
            for img_file in image_files:
                img_path = os.path.join(test_images_dir, img_file)
                test_image(img_path, model_path, labels_path)
        else:
            print(f"\nNo image files found in {test_images_dir}")
            print("Please add test images to test_images/ directory")
    else:
        print(f"\nTest images directory not found: {test_images_dir}")
        print("Creating directory...")
        os.makedirs(test_images_dir, exist_ok=True)
        print("Please add test images to test_images/ directory and run again")


if __name__ == "__main__":
    # Check dependencies
    try:
        import cv2
        import tensorflow as tf
        print("[OK] Dependencies OK")
    except ImportError as e:
        print(f"[ERROR] Missing dependency - {e}")
        print("\nPlease install required packages:")
        print("pip install opencv-python tensorflow")
        sys.exit(1)
    
    main()

