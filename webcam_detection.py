"""
Real-time Object Detection via Webcam
Detects objects using TFLite model and displays results live
With audio feedback - announces detected objects
"""

import cv2
import numpy as np
import tensorflow as tf
import os
import sys
import time
import math
from typing import List, Tuple
import threading
import queue

# Try to import TTS library
TTS_AVAILABLE = False
USE_GTTS = False

try:
    import pyttsx3
    TTS_AVAILABLE = True
    USE_GTTS = False
except ImportError:
    try:
        from gtts import gTTS
        import pygame
        TTS_AVAILABLE = True
        USE_GTTS = True
    except ImportError:
        TTS_AVAILABLE = False
        USE_GTTS = False
        print("[WARNING] No TTS library found. Install: pip install pyttsx3")

class AudioAnnouncer:
    """Handles audio announcements for detected objects"""
    def __init__(self):
        self.queue = queue.Queue()
        self.speaking = False
        self.last_announcement = {}
        self.announce_cooldown = 3.0  # Don't repeat same detection for 3 seconds
        self.thread = None
        self.running = True
        
        if TTS_AVAILABLE:
            if USE_GTTS:
                pygame.mixer.init()
                self.tts_method = 'gtts'
            else:
                self.engine = pyttsx3.init()
                self.engine.setProperty('rate', 150)  # Speed of speech
                self.engine.setProperty('volume', 0.9)  # Volume (0.0 to 1.0)
                # Try to set a good voice
                voices = self.engine.getProperty('voices')
                if voices:
                    self.engine.setProperty('voice', voices[0].id)
                self.tts_method = 'pyttsx3'
                self.engine.startLoop(False)
            
            # Start announcement thread
            self.thread = threading.Thread(target=self._announce_worker, daemon=True)
            self.thread.start()
    
    def _announce_worker(self):
        """Worker thread that processes announcement queue"""
        while self.running:
            try:
                text = self.queue.get(timeout=1.0)
                if text:
                    self._speak(text)
                    self.queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[ERROR] Audio announcement failed: {e}")
    
    def _speak(self, text: str):
        """Speak the text"""
        if not TTS_AVAILABLE:
            return
        
        try:
            if self.tts_method == 'pyttsx3':
                self.engine.say(text)
                self.engine.iterate()
            elif self.tts_method == 'gtts':
                tts = gTTS(text=text, lang='en', slow=False)
                tts.save('temp_audio.mp3')
                pygame.mixer.music.load('temp_audio.mp3')
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    time.sleep(0.1)
                try:
                    os.remove('temp_audio.mp3')
                except:
                    pass
        except Exception as e:
            print(f"[ERROR] Speaking failed: {e}")
    
    def announce_detections(self, detections: List[dict], detector):
        """Announce detected objects"""
        if not TTS_AVAILABLE or not detections:
            return
        
        current_time = time.time()
        announcements = []
        
        for det in detections:
            class_name = det['class_name']
            distance = det['distance']
            distance_text = detector.format_distance(distance)
            
            # Create announcement key
            key = f"{class_name}_{distance_text}"
            
            # Check cooldown
            if key in self.last_announcement:
                if current_time - self.last_announcement[key] < self.announce_cooldown:
                    continue
            
            # Format announcement
            if distance < 100:
                announcement = f"{class_name} at {distance_text}"
            else:
                announcement = f"{class_name} at {distance_text}"
            
            announcements.append(announcement)
            self.last_announcement[key] = current_time
        
        # Announce one by one
        if announcements:
            # Combine multiple detections
            full_text = ". ".join(announcements[:3])  # Limit to 3 objects at once
            if len(announcements) > 3:
                full_text += f". and {len(announcements) - 3} more objects"
            
            # Add to queue if not already speaking
            if self.queue.empty():
                self.queue.put(full_text)
    
    def stop(self):
        """Stop the audio announcer"""
        self.running = False
        if TTS_AVAILABLE and not USE_GTTS:
            try:
                self.engine.endLoop()
            except:
                pass


class WebcamDetector:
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
        
        self.input_shape = self.input_details[0]['shape']
        print(f"[OK] Model loaded - Input shape: {self.input_shape}")
    
    def load_labels(self):
        """Load class labels from file"""
        if not os.path.exists(self.labels_path):
            raise FileNotFoundError(f"Labels file not found: {self.labels_path}")
        
        print(f"Loading labels from: {self.labels_path}")
        with open(self.labels_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    self.labels.append(line)
        
        print(f"[OK] Loaded {len(self.labels)} detection classes")
        return self.labels
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for model input"""
        input_height = self.input_shape[1]
        input_width = self.input_shape[2]
        
        resized = cv2.resize(image, (input_width, input_height))
        rgb_image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        normalized = rgb_image.astype(np.float32) / 255.0
        input_data = np.expand_dims(normalized, axis=0)
        
        return input_data
    
    def postprocess_output(self, output: np.ndarray, 
                          original_height: int, 
                          original_width: int,
                          conf_threshold: float = 0.5) -> List[dict]:
        """Post-process model output to get bounding boxes"""
        detections = []
        
        output = output[0]  # Remove batch dimension
        num_boxes = output.shape[1]
        num_classes = output.shape[0] - 4
        
        for i in range(num_boxes):
            x_center = output[0, i]
            y_center = output[1, i]
            width = output[2, i]
            height = output[3, i]
            
            class_scores = output[4:, i]
            class_id = np.argmax(class_scores)
            confidence = class_scores[class_id]
            
            if confidence < conf_threshold:
                continue
            
            # Convert to pixel coordinates
            x1 = int((x_center - width / 2) * original_width)
            y1 = int((y_center - height / 2) * original_height)
            x2 = int((x_center + width / 2) * original_width)
            y2 = int((y_center + height / 2) * original_height)
            
            # Clamp to image boundaries
            x1 = max(0, min(x1, original_width))
            y1 = max(0, min(y1, original_height))
            x2 = max(0, min(x2, original_width))
            y2 = max(0, min(y2, original_height))
            
            # Calculate distance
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
        """Calculate estimated distance in centimeters"""
        reference_area = 0.15
        reference_distance = 100.0
        
        if box_area <= 0.001:
            return 1000.0
        
        distance = reference_distance * math.sqrt(reference_area / box_area)
        return max(20.0, min(1000.0, distance))
    
    def detect(self, image: np.ndarray, conf_threshold: float = 0.5) -> Tuple[List[dict], float]:
        """Run detection on an image"""
        original_height, original_width = image.shape[:2]
        
        input_data = self.preprocess_image(image)
        
        start_time = time.time()
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        
        output = self.interpreter.get_tensor(self.output_details[0]['index'])
        inference_time = (time.time() - start_time) * 1000
        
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
            label = f"{class_name} {confidence:.2f}"
            distance_label = f"{distance_text}"
            
            # Draw label background
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            # Main label
            cv2.rectangle(
                result_image,
                (x1, y1 - text_height - baseline - 25),
                (x1 + text_width + 10, y1),
                color,
                -1
            )
            
            cv2.putText(
                result_image,
                label,
                (x1 + 5, y1 - baseline - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
            
            # Distance label
            cv2.putText(
                result_image,
                distance_label,
                (x1 + 5, y1 - baseline + 10),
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
        
        # Traffic lights - red/green
        if 'traffic_light' in class_name:
            return (0, 165, 255)  # Orange
        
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


def main():
    """Main function - Run webcam detection"""
    print("=" * 60)
    print("Real-time Object Detection via Webcam")
    print("=" * 60)
    
    # Default paths
    model_path = "android_app/android_app/app/src/main/assets/model.tflite"
    labels_path = "android_app/android_app/app/src/main/assets/labels.txt"
    
    # Try alternative paths
    if not os.path.exists(model_path):
        alt_path = "android_app/android_app/app/build/intermediates/assets/debug/model.tflite"
        if os.path.exists(alt_path):
            model_path = alt_path
        else:
            print("[ERROR] Model file not found!")
            print("Please ensure model.tflite exists in the assets folder")
            return
    
    if not os.path.exists(labels_path):
        print("[ERROR] Labels file not found!")
        print("Please ensure labels.txt exists in the assets folder")
        return
    
    # Initialize detector
    try:
        detector = WebcamDetector(model_path, labels_path)
    except Exception as e:
        print(f"[ERROR] Failed to initialize detector: {e}")
        return
    
    # Open webcam
    print("\nOpening webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("[ERROR] Could not open webcam!")
        print("Make sure your webcam is connected and not being used by another application")
        return
    
    # Get webcam properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[OK] Webcam opened: {width}x{height}")
    
    # Configuration
    conf_threshold = 0.7  # Increased to reduce false positives
    show_fps = True
    
    # FPS calculation
    fps_start_time = time.time()
    fps_frame_count = 0
    fps = 0
    
    # Initialize audio announcer
    audio = AudioAnnouncer()
    last_audio_time = 0
    audio_interval = 2.0  # Announce every 2 seconds
    
    print("\n" + "=" * 60)
    print("Controls:")
    print("  'q' - Quit")
    print("  's' - Save current frame")
    print("  '+' - Increase confidence threshold")
    print("  '-' - Decrease confidence threshold")
    print("  'f' - Toggle FPS display")
    print("  'a' - Toggle audio announcements")
    print("=" * 60)
    if TTS_AVAILABLE:
        print("\n[OK] Audio feedback enabled - objects will be announced!")
    else:
        print("\n[WARNING] Audio disabled - install pyttsx3 for audio: pip install pyttsx3")
    print("\nStarting detection... Press 'q' to quit\n")
    
    frame_count = 0
    audio_enabled = True
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to read frame from webcam")
                break
            
            frame_count += 1
            
            # Run detection with higher confidence threshold
            detections, inference_time = detector.detect(frame, conf_threshold)
            
            # Filter out very small detections (likely false positives)
            min_box_area = 0.01  # Minimum 1% of image area
            detections = [d for d in detections 
                         if ((d['bbox'][2] - d['bbox'][0]) * (d['bbox'][3] - d['bbox'][1])) / (width * height) > min_box_area]
            
            # Draw detections
            result_frame = detector.draw_detections(frame, detections)
            
            # Calculate FPS
            fps_frame_count += 1
            if fps_frame_count >= 30:
                elapsed = time.time() - fps_start_time
                fps = fps_frame_count / elapsed
                fps_frame_count = 0
                fps_start_time = time.time()
            
            # Draw info overlay
            overlay_y = 30
            line_height = 25
            
            # FPS and inference time
            if show_fps:
                info_text = f"FPS: {fps:.1f} | Inference: {inference_time:.1f}ms"
                cv2.putText(result_frame, info_text, (10, overlay_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                overlay_y += line_height
            
            # Detection count
            detection_text = f"Objects detected: {len(detections)}"
            cv2.putText(result_frame, detection_text, (10, overlay_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            overlay_y += line_height
            
            # Confidence threshold
            conf_text = f"Confidence threshold: {conf_threshold:.2f}"
            cv2.putText(result_frame, conf_text, (10, overlay_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Audio announcements
            current_time = time.time()
            if audio_enabled and detections and (current_time - last_audio_time) >= audio_interval:
                audio.announce_detections(detections, detector)
                last_audio_time = current_time
            
            # Print detections to console (every 30 frames to reduce spam)
            if frame_count % 30 == 0 and detections:
                detection_list = ", ".join([f"{d['class_name']} ({detector.format_distance(d['distance'])})" 
                                           for d in detections[:5]])
                print(f"Detected: {detection_list}")
            
            # Display frame
            cv2.imshow("Object Detection - Webcam (Press 'q' to quit)", result_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"webcam_detection_{timestamp}.jpg"
                cv2.imwrite(filename, result_frame)
                print(f"\n[SAVED] Frame saved: {filename}")
            elif key == ord('+') or key == ord('='):
                conf_threshold = min(0.95, conf_threshold + 0.05)
                print(f"Confidence threshold: {conf_threshold:.2f}")
            elif key == ord('-') or key == ord('_'):
                conf_threshold = max(0.1, conf_threshold - 0.05)
                print(f"Confidence threshold: {conf_threshold:.2f}")
            elif key == ord('f'):
                show_fps = not show_fps
                print(f"FPS display: {'ON' if show_fps else 'OFF'}")
            elif key == ord('a'):
                audio_enabled = not audio_enabled
                status = "ON" if audio_enabled else "OFF"
                print(f"Audio announcements: {status}")
                if audio_enabled and TTS_AVAILABLE:
                    audio.queue.put("Audio enabled")
    
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    
    finally:
        # Cleanup
        audio.stop()
        cap.release()
        cv2.destroyAllWindows()
        print("\n[OK] Webcam released. Detection stopped.")


if __name__ == "__main__":
    # Check dependencies
    try:
        import cv2
        import tensorflow as tf
    except ImportError as e:
        print(f"[ERROR] Missing dependency: {e}")
        print("\nPlease install required packages:")
        print("pip install opencv-python tensorflow")
        sys.exit(1)
    
    main()

