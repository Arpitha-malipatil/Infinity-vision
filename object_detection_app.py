import cv2
import numpy as np
from ultralytics import YOLO
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import threading
import sys

class ObjectDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Real-time Object Detection")
        self.root.geometry("1000x700")
        
        # Status
        self.status = ttk.Label(self.root, text="Loading model...", relief="sunken", anchor="w")
        self.status.pack(fill="x", side="bottom", pady=5)
        self.root.update()
        
        # Load model in a separate thread
        threading.Thread(target=self.load_model, daemon=True).start()
        
    def load_model(self):
        try:
            self.status['text'] = "Downloading YOLOv8 model (first time only)..."
            self.model = YOLO('yolov8n.pt')  # This will download the model if not exists
            self.create_widgets()
            self.cap = cv2.VideoCapture(0)
            self.running = True
            self.update_frame()
        except Exception as e:
            self.status['text'] = f"Error: {str(e)}"
            print(f"Error: {str(e)}")
    
    def create_widgets(self):
        # Clear any existing widgets
        for widget in self.root.winfo_children():
            if widget != self.status:
                widget.destroy()
        
        # Video frame
        self.video_frame = ttk.Label(self.root)
        self.video_frame.pack(pady=10)
        
        # Controls frame
        controls = ttk.Frame(self.root)
        controls.pack(pady=10)
        
        # Start/Stop button
        self.btn_toggle = ttk.Button(controls, text="Start Detection", command=self.toggle_detection)
        self.btn_toggle.pack(side="left", padx=5)
        
        # Confidence threshold
        ttk.Label(controls, text="Confidence:").pack(side="left", padx=5)
        self.confidence = ttk.Scale(controls, from_=0.1, to=0.9, value=0.5)
        self.confidence.pack(side="left", padx=5)
        
        self.status['text'] = "Ready - Click 'Start Detection' to begin"
        
    def toggle_detection(self):
        if self.btn_toggle['text'] == "Start Detection":
            self.btn_toggle['text'] = "Stop Detection"
            self.status['text'] = "Detection running..."
        else:
            self.btn_toggle['text'] = "Start Detection"
            self.status['text'] = "Detection paused"
    
    def update_frame(self):
        if hasattr(self, 'running') and self.running:
            ret, frame = self.cap.read()
            if ret:
                # Resize frame
                frame = cv2.resize(frame, (800, 600))
                
                # Run detection if active
                if hasattr(self, 'btn_toggle') and self.btn_toggle['text'] == "Stop Detection":
                    try:
                        results = self.model(frame, conf=self.confidence.get())
                        frame = results[0].plot()  # Draw detections
                    except Exception as e:
                        self.status['text'] = f"Detection error: {str(e)}"
                
                # Convert to RGB and display
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame)
                imgtk = ImageTk.PhotoImage(image=img)
                self.video_frame.imgtk = imgtk
                self.video_frame.configure(image=imgk)
        
        # Schedule next update
        self.root.after(10, self.update_frame)
    
    def on_closing(self):
        if hasattr(self, 'running'):
            self.running = False
            if hasattr(self, 'cap') and self.cap.isOpened():
                self.cap.release()
        self.root.destroy()

if __name__ == "__main__":
    # Install required packages if not found
    try:
        import ultralytics
        import cv2
        import PIL
    except ImportError:
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics", "opencv-python", "pillow"])
    
    # Create and run app
    root = tk.Tk()
    app = ObjectDetectionApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()
