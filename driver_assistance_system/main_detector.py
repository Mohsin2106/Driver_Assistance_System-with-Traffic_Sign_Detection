"""
Driver Assistance System - Traffic Sign Detection
Real-time traffic sign detection with voice alerts
Optimized for 30 FPS on Mac
"""

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pyttsx3
from collections import deque
import time
import threading
from datetime import datetime

class TrafficSignDetector:
    def __init__(self, model_path='models/traffic_sign_model.h5', confidence_threshold=0.85):
        """
        Initialize the Traffic Sign Detector
        
        Args:
            model_path: Path to the trained model
            confidence_threshold: Minimum confidence for detection
        """
        self.model = self._load_model(model_path)
        self.confidence_threshold = confidence_threshold
        
        # Traffic sign classes (German Traffic Sign Recognition Benchmark)
        self.class_names = {
            0: 'Speed limit 20km/h', 1: 'Speed limit 30km/h', 2: 'Speed limit 50km/h',
            3: 'Speed limit 60km/h', 4: 'Speed limit 70km/h', 5: 'Speed limit 80km/h',
            6: 'End of speed limit 80km/h', 7: 'Speed limit 100km/h', 8: 'Speed limit 120km/h',
            9: 'No passing', 10: 'No passing for vehicles over 3.5 metric tons',
            11: 'Right-of-way at the next intersection', 12: 'Priority road',
            13: 'Yield', 14: 'Stop', 15: 'No vehicles',
            16: 'Vehicles over 3.5 metric tons prohibited', 17: 'No entry',
            18: 'General caution', 19: 'Dangerous curve to the left',
            20: 'Dangerous curve to the right', 21: 'Double curve',
            22: 'Bumpy road', 23: 'Slippery road', 24: 'Road narrows on the right',
            25: 'Road work', 26: 'Traffic signals', 27: 'Pedestrians',
            28: 'Children crossing', 29: 'Bicycles crossing', 30: 'Beware of ice/snow',
            31: 'Wild animals crossing', 32: 'End of all speed and passing limits',
            33: 'Turn right ahead', 34: 'Turn left ahead', 35: 'Ahead only',
            36: 'Go straight or right', 37: 'Go straight or left', 38: 'Keep right',
            39: 'Keep left', 40: 'Roundabout mandatory', 41: 'End of no passing',
            42: 'End of no passing by vehicles over 3.5 metric tons'
        }
        
        # Initialize text-to-speech engine (threaded)
        self.tts_engine = pyttsx3.init()
        self.tts_engine.setProperty('rate', 150)
        self.tts_engine.setProperty('volume', 0.9)
        
        # Detection smoothing
        self.detection_history = deque(maxlen=5)  # Last 5 frames
        self.last_announced_sign = None
        self.last_announcement_time = 0
        self.announcement_cooldown = 3  # seconds
        
        # Performance metrics
        self.fps_history = deque(maxlen=30)
        
        # Colors for visualization
        self.colors = {
            'danger': (0, 0, 255),      # Red
            'warning': (0, 165, 255),   # Orange
            'info': (255, 255, 0),      # Cyan
            'success': (0, 255, 0)      # Green
        }
        
    def _load_model(self, model_path):
        """Load the trained model"""
        try:
            model = keras.models.load_model(model_path)
            print(f"✓ Model loaded successfully from {model_path}")
            return model
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            print("Please train the model first using train_model.py")
            return None
    
    def _get_sign_category(self, class_id):
        """Categorize sign for color coding"""
        danger_signs = [9, 10, 14, 17]  # No passing, Stop, No entry
        warning_signs = [11, 13, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
        info_signs = [33, 34, 35, 36, 37, 38, 39, 40]
        
        if class_id in danger_signs:
            return 'danger'
        elif class_id in warning_signs:
            return 'warning'
        elif class_id in info_signs:
            return 'info'
        else:
            return 'success'
    
    def preprocess_roi(self, roi):
        """Preprocess region of interest for model prediction"""
        # Resize to model input size
        roi_resized = cv2.resize(roi, (32, 32))
        # Normalize
        roi_normalized = roi_resized / 255.0
        # Add batch dimension
        roi_batch = np.expand_dims(roi_normalized, axis=0)
        return roi_batch
    
    def detect_signs_in_frame(self, frame):
        """
        Detect traffic signs using sliding window approach
        Optimized for real-time performance
        """
        detections = []
        height, width = frame.shape[:2]
        
        # Define search regions (top 2/3 of frame, signs usually in this area)
        search_height = int(height * 0.66)
        
        # Multi-scale sliding window (optimized for speed)
        scales = [0.8, 1.2, 1.8]  # Reduced scales for better performance
        window_size = 64
        step_size = 32  # Larger steps = faster processing
        
        for scale in scales:
            scaled_window = int(window_size * scale)
            
            for y in range(0, search_height - scaled_window, step_size):
                for x in range(0, width - scaled_window, step_size):
                    # Extract window
                    window = frame[y:y+scaled_window, x:x+scaled_window]
                    
                    # Quick pre-check: skip if window is too uniform (no sign likely)
                    if self._is_window_interesting(window):
                        # Preprocess and predict
                        processed = self.preprocess_roi(window)
                        prediction = self.model.predict(processed, verbose=0)
                        
                        confidence = np.max(prediction)
                        class_id = np.argmax(prediction)
                        
                        if confidence > self.confidence_threshold:
                            detections.append({
                                'bbox': (x, y, scaled_window, scaled_window),
                                'class_id': class_id,
                                'confidence': confidence,
                                'class_name': self.class_names[class_id]
                            })
        
        # Apply non-maximum suppression
        detections = self._non_max_suppression(detections)
        
        return detections
    
    def _is_window_interesting(self, window):
        """Quick check if window might contain a sign"""
        # Check if window has enough color variation and edges
        if window.size == 0:
            return False
        
        gray = cv2.cvtColor(window, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        # Signs typically have good edge density
        return edge_density > 0.05
    
    def _non_max_suppression(self, detections, overlap_thresh=0.3):
        """Remove overlapping detections"""
        if len(detections) == 0:
            return []
        
        # Sort by confidence
        detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
        
        filtered = []
        for detection in detections:
            keep = True
            x1, y1, w1, h1 = detection['bbox']
            
            for kept_detection in filtered:
                x2, y2, w2, h2 = kept_detection['bbox']
                
                # Calculate IoU
                x_overlap = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
                y_overlap = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
                overlap_area = x_overlap * y_overlap
                
                area1 = w1 * h1
                area2 = w2 * h2
                iou = overlap_area / (area1 + area2 - overlap_area)
                
                if iou > overlap_thresh:
                    keep = False
                    break
            
            if keep:
                filtered.append(detection)
        
        return filtered
    
    def announce_sign(self, sign_name):
        """Announce detected sign using text-to-speech (threaded)"""
        current_time = time.time()
        
        # Check cooldown period
        if (self.last_announced_sign != sign_name or 
            current_time - self.last_announcement_time > self.announcement_cooldown):
            
            def speak():
                try:
                    self.tts_engine.say(f"Detected: {sign_name}")
                    self.tts_engine.runAndWait()
                except:
                    pass
            
            # Run TTS in separate thread to not block frame processing
            threading.Thread(target=speak, daemon=True).start()
            
            self.last_announced_sign = sign_name
            self.last_announcement_time = current_time
    
    def draw_detections(self, frame, detections):
        """Draw bounding boxes and labels on frame"""
        for detection in detections:
            x, y, w, h = detection['bbox']
            class_name = detection['class_name']
            confidence = detection['confidence']
            category = self._get_sign_category(detection['class_id'])
            color = self.colors[category]
            
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
            
            # Draw label background
            label = f"{class_name}: {confidence:.2f}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x, y - label_h - 10), (x + label_w, y), color, -1)
            
            # Draw label text
            cv2.putText(frame, label, (x, y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    def draw_ui(self, frame, fps, detection_count):
        """Draw UI overlay with stats"""
        height, width = frame.shape[:2]
        
        # Semi-transparent overlay for stats
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 120), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
        
        # Draw stats
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Detections: {detection_count}", (20, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, "Press 'Q' to quit | 'S' to save", (20, 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame
    
    def run_detection(self, video_source=0):
        """
        Main detection loop
        
        Args:
            video_source: Camera index (0 for default) or video file path
        """
        if self.model is None:
            print("Cannot run detection without a trained model!")
            return
        
        # Initialize video capture
        cap = cv2.VideoCapture(video_source)
        
        # Set camera properties for 30 FPS
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        if not cap.isOpened():
            print("Error: Cannot open video source")
            return
        
        print("\n🚗 Driver Assistance System Started!")
        print("=" * 50)
        print("Controls:")
        print("  Q - Quit")
        print("  S - Save current frame")
        print("  P - Pause/Resume")
        print("=" * 50)
        
        paused = False
        frame_count = 0
        
        while True:
            if not paused:
                start_time = time.time()
                
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Process every frame for 30 FPS
                detections = self.detect_signs_in_frame(frame)
                
                # Announce detected signs
                for detection in detections:
                    self.announce_sign(detection['class_name'])
                
                # Draw detections
                frame = self.draw_detections(frame, detections)
                
                # Calculate FPS
                fps = 1.0 / (time.time() - start_time)
                self.fps_history.append(fps)
                avg_fps = np.mean(self.fps_history)
                
                # Draw UI
                frame = self.draw_ui(frame, avg_fps, len(detections))
                
                # Display frame
                cv2.imshow('Driver Assistance System - Traffic Sign Detection', frame)
            else:
                # In pause mode, just display the last frame
                cv2.imshow('Driver Assistance System - Traffic Sign Detection', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == ord('Q'):
                break
            elif key == ord('s') or key == ord('S'):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"recordings/detection_{timestamp}.jpg"
                cv2.imwrite(filename, frame)
                print(f"✓ Frame saved: {filename}")
            elif key == ord('p') or key == ord('P'):
                paused = not paused
                print("⏸ Paused" if paused else "▶ Resumed")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("\n✓ Detection stopped")
        print(f"Total frames processed: {frame_count}")
        print(f"Average FPS: {np.mean(self.fps_history):.2f}")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Traffic Sign Detection System')
    parser.add_argument('--model', type=str, default='models/traffic_sign_model.h5',
                       help='Path to trained model')
    parser.add_argument('--source', type=str, default='0',
                       help='Video source (0 for webcam or path to video file)')
    parser.add_argument('--confidence', type=float, default=0.85,
                       help='Confidence threshold (0-1)')
    
    args = parser.parse_args()
    
    # Convert source to int if it's a number (camera index)
    try:
        source = int(args.source)
    except ValueError:
        source = args.source
    
    # Initialize detector
    detector = TrafficSignDetector(
        model_path=args.model,
        confidence_threshold=args.confidence
    )
    
    # Run detection
    detector.run_detection(video_source=source)


if __name__ == "__main__":
    main()
