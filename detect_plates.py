#!/usr/bin/env python3
"""
YOLOv8 Inference Script for Iranian License Plate Character Detection
This script uses a trained YOLOv8 model to detect and classify characters in license plate images.
"""

import os
import cv2
import numpy as np
from pathlib import Path
import argparse
from ultralytics import YOLO
import torch
from typing import List, Dict
from datetime import datetime

class LicensePlateDetector:
    """License plate character detector using YOLOv8."""
    
    def __init__(self, model_path: str, confidence_threshold: float = 0.25):
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.class_names = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.load_model()
    
    def load_model(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        print(f"Loading model from: {self.model_path}")
        self.model = YOLO(self.model_path)
        self.class_names = self.model.names
        print(f"Model loaded successfully on {self.device}")
        print(f"Classes: {list(self.class_names.values())}")
    
    def detect_characters(self, image_path: str) -> List[Dict]:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        results = self.model(image_path, conf=self.confidence_threshold, device=self.device)
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for i in range(len(boxes)):
                    x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                    confidence = float(boxes.conf[i].cpu().numpy())
                    class_id = int(boxes.cls[i].cpu().numpy())
                    class_name = self.class_names[class_id]
                    
                    detection = {
                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                        'confidence': confidence,
                        'class_id': class_id,
                        'class_name': class_name,
                        'center_x': float((x1 + x2) / 2),
                        'center_y': float((y1 + y2) / 2)
                    }
                    detections.append(detection)
        
        detections.sort(key=lambda x: x['center_x'])
        return detections
    
    def extract_plate_text(self, detections: List[Dict]) -> str:
        if not detections:
            return ""
        
        rows = self._group_detections_by_rows(detections)
        plate_text = ""
        for row in rows:
            row.sort(key=lambda x: x['center_x'])
            row_text = "".join([det['class_name'] for det in row])
            plate_text += row_text + " "
        
        return plate_text.strip()
    
    def _group_detections_by_rows(self, detections: List[Dict], row_threshold: float = 30) -> List[List[Dict]]:
        if not detections:
            return []
        
        sorted_detections = sorted(detections, key=lambda x: x['center_y'])
        rows = []
        current_row = [sorted_detections[0]]
        
        for detection in sorted_detections[1:]:
            if abs(detection['center_y'] - current_row[-1]['center_y']) <= row_threshold:
                current_row.append(detection)
            else:
                rows.append(current_row)
                current_row = [detection]
        
        if current_row:
            rows.append(current_row)
        
        return rows
    
    def visualize_detections(self, image_path: str, detections: List[Dict], output_path: str = None) -> np.ndarray:
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        for detection in detections:
            x1, y1, x2, y2 = [int(coord) for coord in detection['bbox']]
            confidence = detection['confidence']
            class_name = detection['class_name']
            
            cv2.rectangle(image_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(image_rgb, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), (0, 255, 0), -1)
            cv2.putText(image_rgb, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        if output_path:
            output_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(output_path, output_bgr)
            print(f"Visualization saved to: {output_path}")
        
        return image_rgb
    
    def process_image(self, image_path: str, output_dir: str = None, visualize: bool = True) -> Dict:
        print(f"Processing: {image_path}")
        
        detections = self.detect_characters(image_path)
        plate_text = self.extract_plate_text(detections)
        
        results = {
            'image_path': image_path,
            'timestamp': datetime.now().isoformat(),
            'plate_text': plate_text,
            'num_detections': len(detections),
            'detections': detections
        }
        
        print(f"Detected plate text: '{plate_text}'")
        print(f"Number of characters: {len(detections)}")
        
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            image_name = Path(image_path).stem
            txt_path = Path(output_dir) / f"{image_name}_results.txt"
            
            img = cv2.imread(image_path)
            h, w = img.shape[:2]
            
            with open(txt_path, 'w', encoding='utf-8') as f:
                for det in detections:
                    x1, y1, x2, y2 = det['bbox']
                    x_center = ((x1 + x2) / 2) / w
                    y_center = ((y1 + y2) / 2) / h
                    width = (x2 - x1) / w
                    height = (y2 - y1) / h
                    
                    line = f"{det['class_id']} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n"
                    f.write(line)
            
            print(f"TXT results saved to: {txt_path}")
            
            if visualize and detections:
                vis_path = Path(output_dir) / f"{image_name}_visualization.jpg"
                self.visualize_detections(image_path, detections, str(vis_path))
        
        return results
    
    def process_directory(self, input_dir: str, output_dir: str = None, 
                         image_extensions: List[str] = ['.jpg', '.jpeg', '.png', '.bmp']) -> List[Dict]:
        input_path = Path(input_dir)
        if not input_path.exists():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")
        
        image_files = []
        for ext in image_extensions:
            image_files.extend(input_path.glob(f"*{ext}"))
            image_files.extend(input_path.glob(f"*{ext.upper()}"))
        
        if not image_files:
            print(f"No image files found in {input_dir}")
            return []
        
        print(f"Found {len(image_files)} images to process")
        
        all_results = []
        for image_file in image_files:
            try:
                result = self.process_image(str(image_file), output_dir)
                all_results.append(result)
            except Exception as e:
                print(f"Error processing {image_file}: {e}")
        
        return all_results

def main():
    parser = argparse.ArgumentParser(description="Iranian License Plate Character Detection")
    parser.add_argument('--model', type=str, required=True, 
                       help='Path to trained YOLOv8 model (.pt file)')
    parser.add_argument('--input', type=str, required=True,
                       help='Path to input image or directory')
    parser.add_argument('--output', type=str, default='inference_results',
                       help='Output directory for results')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold')
    parser.add_argument('--no-viz', action='store_true',
                       help='Disable visualization')
    
    args = parser.parse_args()
    
    try:
        detector = LicensePlateDetector(args.model, args.conf)
        input_path = Path(args.input)
        
        if input_path.is_file():
            result = detector.process_image(str(input_path), args.output, 
                                          visualize=not args.no_viz)
            print("\nResults:")
            print(f"Plate text: {result['plate_text']}")
            print(f"Detections: {result['num_detections']}")
            
        elif input_path.is_dir():
            results = detector.process_directory(str(input_path), args.output)
            print(f"\nProcessed {len(results)} images")
            
            if results:
                total_detections = sum(r['num_detections'] for r in results)
                print(f"Total detections: {total_detections}")
                print(f"Average detections per image: {total_detections/len(results):.1f}")
        
        else:
            raise FileNotFoundError(f"Input path not found: {args.input}")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    main()
