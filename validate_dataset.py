#!/usr/bin/env python3
"""
Dataset Validation and Visualization Utilities for Iranian License Plate Character Detection
This script provides utilities to validate the dataset, visualize samples, and analyze the data distribution.
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import yaml
import json
from collections import Counter, defaultdict
import random
from typing import List, Dict, Tuple
import argparse

class DatasetValidator:
    """Validates and analyzes the license plate character dataset."""
    
    def __init__(self, dataset_root: str):
        """
        Initialize the dataset validator.
        
        Args:
            dataset_root: Root directory of the dataset
        """
        self.dataset_root = Path(dataset_root)
        self.data_yaml_path = self.dataset_root / 'data.yaml'
        self.classes_txt_path = self.dataset_root / 'classes.txt'
        
        self.data_config = None
        self.class_names = None
        self.class_stats = defaultdict(lambda: {'train': 0, 'val': 0, 'test': 0})
        
        self.load_config()
    
    def load_config(self):
        """Load dataset configuration."""
        # Load data.yaml
        if self.data_yaml_path.exists():
            with open(self.data_yaml_path, 'r', encoding='utf-8') as f:
                self.data_config = yaml.safe_load(f)
        else:
            raise FileNotFoundError(f"data.yaml not found: {self.data_yaml_path}")
        
        # Load class names
        if self.classes_txt_path.exists():
            with open(self.classes_txt_path, 'r', encoding='utf-8') as f:
                self.class_names = [line.strip() for line in f.readlines()]
        else:
            self.class_names = self.data_config.get('names', [])
        
        print(f"Dataset root: {self.dataset_root}")
        print(f"Number of classes: {len(self.class_names)}")
        print(f"Classes: {self.class_names}")
    
    def validate_structure(self) -> Dict:
        """Validate dataset structure and count files."""
        print("\n" + "="*50)
        print("DATASET STRUCTURE VALIDATION")
        print("="*50)
        
        validation_results = {
            'structure_valid': True,
            'splits': {},
            'issues': []
        }
        
        for split in ['train', 'val', 'test']:
            if split not in self.data_config:
                if split != 'test':  # test split is optional
                    validation_results['issues'].append(f"Missing {split} split in data.yaml")
                continue
            
            # Check images directory
            images_dir = self.dataset_root / self.data_config[split]
            labels_dir = self.dataset_root / 'labels' / split
            
            if not images_dir.exists():
                validation_results['issues'].append(f"Images directory not found: {images_dir}")
                validation_results['structure_valid'] = False
                continue
            
            if not labels_dir.exists():
                validation_results['issues'].append(f"Labels directory not found: {labels_dir}")
                validation_results['structure_valid'] = False
                continue
            
            # Count files
            image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
            label_files = list(labels_dir.glob('*.txt'))
            
            # Check for matching files
            image_stems = {f.stem for f in image_files}
            label_stems = {f.stem for f in label_files}
            
            missing_labels = image_stems - label_stems
            missing_images = label_stems - image_stems
            
            split_info = {
                'images_count': len(image_files),
                'labels_count': len(label_files),
                'missing_labels': len(missing_labels),
                'missing_images': len(missing_images),
                'sample_missing_labels': list(missing_labels)[:5],
                'sample_missing_images': list(missing_images)[:5]
            }
            
            validation_results['splits'][split] = split_info
            
            print(f"{split.upper()} SET:")
            print(f"  Images: {len(image_files)}")
            print(f"  Labels: {len(label_files)}")
            if missing_labels:
                print(f"  Missing labels: {len(missing_labels)}")
            if missing_images:
                print(f"  Missing images: {len(missing_images)}")
        
        if validation_results['issues']:
            print("\nISSUES FOUND:")
            for issue in validation_results['issues']:
                print(f"  - {issue}")
        
        return validation_results
    
    def analyze_label_distribution(self) -> Dict:
        """Analyze class distribution across splits."""
        print("\n" + "="*50)
        print("LABEL DISTRIBUTION ANALYSIS")
        print("="*50)
        
        class_counts = defaultdict(lambda: {'train': 0, 'val': 0, 'test': 0, 'total': 0})
        
        for split in ['train', 'val', 'test']:
            if split not in self.data_config:
                continue
            
            labels_dir = self.dataset_root / 'labels' / split
            if not labels_dir.exists():
                continue
            
            label_files = list(labels_dir.glob('*.txt'))
            
            for label_file in label_files:
                try:
                    with open(label_file, 'r') as f:
                        lines = f.readlines()
                    
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) >= 5:  # class_id x y w h
                            class_id = int(parts[0])
                            if 0 <= class_id < len(self.class_names):
                                class_name = self.class_names[class_id]
                                class_counts[class_name][split] += 1
                                class_counts[class_name]['total'] += 1
                
                except Exception as e:
                    print(f"Error reading {label_file}: {e}")
        
        # Print distribution
        print(f"{'Class':<15} {'Train':<8} {'Val':<8} {'Test':<8} {'Total':<8}")
        print("-" * 55)
        
        for class_name in sorted(class_counts.keys()):
            counts = class_counts[class_name]
            print(f"{class_name:<15} {counts['train']:<8} {counts['val']:<8} {counts['test']:<8} {counts['total']:<8}")
        
        return dict(class_counts)
    
    def visualize_samples(self, split: str = 'train', num_samples: int = 16, 
                         output_path: str = None) -> None:
        """Visualize random samples from the dataset."""
        print(f"\nVisualizing {num_samples} samples from {split} set...")
        
        if split not in self.data_config:
            print(f"Split '{split}' not found in dataset")
            return
        
        images_dir = self.dataset_root / self.data_config[split]
        labels_dir = self.dataset_root / 'labels' / split
        
        # Get random image files
        image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
        if len(image_files) < num_samples:
            num_samples = len(image_files)
        
        sample_files = random.sample(image_files, num_samples)
        
        # Create subplot grid
        cols = 4
        rows = (num_samples + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(20, 5 * rows))
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        for idx, image_file in enumerate(sample_files):
            row = idx // cols
            col = idx % cols
            
            # Load image
            image = cv2.imread(str(image_file))
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Load corresponding label
            label_file = labels_dir / f"{image_file.stem}.txt"
            
            if label_file.exists():
                with open(label_file, 'r') as f:
                    lines = f.readlines()
                
                h, w = image.shape[:2]
                
                # Draw bounding boxes
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        x_center, y_center, width, height = map(float, parts[1:5])
                        
                        # Convert YOLO format to pixel coordinates
                        x1 = int((x_center - width/2) * w)
                        y1 = int((y_center - height/2) * h)
                        x2 = int((x_center + width/2) * w)
                        y2 = int((y_center + height/2) * h)
                        
                        # Draw bounding box
                        cv2.rectangle(image_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        # Draw class label
                        if 0 <= class_id < len(self.class_names):
                            class_name = self.class_names[class_id]
                            cv2.putText(image_rgb, class_name, (x1, y1-5), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Display image
            axes[row, col].imshow(image_rgb)
            axes[row, col].set_title(f"{image_file.name}", fontsize=10)
            axes[row, col].axis('off')
        
        # Hide empty subplots
        for idx in range(num_samples, rows * cols):
            row = idx // cols
            col = idx % cols
            axes[row, col].axis('off')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to: {output_path}")
        
        plt.show()
    
    def create_class_distribution_plot(self, class_counts: Dict, output_path: str = None) -> None:
        """Create bar plot of class distribution."""
        # Prepare data
        classes = list(class_counts.keys())
        train_counts = [class_counts[cls]['train'] for cls in classes]
        val_counts = [class_counts[cls]['val'] for cls in classes]
        test_counts = [class_counts[cls]['test'] for cls in classes]
        
        # Create plot
        fig, ax = plt.subplots(figsize=(15, 8))
        
        x = np.arange(len(classes))
        width = 0.25
        
        ax.bar(x - width, train_counts, width, label='Train', alpha=0.8)
        ax.bar(x, val_counts, width, label='Val', alpha=0.8)
        ax.bar(x + width, test_counts, width, label='Test', alpha=0.8)
        
        ax.set_xlabel('Classes')
        ax.set_ylabel('Number of Instances')
        ax.set_title('Class Distribution Across Splits')
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"Class distribution plot saved to: {output_path}")
        
        plt.show()
    
    def check_label_format(self, num_files_to_check: int = 100) -> Dict:
        """Check YOLO label format validity."""
        print(f"\nChecking YOLO label format for {num_files_to_check} files...")
        
        issues = []
        checked_files = 0
        
        for split in ['train', 'val', 'test']:
            if split not in self.data_config:
                continue
            
            labels_dir = self.dataset_root / 'labels' / split
            if not labels_dir.exists():
                continue
            
            label_files = list(labels_dir.glob('*.txt'))
            sample_files = random.sample(label_files, 
                                       min(num_files_to_check // 3, len(label_files)))
            
            for label_file in sample_files:
                checked_files += 1
                try:
                    with open(label_file, 'r') as f:
                        lines = f.readlines()
                    
                    for line_num, line in enumerate(lines, 1):
                        parts = line.strip().split()
                        
                        if len(parts) < 5:
                            issues.append(f"{label_file}:{line_num} - Insufficient values")
                            continue
                        
                        try:
                            class_id = int(parts[0])
                            x, y, w, h = map(float, parts[1:5])
                            
                            # Check class_id range
                            if not (0 <= class_id < len(self.class_names)):
                                issues.append(f"{label_file}:{line_num} - Invalid class_id: {class_id}")
                            
                            # Check coordinate ranges
                            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                                issues.append(f"{label_file}:{line_num} - Coordinates out of range")
                            
                        except ValueError as e:
                            issues.append(f"{label_file}:{line_num} - Parse error: {e}")
                
                except Exception as e:
                    issues.append(f"{label_file} - File error: {e}")
        
        print(f"Checked {checked_files} label files")
        if issues:
            print(f"Found {len(issues)} issues:")
            for issue in issues[:10]:  # Show first 10 issues
                print(f"  - {issue}")
            if len(issues) > 10:
                print(f"  ... and {len(issues) - 10} more issues")
        else:
            print("No format issues found!")
        
        return {'checked_files': checked_files, 'issues': issues}
    
    def generate_report(self, output_dir: str = 'validation_report') -> None:
        """Generate comprehensive dataset validation report."""
        print("\n" + "="*50)
        print("GENERATING VALIDATION REPORT")
        print("="*50)
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Run all validations
        structure_results = self.validate_structure()
        class_counts = self.analyze_label_distribution()
        format_results = self.check_label_format()
        
        # Create visualizations
        self.visualize_samples('train', 16, f"{output_dir}/train_samples.png")
        if 'val' in self.data_config:
            self.visualize_samples('val', 8, f"{output_dir}/val_samples.png")
        
        self.create_class_distribution_plot(class_counts, 
                                          f"{output_dir}/class_distribution.png")
        
        # Save report as JSON
        report = {
            'timestamp': str(np.datetime64('now')),
            'dataset_root': str(self.dataset_root),
            'structure_validation': structure_results,
            'class_distribution': class_counts,
            'format_validation': format_results,
            'summary': {
                'total_classes': len(self.class_names),
                'structure_valid': structure_results['structure_valid'],
                'format_issues_count': len(format_results['issues'])
            }
        }
        
        report_path = f"{output_dir}/validation_report.json"
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        
        print(f"Validation report saved to: {output_dir}")
        print(f"Report summary:")
        print(f"  - Total classes: {len(self.class_names)}")
        print(f"  - Structure valid: {structure_results['structure_valid']}")
        print(f"  - Format issues: {len(format_results['issues'])}")

def main():
    """Main validation pipeline."""
    parser = argparse.ArgumentParser(description="Dataset Validation for License Plate Detection")
    parser.add_argument('--dataset', type=str, required=True,
                       help='Path to dataset root directory')
    parser.add_argument('--output', type=str, default='validation_report',
                       help='Output directory for validation report')
    parser.add_argument('--samples', type=int, default=16,
                       help='Number of samples to visualize')
    
    args = parser.parse_args()
    
    try:
        # Initialize validator
        validator = DatasetValidator(args.dataset)
        
        # Generate comprehensive report
        validator.generate_report(args.output)
        
        print("\nValidation completed successfully!")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    main()