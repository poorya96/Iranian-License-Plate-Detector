#!/usr/bin/env python3
"""
Quick Start Script for Iranian License Plate Character Detection
This script provides an easy way to get started with the YOLOv8 license plate detection pipeline.
"""

import os
import sys
from pathlib import Path
import subprocess
import torch

def print_header(title):
    """Print a formatted header."""
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60)

def check_environment():
    """Check if the environment is properly set up."""
    print_header("ENVIRONMENT CHECK")
    
    # Check Python version
    python_version = sys.version_info
    print(f"Python version: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    # Check required packages
    required_packages = ['torch', 'ultralytics', 'cv2', 'matplotlib', 'numpy']
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
                print(f"✓ OpenCV version: {cv2.__version__}")
            elif package == 'torch':
                import torch
                print(f"✓ PyTorch version: {torch.__version__}")
                print(f"✓ CUDA available: {torch.cuda.is_available()}")
                if torch.cuda.is_available():
                    print(f"  GPU: {torch.cuda.get_device_name(0)}")
            elif package == 'ultralytics':
                from ultralytics import YOLO
                print(f"✓ Ultralytics YOLOv8 installed")
            elif package == 'matplotlib':
                import matplotlib
                print(f"✓ Matplotlib version: {matplotlib.__version__}")
            elif package == 'numpy':
                import numpy
                print(f"✓ NumPy version: {numpy.__version__}")
        except ImportError:
            missing_packages.append(package)
            print(f"✗ {package} not found")
    
    if missing_packages:
        print(f"\nMissing packages: {missing_packages}")
        print("Please install them using:")
        print("pip install ultralytics torch torchvision opencv-python matplotlib numpy")
        return False
    
    return True

def validate_dataset():
    """Run dataset validation."""
    print_header("DATASET VALIDATION")
    
    try:
        from validate_dataset import DatasetValidator
        
        current_dir = Path.cwd()
        validator = DatasetValidator(str(current_dir))
        
        # Quick validation
        structure_results = validator.validate_structure()
        class_counts = validator.analyze_label_distribution()
        
        if structure_results['structure_valid']:
            print("✓ Dataset structure is valid")
            
            # Count total samples
            total_train = structure_results['splits'].get('train', {}).get('images_count', 0)
            total_val = structure_results['splits'].get('val', {}).get('images_count', 0)
            total_test = structure_results['splits'].get('test', {}).get('images_count', 0)
            
            print(f"✓ Training images: {total_train}")
            print(f"✓ Validation images: {total_val}")
            print(f"✓ Test images: {total_test}")
            
            # Show class distribution summary
            total_instances = sum(counts['total'] for counts in class_counts.values())
            print(f"✓ Total character instances: {total_instances}")
            print(f"✓ Number of classes: {len(class_counts)}")
            
            return True
        else:
            print("✗ Dataset structure has issues:")
            for issue in structure_results['issues']:
                print(f"  - {issue}")
            return False
            
    except Exception as e:
        print(f"✗ Dataset validation failed: {e}")
        return False

def run_training():
    """Run model training."""
    print_header("MODEL TRAINING")
    
    print("Starting YOLOv8 training...")
    print("This may take 2-4 hours depending on your dataset size.")
    print("You can monitor progress in the terminal output.")
    
    try:
        # Import and run training
        from train_yolov8 import main as train_main
        
        success = train_main()
        
        if success:
            print("✓ Training completed successfully!")
            
            # Find the latest training run
            runs_dir = Path('runs/detect')
            if runs_dir.exists():
                latest_run = max(runs_dir.glob('iranian_plate_chars_*'), 
                               key=lambda x: x.stat().st_mtime)
                best_model = latest_run / 'weights' / 'best.pt'
                
                print(f"✓ Best model saved to: {best_model}")
                return str(best_model)
        else:
            print("✗ Training failed!")
            return None
            
    except Exception as e:
        print(f"✗ Training error: {e}")
        return None

def run_inference_demo(model_path):
    """Run inference on sample images."""
    print_header("INFERENCE DEMO")
    
    # Find some test images
    test_images_dir = Path('images/test')
    if not test_images_dir.exists():
        print("✗ No test images found")
        return
    
    test_images = list(test_images_dir.glob('*.jpg'))[:5]  # Take first 5 images
    
    if not test_images:
        print("✗ No JPG images found in test directory")
        return
    
    print(f"Running inference on {len(test_images)} sample images...")
    
    try:
        from detect_plates import LicensePlateDetector
        
        # Initialize detector
        detector = LicensePlateDetector(model_path)
        
        # Process sample images
        results = []
        for img_path in test_images:
            result = detector.process_image(str(img_path), 'demo_results')
            results.append(result)
            print(f"  {img_path.name}: '{result['plate_text']}' ({result['num_detections']} chars)")
        
        print(f"\n✓ Inference demo completed!")
        print(f"✓ Results saved to: demo_results/")
        print(f"✓ Average detections per image: {sum(r['num_detections'] for r in results)/len(results):.1f}")
        
    except Exception as e:
        print(f"✗ Inference demo failed: {e}")

def main():
    """Main quick start pipeline."""
    print_header("YOLOV8 IRANIAN LICENSE PLATE DETECTION - QUICK START")
    
    print("This script will:")
    print("1. Check your environment")
    print("2. Validate your dataset")
    print("3. Train a YOLOv8 model")
    print("4. Run inference demo")
    
    # Step 1: Environment check
    if not check_environment():
        print("\n❌ Environment setup incomplete. Please install missing packages.")
        return False
    
    # Step 2: Dataset validation
    if not validate_dataset():
        print("\n❌ Dataset validation failed. Please fix dataset issues.")
        return False
    
    # Ask user if they want to proceed with training
    print("\n" + "="*60)
    response = input("Environment and dataset look good! Start training? (y/N): ")
    
    if response.lower() not in ['y', 'yes']:
        print("Training skipped. You can run training later with:")
        print("python train_yolov8.py")
        return True
    
    # Step 3: Training
    model_path = run_training()
    
    if not model_path:
        print("\n❌ Training failed. Please check the error messages above.")
        return False
    
    # Step 4: Inference demo
    run_inference_demo(model_path)
    
    print_header("QUICK START COMPLETED")
    print("✓ Environment: Ready")
    print("✓ Dataset: Validated")
    print("✓ Training: Completed")
    print("✓ Model: Saved")
    print("✓ Demo: Completed")
    
    print(f"\nYour trained model is ready at: {model_path}")
    print("\nNext steps:")
    print("1. Check training results in runs/detect/")
    print("2. Run inference on new images:")
    print(f"   python detect_plates.py --model {model_path} --input your_image.jpg")
    print("3. Process multiple images:")
    print(f"   python detect_plates.py --model {model_path} --input your_images_folder/")
    
    return True

if __name__ == "__main__":
    try:
        success = main()
        if not success:
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Process interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)