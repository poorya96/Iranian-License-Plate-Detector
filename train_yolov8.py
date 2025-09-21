#!/usr/bin/env python3
"""
YOLOv8 Training Script for Iranian License Plate Character Detection
This script trains a YOLOv8 model to detect and classify characters in Iranian license plates.

Requirements:
- ultralytics
- torch with CUDA support
- opencv-python
- matplotlib
"""

import os
import yaml
from pathlib import Path
import torch
from ultralytics import YOLO
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

def check_environment():
    """Check if CUDA is available and print system information."""
    print("="*60)
    print("SYSTEM INFORMATION")
    print("="*60)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU device: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("WARNING: CUDA not available. Training will be slow on CPU.")
    print("="*60)

def validate_dataset(data_yaml_path):
    """Validate the dataset structure and configuration."""
    print("\nValidating dataset...")
    
    # Check if data.yaml exists
    if not os.path.exists(data_yaml_path):
        raise FileNotFoundError(f"Dataset configuration file not found: {data_yaml_path}")
    
    # Load data.yaml
    with open(data_yaml_path, 'r', encoding='utf-8') as f:
        data_config = yaml.safe_load(f)
    
    # Validate required fields
    required_fields = ['train', 'val', 'nc', 'names']
    for field in required_fields:
        if field not in data_config:
            raise ValueError(f"Missing required field in data.yaml: {field}")
    
    # Check if paths exist
    base_path = Path(data_yaml_path).parent
    for split in ['train', 'val', 'test']:
        if split in data_config:
            images_path = base_path / data_config[split]
            labels_path = base_path / 'labels' / split
            
            if not images_path.exists():
                raise FileNotFoundError(f"Images directory not found: {images_path}")
            if not labels_path.exists():
                raise FileNotFoundError(f"Labels directory not found: {labels_path}")
            
            # Count files
            image_files = list(images_path.glob('*.jpg')) + list(images_path.glob('*.png'))
            label_files = list(labels_path.glob('*.txt'))
            
            print(f"{split.capitalize()} set: {len(image_files)} images, {len(label_files)} labels")
    
    print(f"Number of classes: {data_config['nc']}")
    print(f"Classes: {data_config['names'][:5]}..." if len(data_config['names']) > 5 else f"Classes: {data_config['names']}")
    
    return data_config

def create_training_config():
    """Create training configuration optimized for RTX 3050 Ti."""
    config = {
        # Model configuration
        'model': 'yolov8n.pt',  # Start with nano model for faster training
        
        # Training parameters
        'epochs': 10,
        'patience': 20,  # Early stopping patience
        'batch': 16,     # Optimized for RTX 3050 Ti (4GB VRAM)
        'imgsz': 640,    # Input image size
        'device': 0 if torch.cuda.is_available() else 'cpu',
        
        # Optimization
        'optimizer': 'AdamW',
        'lr0': 0.01,     # Initial learning rate
        'lrf': 0.01,     # Final learning rate (lr0 * lrf)
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 3,
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        
        # Data augmentation
        'hsv_h': 0.015,  # Hue augmentation
        'hsv_s': 0.7,    # Saturation augmentation
        'hsv_v': 0.4,    # Value augmentation
        'degrees': 10.0, # Rotation degrees
        'translate': 0.1, # Translation
        'scale': 0.5,    # Scale variation
        'shear': 0.0,    # Shear degrees
        'perspective': 0.0, # Perspective transformation
        'flipud': 0.0,   # Vertical flip probability
        'fliplr': 0.5,   # Horizontal flip probability
        'mosaic': 1.0,   # Mosaic augmentation probability
        'mixup': 0.0,    # Mixup augmentation probability
        'copy_paste': 0.0, # Copy-paste augmentation
        
        # Validation
        'val': True,
        'plots': True,
        'save': True,
        'save_period': 10,  # Save checkpoint every N epochs
        
        # Other settings
        'cache': False,  # Cache images for faster training (use if you have enough RAM)
        'rect': False,   # Rectangular training
        'cos_lr': False, # Cosine learning rate scheduler
        'close_mosaic': 10, # Disable mosaic in last N epochs
        'resume': False, # Resume training from last checkpoint
        'amp': True,     # Automatic Mixed Precision
        'fraction': 1.0, # Dataset fraction to use
        'profile': False, # Profile model speed
        'overlap_mask': True,
        'mask_ratio': 4,
        'dropout': 0.0,
        'multi_scale': False, # Multi-scale training
    }
    
    return config

def train_model(data_yaml_path, output_dir='runs/detect'):
    """Train YOLOv8 model on the dataset."""
    print("\n" + "="*60)
    print("STARTING TRAINING")
    print("="*60)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get training configuration
    config = create_training_config()
    
    # Load model
    print(f"Loading model: {config['model']}")
    model = YOLO(config['model'])
    
    # Print model info
    print(f"Model parameters: {sum(p.numel() for p in model.model.parameters()):,}")
    
    # Start training
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    project_name = f"iranian_plate_chars_{timestamp}"
    
    print(f"Training project: {project_name}")
    print(f"Dataset: {data_yaml_path}")
    print(f"Epochs: {config['epochs']}")
    print(f"Batch size: {config['batch']}")
    print(f"Image size: {config['imgsz']}")
    print(f"Device: {config['device']}")
    
    results = model.train(
        data=data_yaml_path,
        epochs=config['epochs'],
        patience=config['patience'],
        batch=config['batch'],
        imgsz=config['imgsz'],
        device=config['device'],
        optimizer=config['optimizer'],
        lr0=config['lr0'],
        lrf=config['lrf'],
        momentum=config['momentum'],
        weight_decay=config['weight_decay'],
        warmup_epochs=config['warmup_epochs'],
        warmup_momentum=config['warmup_momentum'],
        warmup_bias_lr=config['warmup_bias_lr'],
        hsv_h=config['hsv_h'],
        hsv_s=config['hsv_s'],
        hsv_v=config['hsv_v'],
        degrees=config['degrees'],
        translate=config['translate'],
        scale=config['scale'],
        shear=config['shear'],
        perspective=config['perspective'],
        flipud=config['flipud'],
        fliplr=config['fliplr'],
        mosaic=config['mosaic'],
        mixup=config['mixup'],
        copy_paste=config['copy_paste'],
        val=config['val'],
        plots=config['plots'],
        save=config['save'],
        save_period=config['save_period'],
        cache=config['cache'],
        rect=config['rect'],
        cos_lr=config['cos_lr'],
        close_mosaic=config['close_mosaic'],
        resume=config['resume'],
        amp=config['amp'],
        fraction=config['fraction'],
        profile=config['profile'],
        overlap_mask=config['overlap_mask'],
        mask_ratio=config['mask_ratio'],
        dropout=config['dropout'],
        project=output_dir,
        name=project_name,
        exist_ok=False,
        pretrained=True,
        verbose=True,
    )
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED")
    print("="*60)
    
    # Print results
    best_model_path = results.save_dir / 'weights' / 'best.pt'
    last_model_path = results.save_dir / 'weights' / 'last.pt'
    
    print(f"Best model saved to: {best_model_path}")
    print(f"Last model saved to: {last_model_path}")
    print(f"Training results saved to: {results.save_dir}")
    
    return results, str(best_model_path)

def validate_trained_model(model_path, data_yaml_path):
    """Validate the trained model on test set."""
    print("\n" + "="*60)
    print("VALIDATING MODEL")
    print("="*60)
    
    # Load the trained model
    model = YOLO(model_path)
    
    # Run validation
    results = model.val(data=data_yaml_path, split='test', verbose=True)
    
    print(f"mAP50: {results.box.map50:.4f}")
    print(f"mAP50-95: {results.box.map:.4f}")
    
    return results

def main():
    """Main training pipeline."""
    # Set paths
    current_dir = Path(__file__).parent
    data_yaml_path = current_dir / 'data.yaml'
    output_dir = current_dir / 'runs' / 'detect'
    
    try:
        # Check environment
        check_environment()
        
        # Validate dataset
        data_config = validate_dataset(str(data_yaml_path))
        
        # Train model
        results, best_model_path = train_model(str(data_yaml_path), str(output_dir))
        
        # Validate model
        val_results = validate_trained_model(best_model_path, str(data_yaml_path))
        
        print("\n" + "="*60)
        print("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Best model: {best_model_path}")
        print(f"Final mAP50: {val_results.box.map50:.4f}")
        print(f"Final mAP50-95: {val_results.box.map:.4f}")
        
    except Exception as e:
        print(f"\nERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    main()