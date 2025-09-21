# Iranian License Plate Character Detection with YOLOv8

This project provides a complete pipeline for training and using YOLOv8 models to detect and classify characters in Iranian license plates.

## Features

- **38 character classes**: Digits (0-9), English letters (D, S), and Persian characters
- **GPU optimized**: Configured for RTX 3050 Ti with 4GB VRAM
- **Complete pipeline**: Training, validation, inference, and dataset analysis
- **YOLO format**: Compatible with standard YOLO annotation format

## Dataset Structure

```
dataset/
├── data.yaml              # Dataset configuration
├── classes.txt            # Class names
├── images/
│   ├── train/            # Training images
│   ├── val/              # Validation images
│   └── test/             # Test images
└── labels/
    ├── train/            # Training labels (YOLO format)
    ├── val/              # Validation labels
    └── test/             # Test labels
```

## Requirements

- Python 3.10+
- CUDA 12.1
- PyTorch 2.2+ with CUDA support
- ultralytics (YOLOv8)
- OpenCV
- matplotlib
- numpy

## Installation

1. **Clone/Download the project files to your dataset directory**

2. **Install dependencies:**

   ```bash
   pip install ultralytics torch==2.2.0+cu121 torchvision==0.17.0+cu121 --extra-index-url https://download.pytorch.org/whl/cu121
   pip install opencv-python matplotlib numpy Pillow tqdm
   pip install "numpy<2"  # Fix compatibility issues
   ```

3. **Verify CUDA installation:**
   ```bash
   python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
   ```

## Usage

### 1. Dataset Validation

Before training, validate your dataset:

```bash
python validate_dataset.py --dataset . --output validation_report
```

This will:

- Check dataset structure
- Analyze class distribution
- Validate YOLO label format
- Generate visualization samples
- Create a comprehensive report

### 2. Model Training

Train the YOLOv8 model:

```bash
python train_yolov8.py
```

The training script will:

- Automatically detect CUDA
- Validate the dataset
- Train YOLOv8n model (optimized for RTX 3050 Ti)
- Save the best model weights
- Generate training plots and metrics

**Training Configuration:**

- Model: YOLOv8n (nano - fastest)
- Batch size: 16 (optimized for 4GB VRAM)
- Image size: 640x640
- Epochs: 100 (with early stopping)
- Device: CUDA (GPU) if available

### 3. Inference/Detection

Detect characters in new license plate images:

**Single image:**

```bash
python detect_plates.py --model runs/detect/iranian_plate_chars_YYYYMMDD_HHMMSS/weights/best.pt --input path/to/image.jpg --output results/
```

**Multiple images (directory):**

```bash
python detect_plates.py --model runs/detect/iranian_plate_chars_YYYYMMDD_HHMMSS/weights/best.pt --input path/to/images/ --output results/
```

**Options:**

- `--conf 0.25`: Confidence threshold (default: 0.25)
- `--no-viz`: Disable visualization

### 4. Quick Start Script

Use the quick start script for easy setup:

```bash
python quick_start.py
```

## Model Performance

The YOLOv8n model is optimized for:

- **Speed**: Fast inference on RTX 3050 Ti
- **Memory**: Fits in 4GB VRAM
- **Accuracy**: Good balance for character detection

Expected performance:

- Training time: ~2-4 hours (depending on dataset size)
- Inference speed: ~20-30 ms per image
- Memory usage: ~2-3GB VRAM during training

## Classes

The model detects 38 character classes:

| Type    | Characters                                                                                                 |
| ------- | ---------------------------------------------------------------------------------------------------------- |
| Digits  | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9                                                                               |
| English | D, S                                                                                                       |
| Persian | الف, ب, ت, تشریفات, ث, ج, د, ز, س, ش, ص, ط, ع, ف, ق, ل, م, ن, ه, ه‍, و, پ, ژ (معلولین و جانبازان), ک, گ, ی |

## File Descriptions

- `train_yolov8.py`: Main training script
- `detect_plates.py`: Inference script for character detection
- `validate_dataset.py`: Dataset validation and analysis
- `quick_start.py`: Quick setup and demo script
- `data.yaml`: Dataset configuration file
- `classes.txt`: List of character classes

## Output Structure

After training and inference, you'll have:

```
runs/
└── detect/
    └── iranian_plate_chars_YYYYMMDD_HHMMSS/
        ├── weights/
        │   ├── best.pt          # Best model weights
        │   └── last.pt          # Last epoch weights
        ├── train_batch*.jpg     # Training batch samples
        ├── val_batch*.jpg       # Validation batch samples
        ├── results.png          # Training metrics
        ├── confusion_matrix.png # Confusion matrix
        └── ...

results/
├── image_name_results.json      # Detection results (JSON)
├── image_name_visualization.jpg # Annotated image
└── all_results.json            # Combined results
```

## Tips for Best Results

1. **Data Quality**: Ensure high-quality, well-annotated training data
2. **Class Balance**: Check class distribution with validation script
3. **Image Resolution**: Use consistent image sizes (recommended: 640x640)
4. **Training Time**: Allow sufficient training time (100+ epochs)
5. **Validation**: Monitor validation metrics to avoid overfitting

## Troubleshooting

### CUDA Issues

- Ensure CUDA 12.1 is installed
- Check PyTorch CUDA compatibility
- Verify GPU memory availability

### Memory Issues

- Reduce batch size if out of memory
- Use mixed precision training (enabled by default)
- Close other GPU applications

### Training Issues

- Validate dataset format first
- Check data.yaml paths
- Ensure sufficient training data per class

## License

This project is for educational and research purposes. Please ensure you have the right to use the license plate images in your dataset.

## Contact

For issues and questions, please check the validation reports and error messages first.
