# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Initial project setup for GitHub
- Comprehensive .gitignore for ML projects
- Requirements.txt with all dependencies
- Setup scripts for Windows (PowerShell) and Linux/Mac (Bash)
- GitHub Actions CI/CD workflows
- Contributing guidelines
- MIT License
- Development requirements

### Changed

- Enhanced project documentation
- Structured codebase for open source collaboration

### Fixed

- Dependencies compatibility issues

## [1.0.0] - 2025-09-22

### Added

- YOLOv8 training script for Iranian license plate character detection
- Character detection and inference capabilities
- Dataset validation and analysis tools
- Support for 39 character classes (digits, English letters, Persian characters)
- GPU optimization for RTX 3050 Ti
- Comprehensive documentation and usage examples
- Quick start script for easy setup
- YOLO format dataset structure
- Results visualization and export

### Features

- **Multi-class Detection**: 39 character classes including Persian script
- **GPU Optimized**: Configured for 4GB VRAM constraints
- **Complete Pipeline**: Training, validation, and inference
- **Visualization**: Annotated output images with detection results
- **Batch Processing**: Support for multiple image inference
- **Performance Metrics**: Training plots and validation reports

### Technical Details

- **Model**: YOLOv8n (nano) for optimal speed/accuracy balance
- **Input Size**: 640x640 pixels
- **Batch Size**: 16 (optimized for RTX 3050 Ti)
- **Training**: 100 epochs with early stopping
- **Framework**: Ultralytics YOLOv8, PyTorch, OpenCV

### Supported Platforms

- Windows 10/11
- Linux (Ubuntu 20.04+)
- Python 3.10+
- CUDA 12.1+
