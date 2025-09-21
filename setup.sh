#!/bin/bash
# Setup and Installation Script for Iranian License Plate Detection

echo "Checking Python version..."
python3 --version

echo "Checking pip installation..."
pip3 --version

echo "Creating virtual environment..."
python3 -m venv venv

echo "Activating virtual environment..."
source venv/bin/activate

echo "Upgrading pip..."
python -m pip install --upgrade pip

echo "Installing PyTorch with CUDA support..."
pip install torch==2.2.0+cu121 torchvision==0.17.0+cu121 --extra-index-url https://download.pytorch.org/whl/cu121

echo "Installing other requirements..."
pip install -r requirements.txt

echo "Verifying CUDA installation..."
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda if torch.cuda.is_available() else 'N/A')"

echo "Running quick start script..."
python quick_start.py

echo "Setup complete! You can now train your model with: python train_yolov8.py"