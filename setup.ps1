# Setup and Installation Script for Iranian License Plate Detection

# Check Python version
Write-Host "Checking Python version..." -ForegroundColor Green
python --version

# Check if pip is installed
Write-Host "Checking pip installation..." -ForegroundColor Green
pip --version

# Create virtual environment (optional but recommended)
Write-Host "Creating virtual environment..." -ForegroundColor Green
python -m venv venv

# Activate virtual environment
Write-Host "Activating virtual environment..." -ForegroundColor Green
& ".\venv\Scripts\Activate.ps1"

# Upgrade pip
Write-Host "Upgrading pip..." -ForegroundColor Green
python -m pip install --upgrade pip

# Install PyTorch with CUDA support
Write-Host "Installing PyTorch with CUDA support..." -ForegroundColor Green
pip install torch==2.2.0+cu121 torchvision==0.17.0+cu121 --extra-index-url https://download.pytorch.org/whl/cu121

# Install other requirements
Write-Host "Installing other requirements..." -ForegroundColor Green
pip install -r requirements.txt

# Verify CUDA installation
Write-Host "Verifying CUDA installation..." -ForegroundColor Green
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda if torch.cuda.is_available() else 'N/A')"

# Run quick start
Write-Host "Running quick start script..." -ForegroundColor Green
python quick_start.py

Write-Host "Setup complete! You can now train your model with: python train_yolov8.py" -ForegroundColor Green