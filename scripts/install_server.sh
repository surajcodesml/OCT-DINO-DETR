#!/bin/bash
# Installation script for A100 server

set -e  # Exit on error

echo "========================================="
echo "Installing MMDetection for OCT-DINO-DETR"
echo "========================================="

# Load CUDA module (adjust version as needed)
echo "Loading CUDA module..."
module load cuda/12.1 || echo "CUDA module not found, assuming CUDA is in PATH"

# Create conda environment
echo "Creating conda environment..."
conda create -n oct-dino python=3.10 -y

# Activate environment
echo "Activating environment..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate oct-dino

# Install PyTorch with CUDA 12.1 support
echo "Installing PyTorch..."
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu121

# Install openmim
echo "Installing openmim..."
pip install openmim

# Install MMEngine
echo "Installing MMEngine..."
mim install "mmengine>=0.10.0"

# Install MMCV
echo "Installing MMCV (this may take a few minutes)..."
mim install "mmcv>=2.0.0,<2.2.0"

# Install MMDetection
echo "Installing MMDetection..."
mim install "mmdet>=3.0.0"

# Install other dependencies
echo "Installing additional dependencies..."
pip install pycocotools opencv-python pillow matplotlib tqdm scikit-learn pandas pyyaml

# Verify installation
echo ""
echo "========================================="
echo "Verifying installation..."
echo "========================================="

python -c "import torch; print(f'✓ PyTorch {torch.__version__}')"
python -c "import torch; print(f'✓ CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'✓ CUDA version: {torch.version.cuda}')"
python -c "import mmcv; print(f'✓ MMCV {mmcv.__version__}')"
python -c "import mmdet; print(f'✓ MMDetection {mmdet.__version__}')"
python -c "from mmcv.ops import roi_align; print('✓ MMCV CUDA ops available')"

echo ""
echo "========================================="
echo "Installation complete!"
echo "========================================="
echo "To activate the environment:"
echo "  conda activate oct-dino"
echo ""
echo "To start training:"
echo "  sbatch slurm/train_dino_test.slurm"
