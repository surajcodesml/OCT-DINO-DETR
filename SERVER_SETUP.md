# MMDetection DINO-DETR Setup for A100 Server

## Quick Start

```bash
# 1. Clone repo on server
git clone <your-repo-url> OCT-DINO-DETR
cd OCT-DINO-DETR

# 2. Run installation script
bash scripts/install_server.sh

# 3. Submit training job
sbatch slurm/train_dino.slurm

# 4. Monitor training
tail -f logs/train_*.out
```

## Detailed Installation

### 1. Environment Setup

```bash
# Load CUDA module (adjust version as needed)
module load cuda/12.1

# Create conda environment
conda create -n oct-dino python=3.10 -y
conda activate oct-dino

# Install PyTorch with CUDA support
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu121

# Install MMDetection dependencies
pip install openmim
mim install "mmengine>=0.10.0"
mim install "mmcv>=2.0.0,<2.2.0"
mim install "mmdet>=3.0.0"

# Install other dependencies
pip install -r requirements.txt
```

### 2. Verify Installation

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import mmcv; print(f'mmcv version: {mmcv.__version__}')"
python -c "import mmdet; print(f'mmdet version: {mmdet.__version__}')"
```

Expected output:
```
CUDA available: True
mmcv version: 2.1.0
mmdet version: 3.3.0
```

### 3. Data Setup

Your COCO dataset should already be in `data/`:
```
data/
├── coco/
│   ├── train.json
│   ├── val.json
│   └── test.json
└── images/
    ├── train/
    ├── val/
    └── test/
```

If not, convert the pickle data:
```bash
# Convert from server pickle location
bash scripts/convert_data.sh /home/skumar/Git/RCNN-OCT/pickle

# Or specify custom path
bash scripts/convert_data.sh /path/to/pickle
```

## Training

### Option 1: Slurm (Recommended for A100)

```bash
# Test run (2 epochs)
sbatch slurm/train_dino_test.slurm

# Full training (50 epochs)
sbatch slurm/train_dino_full.slurm
```

### Option 2: Interactive

```bash
# Single GPU
python tools/train.py configs/oct_dino_r50.py

# Multi-GPU (4 GPUs)
bash scripts/train_dist.sh configs/oct_dino_r50.py 4
```

## Evaluation

```bash
# Evaluate on test set
sbatch slurm/eval_dino.slurm

# Or run directly
python tools/test.py configs/oct_dino_r50.py \
    work_dirs/oct_dino/best.pth \
    --out results/test_results.pkl
```

## Inference

```bash
# Run inference with constraints
python infer/run_inference.py \
    --config configs/oct_dino_r50.py \
    --checkpoint work_dirs/oct_dino/best.pth \
    --img_dir data/images/test \
    --output_dir results/inference \
    --t_fovea 0.5 \
    --t_lesion 0.5
```

## Monitoring

```bash
# View training logs
tail -f logs/train_*.out

# View TensorBoard
tensorboard --logdir work_dirs/oct_dino/vis_data

# Check job status
squeue -u $USER
```

## Troubleshooting

### CUDA Out of Memory
Reduce batch size in config:
```python
train_dataloader = dict(batch_size=2)  # Default is 4
```

### Slow Data Loading
Increase num_workers:
```python
train_dataloader = dict(num_workers=8)  # Default is 4
```

### Job Timeout
Increase time limit in Slurm script:
```bash
#SBATCH --time=48:00:00  # 48 hours
```

## File Structure

```
OCT-DINO-DETR/
├── configs/
│   └── oct_dino_r50.py          # Training config
├── data/
│   ├── coco/                     # COCO annotations
│   └── images/                   # PNG images
├── datasets/
│   └── oct_pkl_dataset.py        # Dataset loader
├── eval/
│   └── fovea_centroid_error.py   # Custom metrics
├── infer/
│   ├── postprocess.py            # Constraint enforcement
│   └── run_inference.py          # Inference script
├── logs/                         # Slurm output logs
├── scripts/
│   ├── install_server.sh         # Installation script
│   └── train_dist.sh             # Multi-GPU training
├── slurm/
│   ├── train_dino_test.slurm     # Test training job
│   ├── train_dino_full.slurm     # Full training job
│   └── eval_dino.slurm           # Evaluation job
├── tools/
│   ├── train.py                  # Training script
│   ├── test.py                   # Evaluation script
│   └── sweep_thresholds.py       # Threshold tuning
└── work_dirs/                    # Training outputs
    └── oct_dino/
        ├── best.pth              # Best checkpoint
        ├── latest.pth            # Latest checkpoint
        ├── config.py             # Saved config
        ├── hyperparameters.json  # Training params
        └── metrics.json          # Per-epoch metrics
```
