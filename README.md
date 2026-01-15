# DINO-DETR for OCT B-scan Detection

Object detection pipeline for fovea and lesion detection in OCT B-scan images using DINO-DETR (MMDetection).

## Features

- ✅ **2-class detection**: Fovea and SCR lesions
- ✅ **Patient-based splitting**: No data leakage (287/61/63 patients for train/val/test)
- ✅ **Inference constraints**: ≤1 fovea (top-1), ≤2 lesions (top-2)
- ✅ **Custom metrics**: Fovea centroid error, precision, recall, mAP
- ✅ **Threshold optimization**: Grid search for optimal confidence thresholds
- ✅ **Slurm integration**: Ready for A100 GPU cluster

## Dataset

- **Total**: 12,623 OCT B-scan images
- **Train**: 8,805 images (2,059 fovea, 3,069 lesion annotations)
- **Val**: 1,877 images (447 fovea, 459 lesion annotations)
- **Test**: 1,941 images (448 fovea, 667 lesion annotations)
- **Format**: COCO JSON + PNG images
- **Source**: `/home/skumar/Git/RCNN-OCT/pickle` (on server)

### Data Conversion

If you need to regenerate the COCO dataset:
```bash
bash scripts/convert_data.sh /home/skumar/Git/RCNN-OCT/pickle
```

## Quick Start (A100 Server)

```bash
# 1. Clone repository
git clone <your-repo> OCT-DINO-DETR
cd OCT-DINO-DETR

# 2. Install dependencies
bash scripts/install_server.sh

# 3. Submit test training (2 epochs)
sbatch slurm/train_dino_test.slurm

# 4. Submit full training (50 epochs)
sbatch slurm/train_dino_full.slurm

# 5. Monitor progress
tail -f logs/train_full_*.out
squeue -u $USER
```

## Installation

See [`SERVER_SETUP.md`](SERVER_SETUP.md) for detailed installation instructions.

**Requirements:**
- CUDA 12.1+
- Python 3.10
- PyTorch 2.0.1
- MMDetection 3.3.0

## Training

### Slurm Scripts

| Script | Purpose | Time | Resources |
|--------|---------|------|-----------|
| `slurm/train_dino_test.slurm` | Test run (2 epochs) | ~4h | 1 GPU, 64GB RAM |
| `slurm/train_dino_full.slurm` | Full training (50 epochs) | ~48h | 1 GPU, 128GB RAM |
| `slurm/eval_dino.slurm` | Evaluation on test set | ~2h | 1 GPU, 64GB RAM |
| `slurm/infer_dino.slurm` | Inference with constraints | ~2h | 1 GPU, 64GB RAM |
| `slurm/sweep_thresholds.slurm` | Threshold optimization | ~4h | 1 GPU, 64GB RAM |

### Manual Training

```bash
# Single GPU
python tools/train.py configs/oct_dino_r50.py

# Multi-GPU (4 GPUs)
bash scripts/train_dist.sh configs/oct_dino_r50.py 4
```

## Evaluation

```bash
# Evaluate on test set
python tools/test.py \
    configs/oct_dino_r50.py \
    work_dirs/oct_dino/best.pth \
    --work-dir results/evaluation

# Compute fovea centroid error
python eval/fovea_centroid_error.py \
    --pred_json results/evaluation/predictions.bbox.json \
    --gt_json data/coco/test.json \
    --output results/evaluation/centroid_error.json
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
    --t_lesion 0.5 \
    --visualize
```

**Constraints:**
- **Fovea**: Keep top-1 prediction with score ≥ `t_fovea`
- **Lesion**: Keep top-2 predictions with score ≥ `t_lesion`

## Threshold Optimization

```bash
# Sweep thresholds on validation set
python tools/sweep_thresholds.py \
    --config configs/oct_dino_r50.py \
    --checkpoint work_dirs/oct_dino/best.pth \
    --img_dir data/images/val \
    --gt_json data/coco/val.json \
    --output_dir results/threshold_sweep \
    --fovea_range 0.3 0.7 0.1 \
    --lesion_range 0.3 0.7 0.1
```

Outputs:
- `sweep_results.csv`: All threshold combinations and metrics
- `best_thresholds.json`: Optimal thresholds
- `f1_heatmap.png`: Visualization of F1 scores

## Project Structure

```
OCT-DINO-DETR/
├── configs/
│   └── oct_dino_r50.py          # DINO-4scale config (2 classes)
├── data/
│   ├── coco/                     # COCO annotations
│   │   ├── train.json
│   │   ├── val.json
│   │   └── test.json
│   └── images/                   # PNG images
│       ├── train/
│       ├── val/
│       └── test/
├── datasets/
│   └── oct_pkl_dataset.py        # Dataset loader (pickle → COCO)
├── eval/
│   └── fovea_centroid_error.py   # Custom centroid error metric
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
│   ├── eval_dino.slurm           # Evaluation job
│   ├── infer_dino.slurm          # Inference job
│   └── sweep_thresholds.slurm    # Threshold tuning job
├── tools/
│   ├── train.py                  # Training script
│   ├── test.py                   # Evaluation script
│   ├── pkl_to_coco.py            # Data conversion
│   ├── visualize_bboxes.py       # Bbox visualization
│   └── sweep_thresholds.py       # Threshold optimization
└── work_dirs/                    # Training outputs
    └── oct_dino/
        ├── best.pth              # Best checkpoint
        ├── latest.pth            # Latest checkpoint
        ├── hyperparameters.json  # Training config
        └── metrics.json          # Per-epoch metrics
```

## Configuration

Key settings in `configs/oct_dino_r50.py`:

```python
# Model
num_classes = 2  # fovea, lesion
num_queries = 300

# Training
max_epochs = 50
batch_size = 4
learning_rate = 0.0001
val_interval = 5  # Validate every 5 epochs

# Data augmentation
horizontal_flip = False  # Disabled for medical imaging
```

## Metrics

### Standard COCO Metrics
- **mAP**: Mean Average Precision
- **mAP@0.5**: AP at IoU=0.5
- **mAP@0.75**: AP at IoU=0.75
- **Precision**: Per-class precision
- **Recall**: Per-class recall

### Custom Metrics
- **Fovea Centroid Error**: Euclidean distance (pixels) between predicted and GT fovea centers
  - Mean, median, std, min, max

## Troubleshooting

### CUDA Out of Memory
Reduce batch size:
```python
# In config file
train_dataloader = dict(batch_size=2)
```

### Slow Data Loading
Increase workers:
```python
train_dataloader = dict(num_workers=8)
```

### Job Timeout
Increase time limit:
```bash
#SBATCH --time=72:00:00  # 72 hours
```

## Citation

If you use this code, please cite:

```bibtex
@article{zhang2022dino,
  title={DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End Object Detection},
  author={Zhang, Hao and Li, Feng and Liu, Shilong and Zhang, Lei and Su, Hang and Zhu, Jun and Ni, Lionel M and Shum, Heung-Yeung},
  journal={arXiv preprint arXiv:2203.03605},
  year={2022}
}
```

## License

Apache 2.0

## Contact

For questions or issues, please open a GitHub issue or contact sk1019@nemours.org.
