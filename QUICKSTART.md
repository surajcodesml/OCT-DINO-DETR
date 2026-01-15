# DINO-DETR for OCT B-scan Detection - Quick Reference

## Server Paths
- **Pickle data**: `/home/skumar/Git/RCNN-OCT/pickle`
- **Project**: `/home/skumar/OCT-DINO-DETR`
- **Conda env**: `oct-dino`

## Quick Commands

### Installation
```bash
cd /home/skumar/OCT-DINO-DETR
bash scripts/install_server.sh
```

### Data Conversion (if needed)
```bash
bash scripts/convert_data.sh /home/skumar/Git/RCNN-OCT/pickle
```

### Training
```bash
# Test run (2 epochs)
sbatch slurm/train_dino_test.slurm

# Full training (50 epochs)
sbatch slurm/train_dino_full.slurm
```

### Evaluation
```bash
sbatch slurm/eval_dino.slurm
```

### Inference
```bash
sbatch slurm/infer_dino.slurm
```

### Threshold Optimization
```bash
sbatch slurm/sweep_thresholds.slurm
```

### Monitoring
```bash
# Check job status
squeue -u $USER

# View logs
tail -f logs/train_full_*.out

# Cancel job
scancel <job_id>
```

## File Structure
```
OCT-DINO-DETR/
├── configs/oct_dino_r50.py      # Model config
├── data/                         # COCO dataset
├── slurm/                        # Job scripts
├── tools/                        # Training/eval scripts
└── work_dirs/                    # Outputs
```

See README.md for full documentation.
