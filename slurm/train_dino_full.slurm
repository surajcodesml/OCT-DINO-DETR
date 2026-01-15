#!/bin/bash
#SBATCH --job-name="DINO-OCT-Full"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=15
#SBATCH --mem=128g
#SBATCH --partition=gpu3
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=logs/train_full_%j.out
#SBATCH --error=logs/train_full_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sk1019@nemours.org

export OMP_NUM_THREADS=1
hn=$(hostname -s)

if [[ $hn == "wlmresgpu003" ]]; then
    echo "Running on $hn with oct-dino env"
    eval "$(conda shell.bash hook)"
    source /home/skumar/miniconda3/etc/profile.d/conda.sh 
    conda activate oct-dino
else
    echo "Must be run on gpu3!"
    exit 1
fi

echo "========================================="
echo "DINO-DETR OCT Detection - Full Training"
echo "========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Start time: $(date)"
echo ""

# Navigate to project directory
cd /home/skumar/OCT-DINO-DETR || exit 1

# Verify environment
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0)}')"
python -c "import mmdet; print(f'MMDetection: {mmdet.__version__}')"

echo ""
echo "Configuration:"
echo "  - Epochs: 50"
echo "  - Batch size: 4"
echo "  - Validation interval: 5 epochs"
echo "  - Classes: 2 (fovea, lesion)"
echo "  - Train samples: 8,805"
echo "  - Val samples: 1,877"
echo ""

# Run full training
python tools/train.py \
    configs/oct_dino_r50.py \
    --work-dir work_dirs/oct_dino \
    --cfg-options \
        train_dataloader.batch_size=4 \
        train_dataloader.num_workers=8

echo ""
echo "========================================="
echo "Training completed!"
echo "End time: $(date)"
echo "========================================="
echo "Results saved to: work_dirs/oct_dino/"
echo "  - Best checkpoint: work_dirs/oct_dino/best.pth"
echo "  - Latest checkpoint: work_dirs/oct_dino/latest.pth"
echo "  - Training logs: work_dirs/oct_dino/vis_data/"
echo ""
echo "Next steps:"
echo "  1. Evaluate: sbatch slurm/eval_dino.slurm"
echo "  2. Inference: sbatch slurm/infer_dino.slurm"

exit
