#!/bin/bash
#SBATCH --job-name="DINO-OCT-Test"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH --partition=gpu3
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/train_test_%j.out
#SBATCH --error=logs/train_test_%j.err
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
echo "DINO-DETR OCT Detection - Test Training"
echo "========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Start time: $(date)"
echo ""

# Navigate to project directory
cd /home/skumar/OCT-DINO-DETR || exit 1

# Verify CUDA
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'GPU count: {torch.cuda.device_count()}')"
python -c "import torch; print(f'GPU name: {torch.cuda.get_device_name(0)}')"

echo ""
echo "Starting test training (2 epochs)..."
echo ""

# Run training
python tools/train.py \
    configs/oct_dino_r50.py \
    --work-dir work_dirs/test_run \
    --cfg-options \
        train_cfg.max_epochs=2 \
        train_cfg.val_interval=1 \
        train_dataloader.batch_size=4 \
        default_hooks.checkpoint.interval=1 \
        default_hooks.logger.interval=50

echo ""
echo "========================================="
echo "Training completed!"
echo "End time: $(date)"
echo "========================================="
echo "Check results in: work_dirs/test_run/"
echo "Logs saved to: logs/train_test_${SLURM_JOB_ID}.out"

exit
