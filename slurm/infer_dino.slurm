#!/bin/bash
#SBATCH --job-name="DINO-OCT-Infer"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH --partition=gpu3
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/infer_%j.out
#SBATCH --error=logs/infer_%j.err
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
echo "DINO-DETR OCT Detection - Inference"
echo "========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"
echo ""

# Navigate to project directory
cd /home/skumar/OCT-DINO-DETR || exit 1

echo "Running inference with constraints:"
echo "  - Fovea: top-1 (threshold=0.5)"
echo "  - Lesion: top-2 (threshold=0.5)"
echo ""

# Run inference with post-processing constraints
python infer/run_inference.py \
    --config configs/oct_dino_r50.py \
    --checkpoint work_dirs/oct_dino/best.pth \
    --img_dir data/images/test \
    --output_dir results/inference \
    --t_fovea 0.5 \
    --t_lesion 0.5 \
    --visualize

echo ""
echo "========================================="
echo "Inference completed!"
echo "End time: $(date)"
echo "========================================="
echo "Results saved to: results/inference/"
echo "  - Predictions: results/inference/predictions.json"
echo "  - Visualizations: results/inference/visualizations/"
echo ""
echo "To tune thresholds, run:"
echo "  sbatch slurm/sweep_thresholds.slurm"

exit
