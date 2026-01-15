#!/bin/bash
#SBATCH --job-name="DINO-Threshold"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH --partition=gpu3
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/sweep_%j.out
#SBATCH --error=logs/sweep_%j.err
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
echo "DINO-DETR - Threshold Optimization"
echo "========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"
echo ""

# Navigate to project directory
cd /home/skumar/OCT-DINO-DETR || exit 1

echo "Sweeping thresholds on validation set..."
echo "  - Fovea thresholds: [0.3, 0.4, 0.5, 0.6, 0.7]"
echo "  - Lesion thresholds: [0.3, 0.4, 0.5, 0.6, 0.7]"
echo "  - Total combinations: 25"
echo ""

# Run threshold sweep
python tools/sweep_thresholds.py \
    --config configs/oct_dino_r50.py \
    --checkpoint work_dirs/oct_dino/best.pth \
    --img_dir data/images/val \
    --gt_json data/coco/val.json \
    --output_dir results/threshold_sweep

echo ""
echo "========================================="
echo "Threshold sweep completed!"
echo "End time: $(date)"
echo "========================================="
echo "Results saved to: results/threshold_sweep/"
echo "  - Best thresholds: results/threshold_sweep/best_thresholds.json"
echo "  - All results: results/threshold_sweep/sweep_results.csv"
echo "  - Heatmap: results/threshold_sweep/f1_heatmap.png"

exit
