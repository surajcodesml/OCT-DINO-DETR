#!/bin/bash
#SBATCH --job-name="DINO-OCT-Eval"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH --partition=gpu3
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/eval_%j.out
#SBATCH --error=logs/eval_%j.err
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
echo "DINO-DETR OCT Detection - Evaluation"
echo "========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"
echo ""

# Navigate to project directory
cd /home/skumar/OCT-DINO-DETR || exit 1

# Run evaluation on test set
python tools/test.py \
    configs/oct_dino_r50.py \
    work_dirs/oct_dino/best.pth \
    --work-dir results/evaluation \
    --show-dir results/evaluation/visualizations \
    --cfg-options \
        test_evaluator.metric='bbox' \
        test_evaluator.classwise=True

echo ""
echo "Running custom metrics (fovea centroid error)..."
python eval/fovea_centroid_error.py \
    --pred_json results/evaluation/predictions.bbox.json \
    --gt_json data/coco/test.json \
    --output results/evaluation/centroid_error.json

echo ""
echo "========================================="
echo "Evaluation completed!"
echo "End time: $(date)"
echo "========================================="
echo "Results saved to: results/evaluation/"
echo "  - Metrics: results/evaluation/metrics.json"
echo "  - Centroid error: results/evaluation/centroid_error.json"
echo "  - Visualizations: results/evaluation/visualizations/"

exit
