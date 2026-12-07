#!/bin/bash
#SBATCH --job-name=cond_ablation
#SBATCH --output=ablation_%j.txt
#SBATCH --error=ablation_%j.err
#SBATCH --partition=Centaurus
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=16
module load tensorflow/2.16.1-cuda12.5
source ~/venvs/price-tf/bin/activate
export LD_LIBRARY_PATH=/apps/pkg/conda/envs/tensorflow-2.16.1/lib:$LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16
cd "$SLURM_SUBMIT_DIR"
echo "job $SLURM_JOB_ID on $(hostname) $(date '+%F %H:%M')"
python condition_ablation.py ~/jobs/price5/car_prices.csv
