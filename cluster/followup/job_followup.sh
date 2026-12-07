#!/bin/bash
#SBATCH --partition=GPU
#SBATCH --gres=gpu:TitanRTX:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=6
module load pytorch/2.9.1-cuda12.9
source ~/venvs/qwen-screen/bin/activate
export PYTHONUNBUFFERED=1 TORCH_HOME=~/torch_cache
export CARDD_ROOT=~/.cache/kagglehub/datasets/issamjebnouni/cardd/versions/1
cd "$SLURM_SUBMIT_DIR"
echo "job $SLURM_JOB_ID on $(hostname) $(date '+%F %H:%M') mode=$RUN_MODE augment=${AUGMENT:-0} zoom=${ZOOM:-0}"
python train_detector_followup.py
