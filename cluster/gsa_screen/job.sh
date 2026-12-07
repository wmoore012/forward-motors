#!/bin/bash
#SBATCH --job-name=gsa_screen
#SBATCH --output=output_%A_%a.txt
#SBATCH --error=error_%A_%a.txt
#SBATCH --array=0-3
#SBATCH --partition=GPU
#SBATCH --gres=gpu:TitanRTX:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4

module load pytorch/2.9.1-cuda12.9
source ~/venvs/qwen-screen/bin/activate
export HF_HOME=~/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 SHARD_COUNT=4
cd "$SLURM_SUBMIT_DIR"
echo "job $SLURM_JOB_ID on $(hostname), started $(date '+%Y-%m-%d %H:%M'), limit=${SCREEN_LIMIT:-all}"
python screen_damage.py
