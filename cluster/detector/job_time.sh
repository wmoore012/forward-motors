#!/bin/bash
#SBATCH --partition=GPU
#SBATCH --gres=gpu:TitanRTX:1
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=4
#SBATCH --output=time_%j.txt
#SBATCH --error=time_%j.err
module load pytorch/2.9.1-cuda12.9
source ~/venvs/qwen-screen/bin/activate
export CARDD_ROOT=~/.cache/kagglehub/datasets/issamjebnouni/cardd/versions/1 TORCH_HOME=~/torch_cache
cd "$SLURM_SUBMIT_DIR"
python time_detector.py
