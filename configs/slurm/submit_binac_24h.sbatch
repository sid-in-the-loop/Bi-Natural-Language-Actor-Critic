#!/bin/bash
#SBATCH --job-name=binac_hrl_500
#SBATCH --output=/home/ssmurali/binac/logs/%j.out
#SBATCH --error=/home/ssmurali/binac/logs/%j.err
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=184G
#SBATCH --partition=preempt
#SBATCH --time=24:00:00
#SBATCH --exclude=babel-s5-24,babel-s9-24,babel-w5-32,babel-x5-24,babel-y9-12
source /home/ssmurali/miniconda3/etc/profile.d/conda.sh
conda activate binac

export PYTHONUNBUFFERED=1
export RAY_BACKEND_LOG_LEVEL=warning
export RAY_LOG_TO_STDERR=0
export WANDB_MODE=online
export HF_TOKEN=${HF_TOKEN}
export OPENAI_API_KEY=${OPENAI_API_KEY}

cd /home/ssmurali/binac

# Usage: sbatch configs/binac/submit_binac_24h.sbatch <config_script_path> [extra_args...]
CONFIG_SCRIPT=$1
shift # Shift to get the rest of the arguments

echo "Launching training with config: $CONFIG_SCRIPT"
bash "$CONFIG_SCRIPT" "$@"


