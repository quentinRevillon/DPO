#!/bin/bash
# The 9 planned runs (0-8), one A100 each, after prep.sbatch has finished:
#   sbatch --dependency=afterok:<prep_job_id> juliet/train.sbatch
# Optional ablation "DPO without weight":   sbatch --array=9 juliet/train.sbatch
#SBATCH -p mesonet
#SBATCH --account=m25146
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-8
#SBATCH --job-name=dpo_train
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/dpo-venv/bin/activate"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
MODEL=${MODEL:-gpt2-large}
python dpo.py sweep "$SLURM_ARRAY_TASK_ID" --model "$MODEL"
