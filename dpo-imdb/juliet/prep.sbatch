#!/bin/bash
# SFT -> preference pairs -> Best-of-N, on one A100.   sbatch juliet/prep.sbatch
#SBATCH -p mesonet
#SBATCH --account=m25146
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --job-name=dpo_prep
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/dpo-venv/bin/activate"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
MODEL=${MODEL:-gpt2-large}
nvidia-smi --query-gpu=name,memory.total --format=csv
python dpo.py sft --model "$MODEL"
python dpo.py pairs --model "$MODEL"
python dpo.py bon --model "$MODEL"
