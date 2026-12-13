#!/bin/bash
# Run ONCE on the Juliet login node, from the project folder (~/dpo-imdb):
#   bash juliet/setup.sh
# Creates the venv and caches models + IMDb (compute nodes may have no internet).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
$PY --version
if [ ! -d "$HOME/dpo-venv" ]; then
  $PY -m venv "$HOME/dpo-venv"
fi
source "$HOME/dpo-venv/bin/activate"
pip install -q --upgrade pip
# Pins chosen to work on Python 3.9 (Juliet) and on the laptop (3.10).
pip install -q torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -q "transformers==4.46.3" "datasets==3.1.0" "numpy<2" matplotlib
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
python dpo.py download --models gpt2-large
python dpo.py data
echo "setup OK"
