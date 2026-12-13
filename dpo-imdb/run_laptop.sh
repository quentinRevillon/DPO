#!/bin/bash
# Backup run on the laptop (RTX 4060, 8 GB): GPT-2 small, 5,000 prefixes (30k pairs), 200 test prompts.
# From Git Bash:  bash run_laptop.sh          (smoke test:  SMOKE=1 bash run_laptop.sh)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../.venv/Scripts/python}
M=gpt2
if [ "${SMOKE:-0}" = "1" ]; then
  NP=40; NE=16; NT=200; EV=4; EXTRA="--max_pairs 128"
else
  NP=5000; NE=200; NT=25000; EV=50; EXTRA=""
fi
[ -f data/imdb.json ] || $PY dpo.py data
$PY dpo.py sft --model $M --n_train $NT --batch_size 32 --micro_batch 16
$PY dpo.py pairs --model $M --n_prompts $NP --gen_batch 128
$PY dpo.py bon --model $M --n_eval $NE --n_max 32 --gen_batch 256
# Same 9 runs as on Juliet, with a larger learning rate (fewer steps) and smaller micro-batches.
for i in 0 1 2 3 4 5 6 7 8; do
  $PY dpo.py sweep $i --model $M --n_eval $NE --eval_every $EV --micro_batch 16 --eval_batch 100 \
      --lr 5e-6 --warmup 50 $EXTRA
done
$PY plots.py --model $M
