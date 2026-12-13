#!/bin/bash
# Overnight run on the laptop (RTX 4060 8 GB): GPT-2 medium, Exp. 1 then Exp. 2.
#   bash run_night.sh   (log: night.log)
# Measured on 13/12: ~2.2 s per step (64 pairs) with --micro_batch 4 --ref_bf16, peak 7.2 GiB.
# 8,000 prefixes -> ~48k pairs -> ~750 steps per run (~30 min with evaluations), 9 runs ~ 4.5-5 h.
# Training hyper-parameters = paper (RMSprop, lr 1e-6, warmup 150, batch 64, one pass).
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
PY=${PY:-../.venv/Scripts/python}
M=gpt2-medium
NE=200   # test prompts per evaluation
run() { echo "=== $(date '+%H:%M') $*"; "$PY" dpo.py "$@" 2>&1 | grep -v -E 'indexing errors|Warning|^\s*$'; }

run sft --model $M --n_train 8000 --batch_size 32 --micro_batch 8
run pairs --model $M --n_prompts 8000 --gen_batch 64
run bon --model $M --n_eval $NE --n_max 32 --gen_batch 256
# Exp. 1 (most informative runs first), then Exp. 2 (noisy labels: indices 7, 8)
for i in 1 0 4 6 5 2 3 7 8; do
  run sweep $i --model $M --n_eval $NE --eval_every 50 --eval_batch 50 --micro_batch 4 --ref_bf16
  "$PY" plots.py --model $M > /dev/null 2>&1   # refresh the figures after every run
done
echo "=== $(date '+%H:%M') ALL DONE"
