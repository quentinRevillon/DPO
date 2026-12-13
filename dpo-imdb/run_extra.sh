#!/bin/bash
# Extra runs on the laptop (GPT-2 medium, same settings as run_night.sh):
#   10 = IPO (tau = 0.1), 11 = Exp. 2 control (20% of the labels flipped uniformly at random).
#   bash run_extra.sh   (log: extra.log)
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
PY=${PY:-../.venv/Scripts/python}
M=gpt2-medium
run() { echo "=== $(date '+%H:%M') $*"; "$PY" dpo.py "$@" 2>&1 | grep -v -E 'indexing errors|Warning|^\s*$'; }
for i in 10 11; do
  run sweep $i --model $M --n_eval 200 --eval_every 50 --eval_batch 50 --micro_batch 4 --ref_bf16
  "$PY" plots.py --model $M > /dev/null 2>&1
done
echo "=== $(date '+%H:%M') ALL DONE"
