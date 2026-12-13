#!/bin/bash
# Reward over-optimisation (GPT-2 medium, laptop): same runs as before, also scored by two held-out
# sentiment judges never used to build the pairs. Results in runs_overopt/ and out/bon_<model>_heldout.json.
#   bash run_overopt.sh   (log: overopt.log)
# Resumable: waits for any dpo.py already training (shared GPU), redoes the Exp. 2 random-flip control
# if it was interrupted, then skips every step that already finished.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
PY=${PY:-../.venv/Scripts/python}
M=gpt2-medium
ARGS=(--model $M --n_eval 200 --eval_every 50 --eval_batch 50 --micro_batch 4 --ref_bf16)
run() { echo "=== $(date '+%H:%M') $*"; "$PY" -u dpo.py "$@" 2>&1 | grep --line-buffered -v -E 'indexing errors|Warning|^\s*$'; }
busy() { powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*dpo.py*' }).Count" | tr -d '\r'; }
done_run() {  # last evaluation reached the final step
  [ -f "$1/log.jsonl" ] && "$PY" -c "import json,sys; d=sys.argv[1]; c=json.load(open(d+'/config.json')); ev=[json.loads(l) for l in open(d+'/log.jsonl') if '\"eval\"' in l]; sys.exit(0 if ev and ev[-1]['step']==c['steps'] else 1)" "$1"
}
while [ "$(busy)" != "0" ]; do sleep 60; done

done_run runs/${M}_dpo_b0.1_noisyrand_s0 || { run sweep 11 "${ARGS[@]}"; "$PY" plots.py --model $M > /dev/null 2>&1; }
[ -f out/bon_${M}_heldout.json ] || run bon --model $M --n_eval 200 --n_max 32 --gen_batch 256 --heldout
# 9 = DPO without weight (most likely to exploit the judge), 0 = beta 0.05, 1 = beta 0.1, 10 = IPO, 4 = beta 1
declare -A NAME=([9]=dpo_unweighted_b0.1 [0]=dpo_b0.05 [1]=dpo_b0.1 [10]=ipo_b0.1 [4]=dpo_b1.0)
for i in 9 0 1 10 4; do
  done_run runs_overopt/${M}_${NAME[$i]}_s0 && continue
  run sweep $i "${ARGS[@]}" --heldout --runs_dir runs_overopt
  "$PY" plots.py --model $M > /dev/null 2>&1
done
echo "=== $(date '+%H:%M') ALL DONE"
