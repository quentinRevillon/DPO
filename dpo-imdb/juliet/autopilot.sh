#!/bin/bash
# Runs on the LAPTOP (Git Bash), in the background:   bash juliet/autopilot.sh
# Every 30 min, try SSH to Juliet. At the first success: upload the code, run juliet/setup.sh on the
# login node, submit prep.sbatch then train.sbatch (GPT-2 large, as in the slides).
# Then, every 30 min: log the job states and copy the results back into juliet_results/.
# SLURM jobs keep running when SSH disconnects: the connection is only needed to deploy and to copy results.
# Exit codes: 0 all jobs finished | 2 a job failed | 3 time limit reached.
set -u
cd "$(dirname "$0")/.."
HOST=${MESONET_USER:?export MESONET_USER=<your MesoNET login>}@juliet.mesonet.fr
OPTS=(-i "$HOME/.ssh/id_ed25519" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=30
      -o ServerAliveInterval=60 -o ServerAliveCountMax=10)
ssh_j() { ssh "${OPTS[@]}" "$HOST" "$@" 2> >(grep -v -E 'post-quantum|store now|upgraded|pq.html' >&2); }
scp_j() { scp -q "${OPTS[@]}" "$@" 2> >(grep -v -E 'post-quantum|store now|upgraded|pq.html' >&2); }
RES=juliet_results
mkdir -p "$RES"
LOG="$RES/autopilot.log"
STATE="$RES/jobs.txt"
INTERVAL=${INTERVAL:-1800}
DEADLINE=$(( $(date +%s) + ${HOURS:-9} * 3600 ))
say() { echo "[$(date '+%F %H:%M')] $*" | tee -a "$LOG"; }

deploy() {
  say "deploy: uploading code"
  ssh_j 'mkdir -p ~/dpo-imdb/juliet ~/dpo-imdb/logs' || return 1
  scp_j dpo.py plots.py "$HOST:~/dpo-imdb/" || return 1
  scp_j juliet/setup.sh juliet/prep.sbatch juliet/train.sbatch "$HOST:~/dpo-imdb/juliet/" || return 1
  say "deploy: running setup.sh on the login node (venv + model download)"
  ssh_j 'cd ~/dpo-imdb && bash juliet/setup.sh' >> "$LOG" 2>&1 || { say "setup.sh FAILED (see log above)"; return 1; }
  ids=$(ssh_j 'cd ~/dpo-imdb && p=$(sbatch --parsable juliet/prep.sbatch | cut -d";" -f1) &&
               t=$(sbatch --parsable --dependency=afterok:$p juliet/train.sbatch | cut -d";" -f1) && echo "$p $t"') \
    || { say "sbatch FAILED"; return 1; }
  echo "$ids" > "$STATE"
  say "submitted: prep job ${ids% *}, train array ${ids#* }"
}

pull() {
  scp_j -r "$HOST:~/dpo-imdb/runs" "$RES/" 2>/dev/null
  scp_j -r "$HOST:~/dpo-imdb/logs" "$RES/" 2>/dev/null
  mkdir -p "$RES/out"
  scp_j "$HOST:~/dpo-imdb/out/bon_gpt2-large.json" "$RES/out/" 2>/dev/null
}

while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  if ssh_j true; then
    if [ ! -s "$STATE" ]; then
      say "SSH OK"
      deploy || say "deploy failed, retry in $((INTERVAL / 60)) min"
    fi
    if [ -s "$STATE" ]; then
      read -r P T < "$STATE"
      q=$(ssh_j "squeue -h -u \$USER -n dpo_prep,dpo_train -o '%i %j %T %r' 2>/dev/null")
      say "jobs: $(echo "$q" | tr '\n' ';')"
      pull
      if echo "$q" | grep -q 'DependencyNeverSatisfied'; then
        say "prep job $P FAILED: train jobs cannot start. See $RES/logs/dpo_prep_$P.out"
        ssh_j "scancel $T"
        exit 2
      fi
      if [ -z "$q" ]; then
        states=$(ssh_j "sacct -n -X -j $P,$T -o JobID,State" | tr -s ' ')
        say "all jobs finished: $(echo "$states" | tr '\n' ';')"
        pull
        if echo "$states" | grep -q -E 'FAILED|TIMEOUT|CANCELLED|OUT_OF_ME'; then exit 2; fi
        exit 0
      fi
    fi
  else
    say "SSH refused (key not deployed yet?)"
  fi
  sleep "$INTERVAL"
done
say "time limit reached"
exit 3
