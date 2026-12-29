#!/bin/bash
# LOGIN NODE (compute nodes cannot sbatch). Bash only. Waits until a job
# (generation) STARTS, then queues N identical training copies pinned to its
# node. No --dependency: a dependent job gains no queue age, these do while
# generation runs; pinned, none can start before generation frees the node,
# and each finds the judge weights + node-local checkpoints there.
#   nohup jobs/sft/chain_train.sh 2070934 > logs/chain-train.log 2>&1 &
# Job ids -> runs/sft/<run>/copies.txt.
set -u
export PATH=/usr/local/slurm/current/bin:$PATH
REPO=$HOME/mas-deepr-eden
GEN=${1:?usage: chain_train.sh GEN_JOB_ID}
N=${N:-3}; RUN=${RUN:-qwen3-4b}; POLL_S=${POLL_S:-300}
CODE_REV=${CODE_REV:-sft-train-eval}
OUT=$REPO/runs/sft/$RUN; mkdir -p "$OUT"
cd "$REPO" || exit 1
log() { echo "$(date +%F' '%T) $*"; }
log "waiting for job $GEN to start (poll ${POLL_S}s), then $N copies of train_sft.sbatch"
node=""
while [ -z "$node" ]; do
  line=$(squeue -h -j "$GEN" -o "%T %N" 2>/dev/null); rc=$?
  if [ $rc -ne 0 ] || [ -z "$line" ]; then  # left the queue, or an squeue blip
    st=$(sacct -n -X -P -j "$GEN" -o State,NodeList 2>/dev/null | head -1)
    case "$st" in PENDING*|RUNNING*|"") sleep "$POLL_S"; continue ;; esac
    n=${st#*|}
    if [ -n "$n" ] && [ "$n" != "None assigned" ]; then
      node=$n; log "job $GEN already ended ($st)"; break
    fi
    log "job $GEN ended without running ($st) -> nothing submitted"; exit 1
  fi
  case "$line" in RUNNING*|COMPLETING*) node=${line#* } ;; *) sleep "$POLL_S" ;; esac
done
log "job $GEN runs on $node -> submitting $N training copies pinned there"
for i in $(seq "$N"); do
  if J=$(CODE_REV=$CODE_REV RUN=$RUN sbatch --parsable -w "$node" -J "sft-train-$RUN" \
      jobs/sft/train_sft.sbatch); then
    log "copy $i -> job $J"; echo "$J $node $(date +%F' '%T)" >> "$OUT/copies.txt"
  else
    log "copy $i: sbatch failed"
  fi
done
