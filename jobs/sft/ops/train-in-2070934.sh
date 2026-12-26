#!/bin/bash
# 4B SFT training + a mid-training eval, as steps of gen job 2070934. Its batch
# script is SIGSTOPped after the filtered export (runs/ops/stopper-2070934.sh), so
# the allocation (2 GPUs, 32 CPU, 200G) lives until 02:51. Training is the code
# a queued copy runs (train_main); copies 2076447-49 resume from its checkpoint.
#  - own scratch dir: SLURM_JOB_ID label 20709342 (the gen job uses /tmp/mrazantsau-2070934)
#  - training stops at the first NEW complete checkpoint within CKPT_WINDOW_S
#    before STOP_AT (= limit - 900 s - EVAL_RESERVE_S), at STOP_AT at the latest
#  - then runs/ops/after-train-2070934.sh (read only then: editable until then):
#    export that checkpoint, evaluate it on both GPUs, artifacts backup
#  - finally SIGCONT the gen script: it finishes (summary + final mirror), exits,
#    and the node is released. Stop by hand: kill -USR1 <this script>.
MAIN=${MAIN:-426294}
export SLURM_JOB_ID=${STEP_LABEL:-20709342} SLURM_JOB_END_TIME=${END_TIME:-1798336265}
export CODE_REV=${CODE_REV:-sft-train-eval} RUN=${RUN:-qwen3-4b}
NODE_OUT=${NODE_OUT:-/tmp/$USER-sft/$RUN}
EVAL_RESERVE_S=${EVAL_RESERVE_S:-5400}
CKPT_WINDOW_S=${CKPT_WINDOW_S:-2700}
STOP_AT=$(( SLURM_JOB_END_TIME - 900 - EVAL_RESERVE_S ))
AFTER=${AFTER:-$HOME/mas-deepr-eden/runs/ops/after-train-2070934.sh}
TRAIN_CMD=${TRAIN_CMD:-'set -uo pipefail
  . "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
  . "$REPO/jobs/sft/train_lib.sh"
  train_main; RC=$?; echo "train_main rc=$RC"; exit $RC'}
ckpt_done() {  # HF writes trainer_state.json last; then 60 s of quiet
  [ -n "$1" ] && [ -f "$1/trainer_state.json" ] \
    && [ $(( $(date +%s) - $(stat -c %Y "$1/trainer_state.json") )) -ge 60 ]
}
newest_done() {
  local c; for c in $(ls -d "$NODE_OUT"/checkpoint-* 2>/dev/null | grep -v '\.part$' | sort -Vr); do
    ckpt_done "$c" && { echo "$c"; return 0; }
  done; return 0
}
echo "$(date +%T) training until $(date -d @$STOP_AT +%T) (first new checkpoint after $(date -d @$(( STOP_AT - CKPT_WINDOW_S )) +%T)); limit $(date -d @$SLURM_JOB_END_TIME +%T)"
bash -c "$TRAIN_CMD" &
T=$!
trap 'kill -USR1 $T 2>/dev/null' USR1 TERM
( while [ "$(date +%s)" -lt $(( STOP_AT - CKPT_WINDOW_S )) ]; do sleep 20; done
  base=$(newest_done)
  while [ "$(date +%s)" -lt "$STOP_AT" ]; do
    c=$(newest_done)
    if [ -n "$c" ] && [ "$c" != "$base" ]; then
      echo "$(date +%T) new checkpoint $(basename "$c") -> stop training for the mid-training eval"; break
    fi
    sleep 20
  done
  echo "$(date +%T) stopping training (USR1)"; kill -USR1 $T 2>/dev/null ) &
TIMER=$!
wait $T; RC=$?
while kill -0 $T 2>/dev/null; do wait $T; RC=$?; done   # wait cut by a trapped signal
kill $TIMER 2>/dev/null
echo "$(date +%T) training step done rc=$RC"
if [ -f "$AFTER" ]; then . "$AFTER"; else echo "no $AFTER: no mid-training eval"; fi
kill -CONT "$MAIN" 2>/dev/null && echo "$(date +%T) resumed gen script $MAIN (finishes + exits)"
exit $RC
