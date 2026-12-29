#!/bin/bash
# Login node (nohup). Mid-training eval = the epoch-1 checkpoint (user 2026-12-26):
# once the watcher has exported the first checkpoint at/after epoch 1
# (evals/epoch-1 written after export), send USR1 to train-in-2070934.sh on the
# node: training stops cleanly (no save in progress), after-train-2070934.sh then
# evaluates that checkpoint with ~2 h to spare instead of training ~50 min more
# that no checkpoint would keep. Fallback unchanged: the script's own timer.
# Never signals once training has stopped (USR1 would then stop the evals).
# DRY=1: print what it would do. M/LOG/JOB overridable for tests.
R=$HOME/mas-deepr-eden
M=${M:-$R/runs/sft/qwen3-4b/evals/epoch-1}
LOG=${LOG:-$R/logs/sft-train-20709342.out}
JOB=${JOB:-2070934}
node() { srun --jobid="$JOB" --overlap -n1 -t 2 "$@"; }
while :; do
  squeue -h -j "$JOB" -o %T 2>/dev/null | grep -q RUNNING || { sleep 60; squeue -h -j "$JOB" -o %T | grep -q RUNNING || { echo "$(date +%T) job $JOB not running: exit"; exit 1; }; }
  if grep -qE "stopping training|training step done" "$LOG"; then
    echo "$(date +%T) training already stopped (timer or other): nothing to do"; exit 0
  fi
  if [ -s "$M" ]; then
    step=$(cat "$M")
    pid=$(node pgrep -o -f '[t]rain-in-2070934.sh')
    [ -n "$pid" ] || { echo "$(date +%T) epoch-1 = step-$step but no train-in process: exit"; exit 1; }
    if [ "${DRY:-0}" = 1 ]; then echo "$(date +%T) DRY: epoch-1 = step-$step -> would send USR1 to $pid"; exit 0; fi
    grep -qE "stopping training|training step done" "$LOG" && { echo "$(date +%T) stopped meanwhile"; exit 0; }
    node kill -USR1 "$pid" && echo "$(date +%T) epoch-1 = step-$step exported -> sent USR1 to train-in $pid (training stops, mid-eval of step-$step follows)"
    exit 0
  fi
  sleep 60
done
