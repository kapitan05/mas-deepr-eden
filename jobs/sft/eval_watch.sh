#!/bin/bash
# LOGIN NODE (compute nodes cannot sbatch). Bash only, no Python here.
# DR-Tulu-style evals AFTER training (never competes with the SFT job):
# waits for <SFT_OUT>/TRAIN_DONE, then submits one eval job per exported
# checkpoint (evals/step-N/READY: epochs in EXPORT_EPOCHS + final) and the
# base model as step 0, serialized per run (-J sft-eval-<run>,
# --dependency=singleton), then one judge-grading job after them (singleton).
# Sets: fixed test-benchmark subsets (eval_ckpt.sbatch SETS), progress only.
#   nohup jobs/sft/eval_watch.sh runs/sft/qwen3-4b > logs/eval-watch.log 2>&1 &
set -u
export PATH=/usr/local/slurm/current/bin:$PATH
REPO=$HOME/mas-deepr-eden
SFT_OUT=${1:?usage: eval_watch.sh SFT_OUTPUT_DIR}
case "$SFT_OUT" in /*) ;; *) SFT_OUT=$REPO/$SFT_OUT ;; esac
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}   # empty: no step-0 eval
POLL_S=${POLL_S:-600}
NAME=sft-eval-$(basename "$SFT_OUT")
cd "$REPO"
until [ -f "$SFT_OUT/TRAIN_DONE" ]; do sleep "$POLL_S"; done
echo "$(date +%F' '%T) training done -> submitting evals"
if [ -n "$BASE_MODEL" ] && [ ! -f "$SFT_OUT/evals/step-0/SUBMITTED" ]; then
  mkdir -p "$SFT_OUT/evals/step-0"
  if J=$(MODEL=$BASE_MODEL sbatch --parsable -J "$NAME" --dependency=singleton \
      jobs/sft/eval_ckpt.sbatch "$SFT_OUT/evals/step-0" "$SFT_OUT"); then
    echo "$J" > "$SFT_OUT/evals/step-0/SUBMITTED"; echo "eval step-0 (base) -> job $J"
  fi
fi
for d in $(ls -d "$SFT_OUT"/evals/step-*/ 2>/dev/null | sort -V); do   # step-300 before step-1000
  d=${d%/}
  [ -f "$d/READY" ] && [ ! -f "$d/SUBMITTED" ] || continue
  if J=$(sbatch --parsable -J "$NAME" --dependency=singleton jobs/sft/eval_ckpt.sbatch "$d" "$SFT_OUT"); then
    echo "$J" > "$d/SUBMITTED"; echo "eval $(basename "$d") -> job $J"
  fi
done
# Same name + singleton: starts only after every eval job above has ended (no
# squeue polling, which read a transient squeue error as "all done").
if J=$(sbatch --parsable -J "$NAME" --dependency=singleton jobs/sft/grade_evals.sbatch "$SFT_OUT"); then
  echo "$(date +%F' '%T) grade -> job $J"
fi
