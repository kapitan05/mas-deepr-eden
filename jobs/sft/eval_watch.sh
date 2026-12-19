#!/bin/bash
# LOGIN NODE (compute nodes cannot sbatch). Bash only, no Python here.
# Submits one eval job per checkpoint the training job exported
# (<SFT_OUT>/evals/step-N/READY), serialized per run (-J sft-eval-<run>,
# --dependency=singleton), plus a judge-grading job every GRADE_EVERY
# scored checkpoints and once at the end. Exits after training is done
# (TRAIN_DONE) and everything is submitted.
#   nohup jobs/sft/eval_watch.sh runs/sft/qwen3-4b > logs/eval-watch.log 2>&1 &
set -u
export PATH=/usr/local/slurm/current/bin:$PATH
REPO=$HOME/mas-deepr-eden
SFT_OUT=${1:?usage: eval_watch.sh SFT_OUTPUT_DIR}
case "$SFT_OUT" in /*) ;; *) SFT_OUT=$REPO/$SFT_OUT ;; esac
GRADE_EVERY=${GRADE_EVERY:-3}
POLL_S=${POLL_S:-300}
NAME=sft-eval-$(basename "$SFT_OUT")
cd "$REPO"
graded_upto=0
while true; do
  for d in "$SFT_OUT"/evals/step-*/; do
    d=${d%/}
    [ -f "$d/READY" ] && [ ! -f "$d/SUBMITTED" ] || continue
    if J=$(sbatch --parsable -J "$NAME" --dependency=singleton jobs/sft/eval_ckpt.sbatch "$d" "$SFT_OUT"); then
      echo "$J" > "$d/SUBMITTED"; echo "$(date +%F' '%T) eval $(basename "$d") -> job $J"
    fi
  done
  scored=$(ls "$SFT_OUT"/evals/step-*/metrics.json 2>/dev/null | wc -l)
  ungraded=0
  for m in "$SFT_OUT"/evals/step-*/metrics.json; do
    [ -f "$m" ] && [ ! -f "$(dirname "$m")/graded.json" ] && ungraded=$((ungraded + 1))
  done
  done_training=0; [ -f "$SFT_OUT/TRAIN_DONE" ] && done_training=1
  pending=$(squeue -h -u "$USER" -n "$NAME" | wc -l)
  if [ "$ungraded" -gt 0 ] && { [ $((scored - graded_upto)) -ge "$GRADE_EVERY" ] || { [ "$done_training" = 1 ] && [ "$pending" = 0 ]; }; }; then
    if J=$(sbatch --parsable -J "$NAME" --dependency=singleton jobs/sft/grade_evals.sbatch "$SFT_OUT"); then
      graded_upto=$scored; echo "$(date +%F' '%T) grade ($ungraded ungraded) -> job $J"
    fi
  fi
  unsubmitted=$(for d in "$SFT_OUT"/evals/step-*/; do [ -f "$d/READY" ] && [ ! -f "$d/SUBMITTED" ] && echo x; done | wc -l)
  if [ "$done_training" = 1 ] && [ "$unsubmitted" = 0 ] && [ "$pending" = 0 ] && [ "$ungraded" = 0 ]; then
    echo "$(date +%F' '%T) training done, all checkpoints evaluated and graded"; exit 0
  fi
  sleep "$POLL_S"
done
