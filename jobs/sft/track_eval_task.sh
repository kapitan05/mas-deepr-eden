#!/bin/bash
# Board task (W2, or W1 with one GPU): tracking evals of one SFT run -- every
# runs/sft/$RUN/evals/step-* (epoch exports + final, the base model as step-0)
# through jobs/sft/eval_lib.sh eval_all, the code of the 4B run's evals:
# FRAMES 100, ResearchQA 100, in-domain 200 + next-turn probe on the run's
# validation records, judge-graded (gpt-oss-120b), SUMMARY.tsv, W&B.
# Profile-driven (TASK_PROFILE: serving flags, thinking, sampling).
# Task json: requires runs/sft/$RUN/TRAIN_DONE, done marker evals/EVALS_DONE.
# Exit 0 = every step scored + graded (EVALS_DONE), 75 = stopped (USR1/TERM;
# per-step work resumes), else a failed attempt.
#   task: RUN=qwen3-8b-think TASK_PROFILE=qwen3-8b-think bash jobs/sft/track_eval_task.sh
set -uo pipefail
SRC=${SRC:-${CODE:-$HOME/mas-deepr-eden}}
unset CODE_REV
. "$SRC/jobs/sft/_common.sh"
. "$SRC/jobs/sft/_profile.sh"
abs() { case "$1" in /*) echo "$1" ;; *) echo "$REPO/$1" ;; esac; }

PROFILE=${MODEL_PROFILE:-${TASK_PROFILE:-}}
[ -n "$PROFILE" ] || { echo "track_eval: TASK_PROFILE required"; exit 2; }
load_profile_vars "$PROFILE" || exit 2
RUN=${RUN:-qwen3-8b-think}
SFT_OUT=$(abs "${RUN_DIR:-runs/sft/$RUN}")   # RUN_DIR: e.g. runs/grpo/<run> (GRPO exports)
export EVAL_DATA_DIR=$(abs "${DATA_DIR:-runs/data/sft-8b-think}")   # validation records (probe)
BASE_MODEL=${BASE_MODEL:-$PROFILE_MODEL_ID}
[ -d "$SFT_OUT/evals" ] || { echo "track_eval: no $SFT_OUT/evals"; exit 2; }
if [ ! -s "$SFT_OUT/evals/step-0/MODEL_ID" ] && [ "${EVAL_BASE:-1}" = 1 ]; then
  mkdir -p "$SFT_OUT/evals/step-0"; echo "$BASE_MODEL" > "$SFT_OUT/evals/step-0/MODEL_ID"
fi
echo "$(date +%F' '%T) [track-eval] run=$RUN profile=$PROFILE_NAME base=$BASE_MODEL" \
  "steps=$(ls "$SFT_OUT/evals" | grep -c '^step-') val=$EVAL_DATA_DIR gpus=${CUDA_VISIBLE_DEVICES:-?} code=${CODE_SHA:-?}"

. "${MAS_ENV_SH:-$SRC/jobs/sft/_mas_env.sh}"   # seam: tests stub it
export WANDB_PROJECT=${WANDB_PROJECT:-mas-deepr-eden} FLASHINFER_WORKSPACE_BASE=$LOCAL
export WANDB_DIR=$LOCAL/wandb; mkdir -p "$WANDB_DIR"
ELOG=${ELOG:-$REPO/logs/eval-${SLURM_JOB_ID:-manual}-$RUN}
PIDS=(); trap 'cleanup_pids "${PIDS[@]}"' EXIT
. "${EVAL_LIB_SH:-$SRC/jobs/sft/eval_lib.sh}"
trap eval_stop USR1 TERM
cd "$REPO" || exit 1
eval_all "$SFT_OUT"; RC=$?
echo "$(date +%F' '%T) [track-eval] eval_all rc=$RC"
if stopping; then exit 75; fi   # no backup now: the worker TERMs 10 min after USR1
PY=$PY SRC=$SRC timeout -s KILL 900 bash "$SRC/jobs/sft/backup_artifacts.sh" > "$LOCAL/backup.log" 2>&1 \
  || echo "artifacts backup incomplete (see $LOCAL/backup.log)"
if [ "$RC" -eq 0 ]; then
  { date +%F' '%T; cat "$SFT_OUT/evals/SUMMARY.tsv" 2>/dev/null; } > "$SFT_OUT/evals/EVALS_DONE"
  if [ "${SELECT_FINAL:-0}" = 1 ]; then  # user decision 2026-12-28 #5: better of epoch 3 / final
    python3 "$SRC/src/mas_deepr_eden/sft/select_final.py" --run-dir "$SFT_OUT" --repo "$REPO" \
      --epoch "${SELECT_EPOCH:-3}" > "$LOCAL/select_final.json"; S=$?
    echo "$(date +%F' '%T) [track-eval] select_final rc=$S $(head -c 600 "$LOCAL/select_final.json")"
    [ "$S" -eq 0 ] || echo "$(date +%F' '%T) [track-eval] FINAL_MODEL not written: needs a human (final evals wait on it)"
  fi
  exit 0
fi
exit "$RC"
