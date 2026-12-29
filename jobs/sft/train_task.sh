#!/bin/bash
# Board task (W2): one SFT run with jobs/sft/train_lib.sh -- the library of
# the running 4B run (data check + export, ZeRO A/B, resume test, training
# that resumes across attempts and nodes, epoch exports, NaN guard, events).
# Profile-driven (TASK_PROFILE): LLaMA-Factory config, base model, template,
# tokenizer, cutoff, thinking from configs/profiles/<profile>.yaml.
# Defaults: the 8B thinking run (data from gen_task.sh). The 8B no-think
# fallback task sets RUN / DATA_DIR / GEN_DIR / PROMPTS (v2 data).
# Evaluation is its own task (track_eval_task.sh, requires TRAIN_DONE): the
# lane that finishes training picks it up next.
# Exit 0 = TRAIN_DONE | 75 = stopped / another copy holds the run (resume next
# attempt) | 1 = TRAIN_FAILED (NaN, A/B: nothing fits; needs a human) or error.
#   task: TASK_PROFILE=qwen3-8b-think bash jobs/sft/train_task.sh
# Status: runs/sft/$RUN/{status.json,events.log,progress.tsv}
set -uo pipefail
SRC=${SRC:-${CODE:-$HOME/mas-deepr-eden}}
unset CODE_REV   # always the worker's code snapshot ($CODE), never a re-clone
. "$SRC/jobs/sft/_common.sh"
abs() { case "$1" in /*) echo "$1" ;; *) echo "$REPO/$1" ;; esac; }

export RUN=${RUN:-qwen3-8b-think}
export DATA_DIR=$(abs "${DATA_DIR:-runs/data/sft-8b-think}")
export GEN_DIR=$(abs "${GEN_DIR:-runs/gen/v3-think}")
# The pool generation ran on (GEN_LIMIT may have cut it): from EXPORT_DONE.
if [ -z "${PROMPTS:-}" ] && [ -s "$GEN_DIR/EXPORT_DONE" ]; then
  PROMPTS=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["pool"]["file"])' "$GEN_DIR/EXPORT_DONE")
fi
export PROMPTS=$(abs "${PROMPTS:-runs/data/prompts_think.jsonl}")
export EPOCHS=${EPOCHS:-5}                # DR-Tulu recipe, as the 4B; pick epoch 3 vs 5
export EXPORT_EPOCHS=${EXPORT_EPOCHS:-1 3}       # + the final one (epoch 5)
export AB_STAGES=${AB_STAGES:-z3 z2}             # z1 cannot fit 8B (full grads + params per GPU)
export AB_TIMEOUT_S=${AB_TIMEOUT_S:-2400}        # 8B: load + 32 micro-batches + a ~112 GB save
export MIRROR_MODE=${MIRROR_MODE:-replace}       # home quota: one 8B checkpoint at a time
export MIRROR_EVERY_S=${MIRROR_EVERY_S:-7200}
export EXTRA_ARGS="num_train_epochs=$EPOCHS ${EXTRA_ARGS:-}"
export EVAL_AFTER=0 GEN_FALLBACK=0 DATA_CHECK=${DATA_CHECK:-1}
export NODE_OUT=${NODE_OUT:-/tmp/$USER-sft/$RUN}
# train_lib's clock: the worker's deadline, not the Slurm job's
[ -n "${TASK_DEADLINE:-}" ] && export SLURM_JOB_END_TIME=$TASK_DEADLINE
HOME_OUT=$REPO/runs/sft/$RUN
echo "$(date +%F' '%T) [train-task] run=$RUN profile=${TASK_PROFILE:-${MODEL_PROFILE:-}} data=$DATA_DIR" \
  "gen=$GEN_DIR prompts=$PROMPTS epochs=$EPOCHS ab=[$AB_STAGES] mirror=$MIRROR_MODE/${MIRROR_EVERY_S}s" \
  "gpus=${CUDA_VISIBLE_DEVICES:-?} code=${CODE_SHA:-?}"
[ -n "${TASK_PROFILE:-${MODEL_PROFILE:-}}" ] || { echo "no TASK_PROFILE: refusing (the 4B defaults would train)"; exit 2; }
[ -f "$HOME_OUT/TRAIN_DONE" ] && { echo "TRAIN_DONE already"; exit 0; }
[ "${AB_ONLY:-0}" = 1 ] && [ -f "$HOME_OUT/AB_DONE" ] && { echo "AB_DONE already"; exit 0; }
if [ -f "$HOME_OUT/TRAIN_FAILED" ]; then
  echo "TRAIN_FAILED: $(cat "$HOME_OUT/TRAIN_FAILED") -- fix, remove the file, qctl release"; exit 1
fi

# Node /tmp: an 8B save briefly holds two ~112 GB checkpoints. The board's
# min_tmp_gb is lower, so a node where our own model caches (EVICT_HF: the
# teacher, the judge) can be evicted still qualifies; tmp_room.sh evicts them
# or the attempt stops (75) without training.
if [ -n "${NEED_TMP_GB:-}" ]; then
  NEED_GB=$NEED_TMP_GB bash "$SRC/jobs/sft/tmp_room.sh" || { echo "/tmp too small: stop"; exit 75; }
fi

# train_main sets its own USR1/TERM/EXIT traps; it runs in a child shell and
# the worker's USR1 (sent to this leader only) is forwarded to it.
( . "$SRC/jobs/sft/train_lib.sh"; train_main ) &
CHILD=$!
trap 'kill -USR1 "$CHILD" 2>/dev/null' USR1
trap ':' TERM   # the worker TERMs the whole group: the child gets it directly
while true; do wait "$CHILD"; RC=$?; kill -0 "$CHILD" 2>/dev/null || break; done
echo "$(date +%F' '%T) [train-task] train_main rc=$RC"
if [ -f "$HOME_OUT/TRAIN_DONE" ]; then exit 0; fi
[ "${AB_ONLY:-0}" = 1 ] && [ -f "$HOME_OUT/AB_DONE" ] && { cat "$HOME_OUT/zero_ab.json" 2>/dev/null; exit 0; }
if [ -f "$HOME_OUT/TRAIN_FAILED" ]; then echo "TRAIN_FAILED: $(cat "$HOME_OUT/TRAIN_FAILED")"; exit 1; fi
[ "$RC" -eq 0 ] && exit 75   # stopped (resumes next attempt) or the run lock is held
exit "$RC"
