#!/bin/bash
# After SFT is finished and its final model is chosen, delete the run's full
# training checkpoint at home (runs/sft/<run>/resume, 107 GB for 8B: model +
# optimizer) so GRPO has home quota for its own backup copy (user OK 12-29).
# Deletes only when ALL hold:
#   RUN_DIR/TRAIN_DONE exists (training finished, nothing will resume),
#   RUN_DIR/FINAL_MODEL names a weights dir (first line, repo-relative or abs)
#   that has READY and *.safetensors (the chosen model is safe at home).
# The exports (evals/step-N), logs and FINAL_MODEL itself are never touched.
#   bash jobs/sft/prune_sft_resume.sh runs/sft/qwen3-8b-think   [REPO]
# Exit 0 = pruned or nothing to prune, 3 = conditions not met (kept).
set -uo pipefail
RUN_DIR=${1:?run dir}
REPO=${2:-${REPO:-$HOME/mas-deepr-eden}}
case "$RUN_DIR" in /*) ;; *) RUN_DIR=$REPO/$RUN_DIR ;; esac
log() { echo "$(date +%F' '%T) [prune-sft-resume] $*"; }
event() {
  log "$*"
  echo "$(date +%F' '%T) job=${SLURM_JOB_ID:-manual} node=$(hostname) $*" >> "$RUN_DIR/events.log"
}
compgen -G "$RUN_DIR/resume/checkpoint-*" > /dev/null || { log "no resume checkpoint in $RUN_DIR"; exit 0; }
[ -f "$RUN_DIR/TRAIN_DONE" ] || { log "kept: no TRAIN_DONE"; exit 3; }
w=$(head -1 "$RUN_DIR/FINAL_MODEL" 2>/dev/null | tr -d '[:space:]')
[ -n "$w" ] || { log "kept: no FINAL_MODEL"; exit 3; }
case "$w" in /*) ;; *) w=$REPO/$w ;; esac
[ -f "$w/READY" ] && compgen -G "$w/*.safetensors" > /dev/null \
  || { log "kept: final weights $w not READY"; exit 3; }
gb=$(du -sk "$RUN_DIR/resume" 2>/dev/null | awk '{print int($1 / 1048576)}')
rm -rf "$RUN_DIR"/resume/checkpoint-*
if compgen -G "$RUN_DIR/resume/checkpoint-*" > /dev/null; then
  event "resume checkpoint delete INCOMPLETE ($RUN_DIR/resume)"; exit 1
fi
event "resume checkpoint deleted (${gb:-?} GB): training done, final model $(basename "$w") at home (user OK 12-29)"
