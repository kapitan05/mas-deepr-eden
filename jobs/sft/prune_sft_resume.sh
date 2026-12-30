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
# KEEP_ON_NODE=1 (user 12-30: keep the checkpoint until the user confirms, but
# not at home, where GRPO needs the quota): needs TRAIN_DONE only, no
# FINAL_MODEL. Deletes the home copy only when this node's LF output dir
# (NODE_SFT_DIR, default /tmp/$USER-sft/<run>) holds a checkpoint at least as
# new as the home one, complete (trainer_state.json, latest, >= 98% of the home
# copy's size); writes resume/KEPT_ON_NODE (host, path, step, GB). GRPO never
# deletes that node dir before runs/sft/<run>/DELETE_OK (grpo_node_room).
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
step_of() { basename "$1" | sed 's/^checkpoint-//'; }
newest() { local d; for d in "$1"/checkpoint-*; do [ -d "$d" ] && echo "$(step_of "$d") $d"; done | sort -n | tail -1 | cut -d' ' -f2-; }
if [ "${KEEP_ON_NODE:-0}" = 1 ]; then
  nd=${NODE_SFT_DIR:-/tmp/$USER-sft/$(basename "$RUN_DIR")}
  h=$(newest "$RUN_DIR/resume"); c=$(newest "$nd")
  [ -n "$c" ] || { event "home copy of $(basename "$h") kept: no checkpoint on $(hostname):$nd"; exit 3; }
  [ "$(step_of "$c")" -ge "$(step_of "$h")" ] && [ -f "$c/trainer_state.json" ] && [ -f "$c/latest" ] \
    || { event "home copy of $(basename "$h") kept: node copy $c older or incomplete"; exit 3; }
  hk=$(du -sk "$h" | awk '{print $1}'); ck=$(du -sk "$c" | awk '{print $1}')
  [ "$ck" -ge $((hk * 98 / 100)) ] \
    || { event "home copy of $(basename "$h") kept: node copy $c too small ($ck of $hk KB)"; exit 3; }
  printf '{"t": "%s", "host": "%s", "path": "%s", "step": %s, "gb": %s, "why": "home quota for GRPO; checkpoint kept on the node until the user confirms deletion (user 12-30)"}\n' \
    "$(date +%FT%T)" "$(hostname)" "$c" "$(step_of "$c")" "$((ck / 1048576))" > "$RUN_DIR/resume/KEPT_ON_NODE"
  rm -rf "$RUN_DIR"/resume/checkpoint-*
  if compgen -G "$RUN_DIR/resume/checkpoint-*" > /dev/null; then
    event "home copy delete INCOMPLETE ($RUN_DIR/resume)"; exit 1
  fi
  event "home copy of $(basename "$h") removed ($((hk / 1048576)) GB): checkpoint kept on $(hostname):$c until the user confirms (user 12-30)"
  exit 0
fi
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
