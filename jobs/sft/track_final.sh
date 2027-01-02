#!/bin/bash
# Board task: tracking evals of an SFT or GRPO run (user decision 2026-12-28)
# on fixed subsets of the five final benchmarks (FRAMES 100, ResearchQA 100,
# HealthBench 100, SimpleQA 100, SQAv2 100; no in-domain set), with the final
# protocol: one jobs/sft/eval_final.sh per export evals/step-N (READY), one per
# GPU in parallel (own TASK_LOCAL each); results in evals/step-N/track/<bench>/,
# evals/step-N/track/DONE when all five are graded. Base / teacher / DR-Tulu
# rows come from their full final results (src/mas_deepr_eden/sft/track_final.py).
#
#   RUN / RUN_DIR      run name / dir (default runs/sft/$RUN; GRPO: runs/grpo/<run>)
#   TASK_PROFILE       the student's profile (serving, thinking, sampling)
#   GATE_FILE          touched at the end of any attempt that isn't a stop (75)
#   PRUNE_RESUME=node  first: home copy of the resume checkpoint removed when this
#                      node holds it (prune_sft_resume.sh KEEP_ON_NODE=1); =1 at
#                      the end: deleted after FINAL_MODEL. PRUNE_EXPORTS=1 likewise
#   TRACK_ONLY=epoch-1 while training runs: only the export named by the marker
#                      evals/epoch-1 (its step); then evals/TRACKED-epoch-1
#                      (task requires evals/epoch-1, done marker TRACKED-epoch-1)
#   (unset)            after TRAIN_DONE / DONE: every export, then TRACKING.tsv,
#                      evals/EVALS_DONE and, with SELECT_FINAL=1, FINAL_MODEL
#                      (select_final.py: better of epoch SELECT_EPOCH and final;
#                      SELECT_FALLBACK=1: incomplete tracking -> final step, user 12-30)
# Exit 0 = done, 75 = stopped / more to do, else a failed attempt.
set -uo pipefail
SRC=${SRC:-${CODE:-$HOME/mas-deepr-eden}}
unset CODE_REV
. "$SRC/jobs/sft/_common.sh"
abs() { case "$1" in /*) echo "$1" ;; *) echo "$REPO/$1" ;; esac; }
# GATE_FILE (repo-relative): touched when an attempt ends with anything but 75
# (done or failed). GRPO stage 2 requires stage 1's gate (user 12-30: stage-1
# tracking + SFT final evals between the stages; a failed eval never blocks it)
if [ -n "${GATE_FILE:-}" ]; then
  GATE=$(abs "$GATE_FILE")
  trap 'rc=$?; [ "$rc" = 75 ] || { mkdir -p "$(dirname "$GATE")" && touch "$GATE"; }' EXIT
fi
PROFILE=${MODEL_PROFILE:-${TASK_PROFILE:-}}
[ -n "$PROFILE" ] || { echo "track_final: TASK_PROFILE required"; exit 2; }
RUN=${RUN:-qwen3-8b-think}
RUN_DIR=$(abs "${RUN_DIR:-runs/sft/$RUN}")
ONLY=${TRACK_ONLY:-}
case "$ONLY" in ''|epoch-[0-9]*) ;; *) echo "track_final: bad TRACK_ONLY=$ONLY"; exit 2 ;; esac
SETS=$(abs "${TRACK_SETS:-runs/data/eval_final/track}")
EVAL_FINAL_SH=${EVAL_FINAL_SH:-$SRC/jobs/sft/eval_final.sh}
TF="$SRC/src/mas_deepr_eden/sft/track_final.py"
log() { echo "$(date +%F' '%T) [track-final] $*"; }
[ -d "$RUN_DIR/evals" ] || { log "no $RUN_DIR/evals"; exit 2; }
ONLY_DIR=
if [ -n "$ONLY" ]; then
  s=$(head -1 "$RUN_DIR/evals/$ONLY" 2>/dev/null | tr -dc 0-9)
  ONLY_DIR=$RUN_DIR/evals/step-$s
  [ -n "$s" ] && [ -f "$ONLY_DIR/READY" ] || { log "$ONLY: no READY export ($ONLY_DIR)"; exit 75; }
fi
todo() {  # pending exports (all, or the TRACK_ONLY one)
  python3 "$TF" pending --run-dir "$RUN_DIR" | { [ -n "$ONLY_DIR" ] && grep -Fx "$ONLY_DIR" || cat; }
}

STOP=0; CHILDREN=()
on_stop() { STOP=1; local p; for p in "${CHILDREN[@]}"; do kill -USR1 "$p" 2>/dev/null; done; }
trap on_stop USR1
trap 'STOP=1' TERM   # the worker TERMs the whole group: children get it directly

finish() {  # summary (+ W&B), EVALS_DONE, FINAL_MODEL
  local py=python3
  [ -x "${UV_PROJECT_ENVIRONMENT:-/nonexistent}/bin/python" ] && py=$UV_PROJECT_ENVIRONMENT/bin/python
  (cd "$REPO" && "$py" "$TF" summary --run-dir "$RUN_DIR" --repo "$REPO" --sets "$SETS" --wandb) \
    || log "summary warning"
}

if [ "${PRUNE_RESUME:-0}" = node ] && [ -z "$ONLY" ]; then  # user 12-30: first, on the node SFT ran on
  KEEP_ON_NODE=1 REPO=$REPO bash "$SRC/jobs/sft/prune_sft_resume.sh" "$RUN_DIR" "$REPO" \
    || log "home copy of the resume checkpoint kept (see events.log)"
fi
mapfile -t TODO < <(todo)
if [ ${#TODO[@]} -gt 0 ]; then
  [ -s "$SETS/manifest.json" ] || (cd "$REPO" && umask 077 && python3 "$TF" build-sets \
    --out-dir "$SETS") || { log "cannot build $SETS"; exit 1; }
  . "${MAS_ENV_SH:-$SRC/jobs/sft/_mas_env.sh}"   # venv for the summary's W&B
  IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
  log "run=$RUN only=${ONLY:-all} profile=$PROFILE todo=${#TODO[@]} [$(printf '%s ' "${TODO[@]##*/}")] gpus=${GPUS[*]}"
  failed=0; i=0
  while [ "$i" -lt "${#TODO[@]}" ] && [ "$STOP" = 0 ]; do
    CHILDREN=(); names=()
    for g in "${GPUS[@]}"; do
      [ "$i" -lt "${#TODO[@]}" ] || break
      d=${TODO[$i]}; i=$((i + 1)); n=${d##*/}
      mkdir -p "$d/track"
      ( export TASK_LOCAL=$LOCAL/track-$n CUDA_VISIBLE_DEVICES=$g TASK_PROFILE=$PROFILE \
          MODEL=$d MODEL_LABEL=track-$RUN-$n EVAL_HOME_DIR=$d/track EVAL_SETS_DIR=$SETS \
          EVAL_WANDB=0 BENCHES="frames research_qa healthbench simpleqa sqav2"
        unset MODEL_FILE LIMIT MODEL_PROFILE
        exec bash "$EVAL_FINAL_SH" ) > "$d/track/eval_final.log" 2>&1 &
      CHILDREN+=($!); names+=("$n")
    done
    for k in "${!CHILDREN[@]}"; do
      p=${CHILDREN[$k]}
      while true; do wait "$p"; rc=$?; kill -0 "$p" 2>/dev/null || break; done
      log "${names[$k]}: eval_final rc=$rc"
      case $rc in 0) ;; 75) ;; *) failed=1; tail -5 "$RUN_DIR/evals/${names[$k]}/track/eval_final.log" ;; esac
    done
    finish
  done
  [ "$STOP" = 1 ] && { log "stopped (resumes from each step's track/ dir)"; exit 75; }
  mapfile -t TODO < <(todo)
  if [ ${#TODO[@]} -gt 0 ]; then
    log "still to track: $(printf '%s ' "${TODO[@]##*/}")"
    [ "$failed" = 1 ] && exit 1
    exit 75
  fi
fi

finish
if [ -n "$ONLY" ]; then
  { date +%F' '%T; echo "${ONLY_DIR##*/}"; } > "$RUN_DIR/evals/TRACKED-$ONLY"
  log "TRACKED-$ONLY: $(grep -F "${ONLY_DIR##*/}" "$RUN_DIR/evals/TRACKING.tsv" | tr '\t' ' ')"
  exit 0
fi
{ date +%F' '%T; cat "$RUN_DIR/evals/TRACKING.tsv" 2>/dev/null; } > "$RUN_DIR/evals/EVALS_DONE"
log "EVALS_DONE: $(tr '\n' ' ' < "$RUN_DIR/evals/TRACKING.tsv" | cut -c1-400)"
if [ "${SELECT_FINAL:-0}" = 1 ]; then  # user decision 2026-12-28 #5
  python3 "$SRC/src/mas_deepr_eden/sft/select_final.py" --run-dir "$RUN_DIR" --repo "$REPO" \
    --epoch "${SELECT_EPOCH:-3}" ${SELECT_FALLBACK:+--fallback --reason "track_final: tracking incomplete"} \
    > "$LOCAL/select_final.json"; S=$?
  log "select_final rc=$S $(head -c 600 "$LOCAL/select_final.json")"
  [ "$S" -eq 0 ] || log "FINAL_MODEL not written: needs a human (final evals wait on it)"
fi
if [ "${PRUNE_RESUME:-0}" = 1 ]; then  # user OK 12-29: home quota for the GRPO backup copy
  REPO=$REPO bash "$SRC/jobs/sft/prune_sft_resume.sh" "$RUN_DIR" "$REPO" || log "resume checkpoint kept"
fi
if [ "${PRUNE_EXPORTS:-0}" = 1 ]; then  # user OK 12-29 (A): unchosen exports, on HF + tracked
  py=python3
  [ -x "${UV_PROJECT_ENVIRONMENT:-/nonexistent}/bin/python" ] && py=$UV_PROJECT_ENVIRONMENT/bin/python
  (cd "$REPO" && PYTHONPATH="$SRC/src" "$py" -m mas_deepr_eden.sft.prune_exports \
    --run-dir "$RUN_DIR" --repo "$REPO") || log "export prune warning (weights kept)"
fi
exit 0
