#!/bin/bash
# Thesis artifacts off Eden (home Lustre can fail until the January migration):
# everything the thesis numbers, tables and plots come from -> private HF dataset
# $HF_BACKUP_REPO (from .env, with HF_TOKEN). Weights go to the HF model repos
# (export_ckpt); W&B keeps the curves. upload_folder skips unchanged files.
#   gen/v2         generated records, exchanges, telemetry, filter output + stats
#   data/sft       the exact training/validation set (+ dataset_stats.json)
#   data/sft-raw   stats of the unfiltered export
#   data/eval      the eval question sets
#   sft/<run>      events, status, progress, ZeRO A/B, resume test, trainer log,
#                  per-checkpoint eval outputs (trajectories, metrics, grades)
#   logs           job logs (Slurm, vLLM, MCP, eval)
# Run by jobs at their end (best effort) or by hand from a node with the venv:
#   PY=<python with huggingface_hub> SRC=<repo clone> jobs/sft/backup_artifacts.sh
# Exit 0 = every part pushed (or no HF settings: nothing to do), 1 = a part failed.
set -uo pipefail
REPO=${REPO:-$HOME/mas-deepr-eden}
if [ -z "${HF_TOKEN:-}" ] || [ -z "${HF_BACKUP_REPO:-}" ]; then
  [ -f "$REPO/.env" ] && { set -a; . "$REPO/.env"; set +a; }
fi
if [ -z "${HF_TOKEN:-}" ] || [ -z "${HF_BACKUP_REPO:-}" ]; then
  echo "backup_artifacts: no HF_TOKEN/HF_BACKUP_REPO -> skipped"; exit 0
fi
PY=${PY:-python3}
export PYTHONPATH=${SRC:-$REPO}/src${PYTHONPATH:+:$PYTHONPATH}
T=${BACKUP_TIMEOUT_S:-1200}
RC=0
push() {  # push DIR PATH_IN_REPO [GLOB...]
  [ -d "$1" ] || return 0
  local allow=(); [ $# -gt 2 ] && allow=(--allow "${@:3}")
  if timeout -s KILL "$T" "$PY" -m mas_deepr_eden.sft.hf_backup --dir "$1" \
      --repo "$HF_BACKUP_REPO" --path-in-repo "$2" ${allow[@]+"${allow[@]}"}; then
    echo "$(date +%T) backup ok $2"
  else
    echo "$(date +%T) backup FAILED $2"; RC=1
  fi
}
SMALL=('*.json' '*.jsonl' '*.tsv' '*.csv' '*.log' '*.txt' '*.env' '*.yaml' '*.html'
       '*READY' '*KEEP' '*ON_HF' '*MODEL_ID' '*SUBMITTED' '*TRAIN_*' '*RESUME_FAILED' '*DONE')
for d in "$REPO"/runs/gen/*/; do
  [ -d "$d" ] && push "${d%/}" "gen/$(basename "$d")"
done
push "$REPO/runs/data/sft" data/sft
push "$REPO/runs/data/sft-raw" data/sft-raw '*.json'
push "$REPO/runs/data/eval" data/eval
push "$REPO/runs/data/rl" data/rl '*.jsonl' '*.json' '*DONE'
for d in "$REPO"/runs/sft/*/; do
  [ -d "$d" ] && push "${d%/}" "sft/$(basename "$d")" "${SMALL[@]}"
done
for d in "$REPO"/runs/probes/*/; do
  [ -d "$d" ] && push "${d%/}" "probes/$(basename "$d")" "${SMALL[@]}"
done
for d in "$REPO"/runs/grpo/*/; do
  [ -d "$d" ] && push "${d%/}" "grpo/$(basename "$d")" "${SMALL[@]}"
done
if [ -d "$REPO/runs/queue" ]; then
  push "$REPO/runs/queue" queue 'events.log' 'BOARD.txt' 'config.env' \
    'tasks/*.json' 'state/*.json' 'failed/*.txt' 'logs/*/*.log'
fi
push "$REPO/logs" logs '*.out' '*.log' '*.jsonl' '*.txt' '*.json'
exit "$RC"
