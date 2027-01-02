#!/bin/bash
# Board task: single-node (W2) GRPO pilot on an SFT export, while SFT goes on
# (user plan 2026-12-28): real RL pools, real 8B-thinking SFT weights, stage-1
# or stage-2 settings (stage 2: the real Gemini judge, small cost cap). Tests
# rollouts, rewards, the judge + evolving rubrics, the cost cap, W&B, export,
# DONE before the 2-node full fine-tuning runs (W2 learner = LoRA: a full 8B
# optimizer state does not fit one GPU; production stays fsdp2 on W4).
#   PILOT_SFT_RUN (qwen3-8b-think), PILOT_FROM_EPOCH (1): start weights =
#   runs/sft/<run>/evals/step-N named by the marker evals/epoch-<E>;
#   missing -> exit 75 (not ready). Everything else: jobs/grpo/train_grpo.sh.
#   PILOT_KEEP_WEIGHTS=0 (default): after DONE the export's file list + sizes go
#   to runs/grpo/<run>/EXPORT_CHECK.txt and its *.safetensors are deleted (16 GB
#   of home quota each, while the SFT run needs the room).
set -uo pipefail
SRC=${SRC:-${CODE:-$HOME/mas-deepr-eden}}
R=${REPO:-$HOME/mas-deepr-eden}/runs/sft/${PILOT_SFT_RUN:-qwen3-8b-think}/evals
E=${PILOT_FROM_EPOCH:-1}
s=$(head -1 "$R/epoch-$E" 2>/dev/null | tr -dc 0-9)
if [ -z "$s" ] || [ ! -f "$R/step-$s/READY" ]; then
  echo "pilot: no READY epoch-$E export in $R yet"
  exit 75
fi
export GRPO_MODEL=$R/step-$s
unset GRPO_MODEL_FILE
echo "pilot: start weights $GRPO_MODEL (epoch $E)"
trap 'kill -USR1 "$TP" 2>/dev/null' USR1
bash "$SRC/jobs/grpo/train_grpo.sh" &
TP=$!
while true; do wait "$TP"; rc=$?; kill -0 "$TP" 2>/dev/null || break; done
H=${REPO:-$HOME/mas-deepr-eden}/runs/grpo/$GRPO_RUN
if [ "$rc" = 0 ] && [ "${PILOT_KEEP_WEIGHTS:-0}" = 0 ] && [ -s "$H/FINAL_MODEL" ]; then
  W=$(head -1 "$H/FINAL_MODEL")
  { date +%F' '%T; echo "export $W"; ls -la "$W"; du -sh "$W"; } > "$H/EXPORT_CHECK.txt" 2>&1
  if ls "$W"/*.safetensors > /dev/null 2>&1 && [ -f "$W/READY" ]; then
    rm -f "$W"/*.safetensors && echo "weights deleted (pilot; list above)" >> "$H/EXPORT_CHECK.txt"
  fi
  echo "pilot: $(tail -1 "$H/EXPORT_CHECK.txt")"
fi
exit "$rc"
