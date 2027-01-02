#!/bin/bash
# grpo_node_room: this run's own checkpoints on the node count toward the peak
# (12-31: a resume with 1 checkpoint + 139 GB free must pass, not ask 230 GB).
# Usage: bash tests/jobs/grpo_node_room_test.sh  (bash >= 4; no GPU, no Python)
set -uo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fails=0
check() { local name=$1; shift; if "$@"; then echo "ok   $name"; else echo "FAIL $name"; fails=$((fails + 1)); fi; }
room() {  # room FREE_GB NCKPT [extra env...] -> rc of grpo_node_room
  local free=$1 n=$2; shift 2
  rm -rf "$T/node" "$T/repo"; mkdir -p "$T/node/run1" "$T/repo/runs/grpo" "$T/hf"
  for i in $(seq 1 "$n"); do mkdir -p "$T/node/run1/checkpoint-$((i * 10))"; touch "$T/node/run1/checkpoint-$((i * 10))/trainer_state.json"; done
  mkdir -p "$T/node/run1/checkpoint-99"   # incomplete: not counted
  echo "$free" > "$T/free"
  env "$@" bash -c '
    REPO=$0 SRC=$1 GRPO_RUN=run1 NODE_OUT=$2/run1 GRPO_NODE_BASE=$2 GRPO_SFT_NODE_BASE=$2/none
    . "$SRC/jobs/grpo/grpo_lib.sh"
    grpo_node_room fsdp2' "$T/repo" "$R" "$T/node" > "$T/log" 2>&1
}
export FAKE_FREE_GB=$T/free GRPO_TMP_EVICT_HF= HF_HOME=$T/hf
check "resume, 1 ckpt, limit 1, 139 GB free -> ok (need 130)" room 139 1 GRPO_SAVE_TOTAL_LIMIT=1
check "need logged 130" grep -q "need 130 GB" "$T/log"
room 125 1 GRPO_SAVE_TOTAL_LIMIT=1; check "resume, 125 GB free -> short (75)" test $? -eq 75
room 139 0 GRPO_SAVE_TOTAL_LIMIT=1; check "fresh, 0 ckpt, limit 1, 139 GB -> short (75)" test $? -eq 75
check "fresh need logged 240" grep -q "need 240 GB" "$T/log"
check "fresh, 0 ckpt, limit 1, 245 GB -> ok" room 245 0 GRPO_SAVE_TOTAL_LIMIT=1
check "3 ckpts, limit 2 -> counted 2 (need 130)" room 131 3 GRPO_SAVE_TOTAL_LIMIT=2
check "override GRPO_TMP_NEED_GB wins" room 10 0 GRPO_SAVE_TOTAL_LIMIT=1 GRPO_TMP_NEED_GB=5
[ "$fails" -eq 0 ] && echo "ALL OK" || { echo "$fails FAILED"; exit 1; }
