#!/bin/bash
# 1 GPU: which vLLM attention backend works on sm_120 w/o nvcc (FlashInfer JIT
# failed: "Could not find nvcc"). Qwen3-4B + tool call per backend, then gpt-oss.
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:1
#SBATCH -c 16
#SBATCH --mem=100G
#SBATCH -t 01:30:00
#SBATCH -J vllm-probe
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
RUN="uv run --no-project --python 3.12 --with $VLLM_SPEC --with $VLLM_EXTRA"
$RUN vllm serve --help=Attention 2>&1 | grep -iA3 "attention-backend" | head -12
try() {  # try MODEL PARSER BACKEND UTIL NAME
  local M=$1 PAR=$2 BK=$3 UT=$4
  local P=$(free_port) LG=$REPO/logs/vllmprobe-$SLURM_JOB_ID-$(echo "$M-$BK" | tr '/' '_').log
  local ARGS=""; [ -n "$BK" ] && ARGS="--attention-backend $BK"
  $RUN vllm serve $M --port $P --max-model-len 8192 --gpu-memory-utilization $UT \
    --enable-auto-tool-choice --tool-call-parser $PAR $ARGS > $LG 2>&1 &
  local PID=$!
  if wait_http http://localhost:$P/health $PID 1200; then
    PORT=$P MODEL=$M python3 "$REPO/jobs/smoke/tool_call_check.py" 2>&1 | tail -3
    echo "RESULT $M backend=${BK:-default}: OK"; local rc=0
  else echo "RESULT $M backend=${BK:-default}: FAIL ($(grep -E 'RuntimeError|Error:' $LG | tail -1 | cut -c1-200))"; rc=1; fi
  kill $PID 2>/dev/null; wait $PID 2>/dev/null; sleep 5; return $rc
}
OKBK=""
for BK in "" TRITON_ATTN FLASH_ATTN; do
  try Qwen/Qwen3-4B-Instruct-2507 hermes "$BK" 0.5 && { [ -z "$OKBK" ] && OKBK=${BK:-default}; }
done
echo "first working backend for 4B: ${OKBK:-NONE}"
echo "${OKBK:-default}" > "$REPO/runs/vllm_backend_4b"
for BK in TRITON_ATTN "" ; do
  try openai/gpt-oss-120b openai "$BK" 0.92 && { echo "${BK:-default}" > "$REPO/runs/vllm_backend_gptoss"; break; }
done
echo "backend files: 4b=$(cat $REPO/runs/vllm_backend_4b) gptoss=$(cat $REPO/runs/vllm_backend_gptoss 2>/dev/null || echo NONE)"
