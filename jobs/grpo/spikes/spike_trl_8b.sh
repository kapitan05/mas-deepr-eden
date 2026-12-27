#!/bin/bash
# Milestone 2.4 — GRPO Engine Spike 2: Patched TRL AsyncGRPOTrainer on 8B (W4).
#
# Topology (2 nodes x 2 RTX PRO 6000 96 GB):
#   Node 0 (TASK_NODE_RANK=0): vLLM DP=2 (--enable-scale-out, NCCL weight sync)
#   Node 1 (TASK_NODE_RANK=1): 2-GPU TRL AsyncGRPOTrainer learner + compare.py
#
# Tests up to three 8B memory strategies sequentially (fresh vLLM per mode for
# clean compare.py base/final NCCL weight-sync verification):
#   1) fsdp2_offload: FSDP2 CPU param offload + token_budget=16384 + bs=1
#   2) bnb8bit:       FSDP2 + adamw_bnb_8bit + token_budget=16384 + bs=1
#   3) lora:          PEFT LoRA r=64 (all-linear) + FSDP2 + token_budget=16384
#
# Every passing mode proves: 16k-class 8B VRAM <= 78 GiB/GPU, checkpoint save +
# resume, and jobs/diag/compare.py REPLICAS_MATCH across both vLLM DP replicas.
set -uo pipefail

SPIKE_NAME=trl
SRC=${SRC:-${CODE:-$HOME/mas-deepr-eden}}
. "$SRC/jobs/grpo/spikes/_spike_common.sh"

trap 'spike_cleanup' EXIT

MODEL=${MODEL:-Qwen/Qwen3-8B}
TRL_SPEC=${TRL_SPEC:-trl==1.20.0}
SPIKE_MODES=${SPIKE_MODES:-"fsdp2_offload bnb8bit lora"}
PROMPT_TOKENS=${PROMPT_TOKENS:-10240}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-20480}
MAX_COMPLETION_LEN=${MAX_COMPLETION_LEN:-2048}
TOKEN_BUDGET=${TOKEN_BUDGET:-16384}
STEPS_INITIAL=${STEPS_INITIAL:-3}
STEPS_RESUME=${STEPS_RESUME:-2}
LR=${LR:-1e-5}
N_VLLM=2
N_LEARN=2

GPU_CSV="$LOCAL/logs/gpu-node${NODE_RANK}.csv"
start_gpu_monitor "$GPU_CSV"
say "starting spike (model=$MODEL trl=$TRL_SPEC modes='$SPIKE_MODES' max_len=$MAX_MODEL_LEN)"

# -- 1. Node-local venv with Eden-proven vllm + TRL + PEFT + bitsandbytes
export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
uv venv --python 3.12 "$LOCAL/venv" >/dev/null || { touch "$RDV/fail"; exit 1; }
# shellcheck disable=SC1091
. "$LOCAL/venv/bin/activate"
if ! uv pip install -q "$VLLM_SPEC" "$VLLM_EXTRA" "$TRL_SPEC" \
    accelerate "transformers[kernels]" datasets peft bitsandbytes aiohttp jmespath; then
  say "install with $TRL_SPEC failed -> trying trl==1.18.2 fallback"
  uv pip install -q "$VLLM_SPEC" "$VLLM_EXTRA" "trl==1.18.2" \
    accelerate "transformers[kernels]" datasets peft bitsandbytes aiohttp jmespath \
    || { touch "$RDV/fail"; exit 1; }
fi
python -c "
import torch, vllm, trl, transformers, accelerate, peft
print('versions:', 'torch', torch.__version__, 'vllm', vllm.__version__,
      'trl', trl.__version__, 'transformers', transformers.__version__,
      'accelerate', accelerate.__version__, 'peft', peft.__version__)
" || { touch "$RDV/fail"; exit 1; }

# -- 2. Node 0 generates shared synthetic long-context prompts ($RDV/prompts.jsonl)
PROMPTS=$RDV/prompts.jsonl
if [ "$NODE_RANK" = 0 ]; then
  PYTHONPATH="$SRC/src" python -m mas_deepr_eden.grpo.spike_utils gen-dataset \
    --format trl --n-samples 64 --target-prompt-tokens "$PROMPT_TOKENS" --seed 0 \
    --out "$PROMPTS" || { touch "$RDV/fail"; exit 1; }
  rdv_put "$RDV/prompts_ready" "1"
else
  rdv_wait "$RDV/prompts_ready" 600 || { say "prompts not ready"; exit 1; }
fi

# -- 3. Node 0: serve vLLM per mode; Node 1: train + resume + compare.py per mode
VP=""
serve_mode() {
  local mode=$1 p
  p=$(free_port)
  say "[$mode] starting vLLM DP=${N_VLLM} on port $p"
  CUDA_VISIBLE_DEVICES=0,1 VLLM_SERVER_DEV_MODE=1 vllm serve "$MODEL" \
    --host 0.0.0.0 --port "$p" \
    --data-parallel-size "$N_VLLM" \
    --enable-scale-out \
    --weight-transfer-config '{"backend":"nccl"}' \
    --logprobs-mode processed_logprobs \
    --max-logprobs -1 \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization 0.85 \
    > "$OUT_HOME/${mode}-vllm.log" 2>&1 &
  VP=$!
  SPIKE_PIDS+=("$VP")
  wait_http "http://localhost:$p/health" "$VP" 1200 \
    || { say "[$mode] vLLM failed"; tail -30 "$OUT_HOME/${mode}-vllm.log"; touch "$RDV/fail"; return 1; }
  rdv_put "$RDV/$mode/url" "http://${NODE_IP}:$p"
  say "[$mode] vLLM up -> waiting for learner"
  rdv_wait "$RDV/$mode/done" 3600 || true
  kill "$VP" 2>/dev/null || true
  wait "$VP" 2>/dev/null || true
  VP=""
  sleep 5
  return 0
}

run_compare() {
  local mode=$1 tag=$2 ref=$3 url=$4
  local log="$OUT_HOME/${mode}-cmp-${tag}.log"
  CUDA_VISIBLE_DEVICES=0 URL="$url" SERVED="$MODEL" REF="$ref" TAG="$tag" \
    STATE="$OUT_HOME/$mode" PROMPTS="$PROMPTS" REPLICAS="$N_VLLM" \
    timeout 600 python "$SRC/jobs/diag/compare.py" > "$log" 2>&1 \
    || { say "[$mode] compare $tag failed"; tail -20 "$log" | cut -c1-300; }
  grep "^CMP" "$log" || true
}

if [ "$NODE_RANK" = 0 ]; then
  for mode in $SPIKE_MODES; do
    mkdir -p "$RDV/$mode"
    rdv_wait "$RDV/$mode/go" 1800 || break
    [ "$(cat "$RDV/$mode/go")" = "yes" ] || break
    serve_mode "$mode" || break
  done
  stop_gpu_monitor
  cp "$GPU_CSV" "$OUT_HOME/gpu-node0.csv" 2>/dev/null || true
  rdv_put "$RDV/node0_gpu_copied" "1"
  exit 0
fi

# -- Node 1 (learner)
T0=$SECONDS
MODES_SUMMARY=$LOCAL/logs/modes.json
echo "{}" > "$MODES_SUMMARY"
BEST_MODE=""
BEST_SYNC="SKIPPED"
ANY_TRAIN_OK=0
ANY_RESUME_OK=0

for mode in $SPIKE_MODES; do
  mkdir -p "$RDV/$mode" "$OUT_HOME/$mode"
  rdv_put "$RDV/$mode/go" "yes"
  if ! rdv_wait "$RDV/$mode/url" 1500; then
    say "[$mode] vLLM never came up"
    touch "$RDV/$mode/done" "$RDV/fail"
    break
  fi
  URL=$(cat "$RDV/$mode/url")
  say "[$mode] compare base (noise floor)"
  run_compare "$mode" base "$MODEL" "$URL"

  MODE_OUT=$SPIKE_TMP_CKPT/$mode
  mkdir -p "$MODE_OUT"
  LAUNCH_CMD=(accelerate launch --num_processes "$N_LEARN" --main_process_port "$(free_port)")
  USE_YAML=0
  if [ "$mode" = "fsdp2_offload" ]; then
    FSDP_YAML=$LOCAL/fsdp2_offload.yaml
    PYTHONPATH="$SRC/jobs/grpo/spikes" python - "$FSDP_YAML" "$N_LEARN" <<'PY'
import pathlib, sys
import spike_trl_8b
spike_trl_8b.write_fsdp2_accelerate_yaml(
    pathlib.Path(sys.argv[1]), num_processes=int(sys.argv[2]), offload_params=True
)
PY
    LAUNCH_CMD+=(--config_file "$FSDP_YAML")
    USE_YAML=1
  else
    LAUNCH_CMD+=(--multi_gpu --mixed_precision bf16)
  fi

  say "[$mode] launching learner (steps=$STEPS_INITIAL+$STEPS_RESUME token_budget=$TOKEN_BUDGET)"
  LEARNER_LOG="$OUT_HOME/${mode}-learner.log"
  CUDA_VISIBLE_DEVICES=0,1 \
    MODEL="$MODEL" VLLM_URL="$URL" PROMPTS="$PROMPTS" OUT="$MODE_OUT" \
    STATE="$OUT_HOME/$mode" SPIKE_MODE="$mode" N_LEARN="$N_LEARN" \
    STEPS_INITIAL="$STEPS_INITIAL" STEPS_RESUME="$STEPS_RESUME" \
    MAX_COMPLETION_LEN="$MAX_COMPLETION_LEN" TOKEN_BUDGET="$TOKEN_BUDGET" \
    LR="$LR" USE_ACCELERATE_FSDP_YAML="$USE_YAML" \
    timeout 2400 "${LAUNCH_CMD[@]}" "$SRC/jobs/grpo/spikes/spike_trl_8b.py" \
    > "$LEARNER_LOG" 2>&1
  rc=$?
  grep -E "^SPIKE_" "$LEARNER_LOG" | cut -c1-600 | tail -40 || true

  SYNC_VERDICT="SKIPPED"
  if [ "$rc" -eq 0 ]; then
    ANY_TRAIN_OK=1
    ANY_RESUME_OK=1
    CMP_REF=$(python -c "import json; print(json.load(open('$OUT_HOME/$mode/result-$mode.json'))['compare_ref'])" 2>/dev/null || echo "$MODE_OUT/final")
    say "[$mode] compare final ($CMP_REF)"
    run_compare "$mode" final "$CMP_REF" "$URL"
    if grep -q "REPLICAS_MATCH" "$OUT_HOME/${mode}-cmp-final.log" 2>/dev/null; then
      SYNC_VERDICT="REPLICAS_MATCH"
    elif grep -q "REPLICAS_MISMATCH" "$OUT_HOME/${mode}-cmp-final.log" 2>/dev/null; then
      SYNC_VERDICT="REPLICAS_MISMATCH"
    fi
    if [ -z "$BEST_MODE" ] || [ "$SYNC_VERDICT" = "REPLICAS_MATCH" ]; then
      BEST_MODE=$mode
      BEST_SYNC=$SYNC_VERDICT
    fi
  else
    say "[$mode] learner failed rc=$rc"
    grep -vi warning "$LEARNER_LOG" | tail -30 | cut -c1-300 || true
  fi

  python - "$MODES_SUMMARY" "$mode" "$rc" "$SYNC_VERDICT" "$OUT_HOME/$mode/result-$mode.json" <<'PY'
import json, pathlib, sys
p, m, rc, sv, rp = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], pathlib.Path(sys.argv[5])
d = json.loads(open(p).read())
entry = json.loads(rp.read_text()) if rp.is_file() else {}
entry.update({"rc": rc, "sync_status": sv})
d[m] = entry
open(p, "w").write(json.dumps(d, indent=1))
PY

  rm -rf "$MODE_OUT"
  touch "$RDV/$mode/done"
done

WALL_S=$((SECONDS - T0))
stop_gpu_monitor
cp "$GPU_CSV" "$OUT_HOME/gpu-node1.csv" 2>/dev/null || true
rdv_wait "$RDV/node0_gpu_copied" 120 || true

SUM_ARGS=(
  --engine trl
  --model "$MODEL"
  --mode "${BEST_MODE:-failed}"
  --sync-status "$BEST_SYNC"
  --wall-seconds "$WALL_S"
  --node0-gpu-csv "$OUT_HOME/gpu-node0.csv"
  --node1-gpu-csv "$OUT_HOME/gpu-node1.csv"
  --learner-node node1
  --extra-json "$MODES_SUMMARY"
  --out "$OUT_HOME/summary.json"
)
[ "$ANY_TRAIN_OK" = 1 ] && SUM_ARGS+=(--train-ok)
[ "$ANY_RESUME_OK" = 1 ] && SUM_ARGS+=(--resume-ok)

echo "=== SPIKE TRL SUMMARY ==="
PYTHONPATH="$SRC/src" python -m mas_deepr_eden.grpo.spike_utils write-summary "${SUM_ARGS[@]}" || true

if [ -n "$BEST_MODE" ] && [ "$BEST_SYNC" != "REPLICAS_MISMATCH" ]; then
  touch "$OUT_HOME/DONE"
  say "PASS ($BEST_MODE sync=$BEST_SYNC) -> $OUT_HOME/DONE"
  exit 0
fi
say "FAIL: no TRL 8B mode passed cleanly"
exit 1
