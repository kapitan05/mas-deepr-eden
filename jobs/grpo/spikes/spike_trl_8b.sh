#!/bin/bash
# Milestone 2.4 — GRPO Engine Spike 2: Patched TRL AsyncGRPOTrainer on 8B (W4).
#
# Topology (2 nodes x 2 RTX PRO 6000 96 GB):
#   Node 0 (TASK_NODE_RANK=0): vLLM DP=2 (--enable-scale-out, NCCL weight sync)
#   Node 1 (TASK_NODE_RANK=1): 2-GPU TRL AsyncGRPOTrainer learner + compare.py
#
# Tests up to three 8B memory strategies sequentially; for EACH mode:
#   - Sub-phase p1 (train): fresh vLLM -> compare base -> train steps 0->3
#     (saving checkpoint-2) -> stop vLLM.
#   - Sub-phase p2 (resume): FRESH vLLM + FRESH accelerate launch -> resume
#     from checkpoint-2 up to step 5 -> save final weights -> compare final
#     (proves authentic cross-job resume AND clean NCCL sync with zero stale
#     communicators!).
#
# Observability: live W&B curves (when WANDB_API_KEY set), Gate A summary to
# W&B + runs/grpo/spikes/trl/summary.json, events.log, and private HF backup.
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
spike_event "start model=$MODEL trl=$TRL_SPEC modes='$SPIKE_MODES' max_len=$MAX_MODEL_LEN"

# -- 1. Node-local venv with Eden-proven vllm + TRL + PEFT + bitsandbytes + wandb + tenacity
export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
uv venv --python 3.12 "$LOCAL/venv" >/dev/null || { touch "$RDV/fail"; exit 1; }
# shellcheck disable=SC1091
. "$LOCAL/venv/bin/activate"
EXTRA_PKGS=(accelerate "transformers[kernels]" datasets peft bitsandbytes aiohttp jmespath wandb "tenacity>=9.0")
if ! uv pip install -q "$VLLM_SPEC" "$VLLM_EXTRA" "$TRL_SPEC" "${EXTRA_PKGS[@]}"; then
  say "install with $TRL_SPEC failed -> trying trl==1.18.2 fallback"
  uv pip install -q "$VLLM_SPEC" "$VLLM_EXTRA" "trl==1.18.2" "${EXTRA_PKGS[@]}" \
    || { spike_event "TRL install failed"; touch "$RDV/fail"; exit 1; }
fi
python -c "
import torch, vllm, trl, transformers, accelerate, peft, wandb
print('versions:', 'torch', torch.__version__, 'vllm', vllm.__version__,
      'trl', trl.__version__, 'transformers', transformers.__version__,
      'accelerate', accelerate.__version__, 'peft', peft.__version__,
      'wandb', wandb.__version__)
" || { spike_event "TRL core imports failed"; touch "$RDV/fail"; exit 1; }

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

# -- 3. Node 0: serve vLLM per sub-phase (<mode>-p1, <mode>-p2)
VP=""
serve_subphase() {
  local tag=$1 p
  p=$(free_port)
  say "[$tag] starting vLLM DP=${N_VLLM} on port $p"
  CUDA_VISIBLE_DEVICES=0,1 VLLM_SERVER_DEV_MODE=1 vllm serve "$MODEL" \
    --host 0.0.0.0 --port "$p" \
    --data-parallel-size "$N_VLLM" \
    --enable-scale-out \
    --weight-transfer-config '{"backend":"nccl"}' \
    --logprobs-mode processed_logprobs \
    --max-logprobs -1 \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization 0.85 \
    > "$OUT_HOME/${tag}-vllm.log" 2>&1 &
  VP=$!
  SPIKE_PIDS+=("$VP")
  wait_http "http://localhost:$p/health" "$VP" 1200 \
    || { say "[$tag] vLLM failed"; tail -30 "$OUT_HOME/${tag}-vllm.log"; touch "$RDV/fail"; return 1; }
  rdv_put "$RDV/$tag/url" "http://${NODE_IP}:$p"
  say "[$tag] vLLM up -> waiting for learner"
  rdv_wait "$RDV/$tag/done" 3600 || true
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
    timeout 600 python "$SRC/jobs/diag/compare.py" > "$log" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ]; then
    say "[$mode] compare $tag failed (rc=$rc)"
    tail -20 "$log" | cut -c1-300
  fi
  grep "^CMP" "$log" || true
  return "$rc"
}

if [ "$NODE_RANK" = 0 ]; then
  for mode in $SPIKE_MODES; do
    for sub in p1 p2; do
      tag="${mode}-${sub}"
      mkdir -p "$RDV/$tag"
      rdv_wait "$RDV/$tag/go" 1800 || break 2
      [ "$(cat "$RDV/$tag/go")" = "yes" ] || continue
      serve_subphase "$tag" || break 2
    done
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

run_learner() {
  local mode=$1 phase=$2 url=$3 mode_out=$4 log_path=$5
  local launch_cmd=(accelerate launch --num_processes "$N_LEARN" --main_process_port "$(free_port)")
  local use_yaml=0
  if [ "$mode" = "fsdp2_offload" ]; then
    local fsdp_yaml=$LOCAL/fsdp2_offload.yaml
    PYTHONPATH="$SRC/jobs/grpo/spikes" python - "$fsdp_yaml" "$N_LEARN" <<'PY'
import pathlib, sys
import spike_trl_8b
spike_trl_8b.write_fsdp2_accelerate_yaml(
    pathlib.Path(sys.argv[1]), num_processes=int(sys.argv[2]), offload_params=True
)
PY
    launch_cmd+=(--config_file "$fsdp_yaml")
    use_yaml=1
  else
    launch_cmd+=(--multi_gpu --mixed_precision bf16)
  fi
  CUDA_VISIBLE_DEVICES=0,1 \
    MODEL="$MODEL" VLLM_URL="$url" PROMPTS="$PROMPTS" OUT="$mode_out" \
    STATE="$OUT_HOME/$mode" SPIKE_MODE="$mode" SPIKE_PHASE="$phase" \
    N_LEARN="$N_LEARN" STEPS_INITIAL="$STEPS_INITIAL" STEPS_RESUME="$STEPS_RESUME" \
    MAX_COMPLETION_LEN="$MAX_COMPLETION_LEN" TOKEN_BUDGET="$TOKEN_BUDGET" \
    LR="$LR" USE_ACCELERATE_FSDP_YAML="$use_yaml" \
    WANDB_RUN_GROUP="spike-trl-${SLURM_JOB_ID:-manual}" \
    timeout 2400 "${launch_cmd[@]}" "$SRC/jobs/grpo/spikes/spike_trl_8b.py" \
    > "$log_path" 2>&1
}

for mode in $SPIKE_MODES; do
  t1="${mode}-p1"
  t2="${mode}-p2"
  mkdir -p "$RDV/$t1" "$RDV/$t2" "$OUT_HOME/$mode"
  MODE_OUT=$SPIKE_TMP_CKPT/$mode
  rm -rf "$MODE_OUT"
  mkdir -p "$MODE_OUT"

  # -- Phase 1: compare base + train steps 0 -> STEPS_INITIAL (save checkpoint-2)
  rdv_put "$RDV/$t1/go" "yes"
  if ! rdv_wait "$RDV/$t1/url" 1500; then
    spike_event "[$mode] p1 vLLM never came up"
    touch "$RDV/$t1/done"
    rdv_put "$RDV/$t2/go" "skip"
    touch "$RDV/fail"
    break
  fi
  URL1=$(cat "$RDV/$t1/url")
  spike_event "[$mode] p1: compare base + train ($STEPS_INITIAL steps)"
  run_compare "$mode" base "$MODEL" "$URL1"

  LOG1="$OUT_HOME/${mode}-p1-learner.log"
  P1_PHASE=$([ "$STEPS_RESUME" -gt 0 ] && echo train || echo all)
  run_learner "$mode" "$P1_PHASE" "$URL1" "$MODE_OUT" "$LOG1"
  rc1=$?
  grep -E "^SPIKE_" "$LOG1" | cut -c1-600 | tail -30 || true

  rc2=1
  SYNC_VERDICT="SKIPPED"
  if [ "$rc1" -eq 0 ] && [ "$STEPS_RESUME" -eq 0 ]; then
    ANY_TRAIN_OK=1
    ANY_RESUME_OK=1
    rc2=0
    CMP_REF=$(python -c "import json; print(json.load(open('$OUT_HOME/$mode/result-$mode.json'))['compare_ref'])" 2>/dev/null || echo "$MODE_OUT/final")
    spike_event "[$mode] p1: compare final ($CMP_REF)"
    if run_compare "$mode" final "$CMP_REF" "$URL1"; then
      if grep -q "REPLICAS_MATCH" "$OUT_HOME/${mode}-cmp-final.log" 2>/dev/null; then
        SYNC_VERDICT="REPLICAS_MATCH"
      elif grep -q "REPLICAS_MISMATCH" "$OUT_HOME/${mode}-cmp-final.log" 2>/dev/null; then
        SYNC_VERDICT="REPLICAS_MISMATCH"
      else
        SYNC_VERDICT="COMPARE_NO_VERDICT"
      fi
    else
      SYNC_VERDICT="COMPARE_FAILED"
    fi
    if [ -z "$BEST_MODE" ] || [ "$SYNC_VERDICT" = "REPLICAS_MATCH" ]; then
      BEST_MODE=$mode
      BEST_SYNC=$SYNC_VERDICT
    fi
    touch "$RDV/$t1/done"
    rdv_put "$RDV/$t2/go" "skip"
  elif [ "$rc1" -eq 0 ]; then
    touch "$RDV/$t1/done"
    ANY_TRAIN_OK=1
    # -- Phase 2: fresh vLLM + fresh learner resuming from checkpoint-2 -> step 5
    rdv_put "$RDV/$t2/go" "yes"
    if rdv_wait "$RDV/$t2/url" 1500; then
      URL2=$(cat "$RDV/$t2/url")
      spike_event "[$mode] p2: fresh vLLM + resume (+$STEPS_RESUME steps)"
      LOG2="$OUT_HOME/${mode}-p2-learner.log"
      run_learner "$mode" resume "$URL2" "$MODE_OUT" "$LOG2"
      rc2=$?
      grep -E "^SPIKE_" "$LOG2" | cut -c1-600 | tail -30 || true
      if [ "$rc2" -eq 0 ]; then
        ANY_RESUME_OK=1
        CMP_REF=$(python -c "import json; print(json.load(open('$OUT_HOME/$mode/result-$mode.json'))['compare_ref'])" 2>/dev/null || echo "$MODE_OUT/final")
        spike_event "[$mode] p2: compare final ($CMP_REF)"
        if run_compare "$mode" final "$CMP_REF" "$URL2"; then
          if grep -q "REPLICAS_MATCH" "$OUT_HOME/${mode}-cmp-final.log" 2>/dev/null; then
            SYNC_VERDICT="REPLICAS_MATCH"
          elif grep -q "REPLICAS_MISMATCH" "$OUT_HOME/${mode}-cmp-final.log" 2>/dev/null; then
            SYNC_VERDICT="REPLICAS_MISMATCH"
          else
            SYNC_VERDICT="COMPARE_NO_VERDICT"
          fi
        else
          SYNC_VERDICT="COMPARE_FAILED"
        fi
        if [ -z "$BEST_MODE" ] || [ "$SYNC_VERDICT" = "REPLICAS_MATCH" ]; then
          BEST_MODE=$mode
          BEST_SYNC=$SYNC_VERDICT
        fi
      else
        spike_event "[$mode] p2 resume failed rc=$rc2"
        grep -vi warning "$LOG2" | tail -30 | cut -c1-300 || true
      fi
      touch "$RDV/$t2/done"
    else
      spike_event "[$mode] p2 vLLM never came up"
      touch "$RDV/$t2/done" "$RDV/fail"
    fi
  else
    touch "$RDV/$t1/done"
    spike_event "[$mode] p1 train failed rc=$rc1"
    grep -vi warning "$LOG1" | tail -30 | cut -c1-300 || true
    rdv_put "$RDV/$t2/go" "skip"
  fi

  python - "$MODES_SUMMARY" "$mode" "$rc1" "$rc2" "$SYNC_VERDICT" \
      "$OUT_HOME/$mode/result-$mode.json" "$OUT_HOME/${mode}-cmp-final.log" <<'PY'
import json, pathlib, re, sys
p, m, rc1, rc2, sv = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
rp, cp = pathlib.Path(sys.argv[6]), pathlib.Path(sys.argv[7])
d = json.loads(open(p).read())
entry = json.loads(rp.read_text()) if rp.is_file() else {}
entry.update({"rc_train": rc1, "rc_resume": rc2, "sync_status": sv})
if cp.is_file():
    txt = cp.read_text(errors="replace")
    for k in ("base_noise", "training_change", "server_distance_from_base"):
        hit = re.search(rf"{k}=([0-9.eE+-]+)", txt)
        if hit:
            entry[k] = float(hit.group(1))
d[m] = entry
open(p, "w").write(json.dumps(d, indent=1))
PY

  rm -rf "$MODE_OUT"
done

WALL_S=$((SECONDS - T0))
stop_gpu_monitor
cp "$GPU_CSV" "$OUT_HOME/gpu-node1.csv" 2>/dev/null || true
rdv_wait "$RDV/node0_gpu_copied" 120 || true

BEST_SYNC_S=""
if [ -n "$BEST_MODE" ]; then
  BEST_SYNC_S=$(python -c "import json; v=json.load(open('$OUT_HOME/$BEST_MODE/result-$BEST_MODE.json')).get('sync_seconds'); print('' if v is None else v)" 2>/dev/null || true)
  if [ -z "$BEST_SYNC_S" ] && [ -f "$OUT_HOME/${BEST_MODE}-p2-learner.log" ]; then
    BEST_SYNC_S=$(PYTHONPATH="$SRC/src" python -m mas_deepr_eden.grpo.spike_utils parse-sync-seconds --log "$OUT_HOME/${BEST_MODE}-p2-learner.log" 2>/dev/null || true)
  fi
fi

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
  --wandb-project "$WANDB_PROJECT"
  --wandb-name "spike-trl-${BEST_MODE:-failed}-${SLURM_JOB_ID:-m}"
  --wandb-group "spike-trl-${SLURM_JOB_ID:-manual}"
  --out "$OUT_HOME/summary.json"
)
[ -n "$BEST_SYNC_S" ] && SUM_ARGS+=(--sync-seconds "$BEST_SYNC_S")
[ "$ANY_TRAIN_OK" = 1 ] && SUM_ARGS+=(--train-ok)
[ "$ANY_RESUME_OK" = 1 ] && SUM_ARGS+=(--resume-ok)

echo "=== SPIKE TRL SUMMARY ==="
PYTHONPATH="$SRC/src" python -m mas_deepr_eden.grpo.spike_utils write-summary "${SUM_ARGS[@]}" || true

if spike_gate_a_passed python "$OUT_HOME/summary.json"; then
  touch "$OUT_HOME/DONE"
  spike_event "PASS ($BEST_MODE sync=$BEST_SYNC) -> $OUT_HOME/DONE"
  spike_hf_backup python "$OUT_HOME" "grpo/spikes/trl"
  exit 0
fi
spike_event "FAIL: Gate A did not pass (mode=${BEST_MODE:-failed} sync=$BEST_SYNC; see summary.json)"
spike_hf_backup python "$OUT_HOME" "grpo/spikes/trl"
exit 1
