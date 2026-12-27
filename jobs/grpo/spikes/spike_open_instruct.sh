#!/bin/bash
# Milestone 2.3 — GRPO Engine Spike 1: Upstream allenai/open-instruct HEAD + Ray (W4).
#
# Topology (2 nodes x 2 RTX PRO 6000 96 GB = 4 GPUs total):
#   Ray cluster across Node 0 (head) + Node 1 (worker) over eno16905np1 IPv4.
#   2 learner GPUs (--num_learners_per_node 2) + 2 vLLM rollout engines
#   (--vllm_num_engines 2 --vllm_tensor_parallel_size 1 --vllm_sync_backend nccl).
#
# Backends tested in OI_BACKENDS (default: "deepspeed_z3_offload fsdp2"):
#   1) deepspeed_z3_offload: open_instruct/grpo_fast.py with DeepSpeed ZeRO-3 +
#      --deepspeed_offload_optimizer --use_cpu_adam (200 GB host RAM offload)
#   2) fsdp2: open_instruct/grpo.py with --fsdp_shard_degree 2 --fsdp_num_replicas 1
#      --activation_memory_budget 0.25 --inflight_updates True (fallback if
#      DeepSpeedCPUAdam C++ JIT fails on Eden)
#
# Observability: live W&B tracking (when WANDB_API_KEY set), Gate A summary to
# W&B + runs/grpo/spikes/open-instruct/summary.json, events.log, and private HF
# backup (grpo/spikes/open-instruct).
set -uo pipefail

SPIKE_NAME=open-instruct
SRC=${SRC:-${CODE:-$HOME/mas-deepr-eden}}
. "$SRC/jobs/grpo/spikes/_spike_common.sh"

trap 'spike_cleanup' EXIT

MODEL=${MODEL:-Qwen/Qwen3-8B}
OI_REPO=${OI_REPO:-https://github.com/allenai/open-instruct.git}
OI_REF=${OI_REF:-main}
OI_CUDA_GROUP=${OI_CUDA_GROUP:-cuda13}
OI_BACKENDS=${OI_BACKENDS:-"deepspeed_z3_offload fsdp2"}
STOP_ON_PASS=${STOP_ON_PASS:-1}
PROMPT_TOKENS=${PROMPT_TOKENS:-10240}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-12288}
RESPONSE_LEN=${RESPONSE_LEN:-4096}
PACK_LEN=${PACK_LEN:-16384}
N_SAMPLES=${N_SAMPLES:-64}
CPUS_PER_NODE=${SLURM_CPUS_ON_NODE:-32}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-2}

GPU_CSV="$LOCAL/logs/gpu-node${NODE_RANK}.csv"
start_gpu_monitor "$GPU_CSV"
spike_event "start model=$MODEL ref=$OI_REF cuda_group=$OI_CUDA_GROUP backends='$OI_BACKENDS'"

# -- 1. Clone and install open-instruct into identical node-local path on BOTH nodes
OI_DIR=$SPIKE_ENGINE_DIR/open-instruct
rm -rf "$OI_DIR"
git clone --depth 1 --branch "$OI_REF" "$OI_REPO" "$OI_DIR" \
  || { git clone -q "$OI_REPO" "$OI_DIR" && git -C "$OI_DIR" checkout -q "$OI_REF"; } \
  || { spike_event "git clone open-instruct failed"; touch "$RDV/fail"; exit 1; }
OI_SHA=$(git -C "$OI_DIR" rev-parse --short HEAD)
say "open-instruct commit=$OI_SHA"

export UV_PROJECT_ENVIRONMENT=$OI_DIR/.venv
SYNC_GROUP=$OI_CUDA_GROUP
if ! (cd "$OI_DIR" && uv sync --group "$SYNC_GROUP"); then
  ALT_GROUP=$([ "$SYNC_GROUP" = cuda13 ] && echo cuda12 || echo cuda13)
  say "uv sync --group $SYNC_GROUP failed -> trying --group $ALT_GROUP"
  SYNC_GROUP=$ALT_GROUP
  (cd "$OI_DIR" && uv sync --group "$SYNC_GROUP") \
    || { spike_event "open-instruct install failed for cuda13 and cuda12"; touch "$RDV/fail"; exit 1; }
fi
# pyopenssl>=25.1: Eden sm_120 OpenSSL fix; tenacity: hf_backup.py retry decorator.
uv pip install -q --python "$UV_PROJECT_ENVIRONMENT/bin/python" \
  "pyopenssl>=25.1" "tenacity>=9.0" || true

OI_PY=$UV_PROJECT_ENVIRONMENT/bin/python
OI_RAY=$UV_PROJECT_ENVIRONMENT/bin/ray
"$OI_PY" -c "
import torch, vllm, ray, transformers, deepspeed
print('versions:', 'torch', torch.__version__, 'cuda', torch.version.cuda,
      'vllm', vllm.__version__, 'ray', ray.__version__,
      'transformers', transformers.__version__, 'deepspeed', deepspeed.__version__)
try:
    import flash_attn
    print('flash_attn:', flash_attn.__version__)
except Exception as e:
    print('flash_attn unavailable:', e)
" || { spike_event "core imports failed"; touch "$RDV/fail"; exit 1; }

# -- 2. Start 2-node Ray cluster
if [ "$NODE_RANK" != 0 ]; then
  start_ray_worker_and_wait "$OI_RAY" "$NGPUS_PER_NODE" "$CPUS_PER_NODE"
  rc=$?
  stop_gpu_monitor
  cp "$GPU_CSV" "$OUT_HOME/gpu-node1.csv" 2>/dev/null || true
  exit "$rc"
fi

start_ray_head "$OI_RAY" "$NGPUS_PER_NODE" "$CPUS_PER_NODE" \
  || { spike_event "Ray head failed"; touch "$RDV/fail"; exit 1; }
EXP_GPUS=$((NNODES * NGPUS_PER_NODE))
wait_ray_cluster "$OI_PY" "$EXP_GPUS" 900 \
  || { spike_event "Ray cluster did not reach ${EXP_GPUS} GPUs"; touch "$RDV/fail"; exit 1; }

# -- 3. Generate synthetic long-context dataset readable by both nodes ($RDV/data)
DATA_DIR=$RDV/data
mkdir -p "$DATA_DIR"
PYTHONPATH="$SRC/src" "$OI_PY" -m mas_deepr_eden.grpo.spike_utils gen-dataset \
  --format open_instruct --n-samples "$N_SAMPLES" \
  --target-prompt-tokens "$PROMPT_TOKENS" --seed 0 \
  --out "$DATA_DIR/train.jsonl" || { touch "$RDV/fail"; exit 1; }
PYTHONPATH="$SRC/src" "$OI_PY" -m mas_deepr_eden.grpo.spike_utils gen-dataset \
  --format open_instruct --n-samples 8 \
  --target-prompt-tokens "$PROMPT_TOKENS" --seed 1 \
  --out "$DATA_DIR/eval.jsonl" || { touch "$RDV/fail"; exit 1; }

# -- 4. Run candidate open-instruct backends (initial 3 steps + resume to step 5)
export TORCH_COMPILE_DISABLE=1
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_OPEN_INSTRUCT="0.0.0+eden"
export VLLM_ALLOW_INSECURE_SERIALIZATION=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_USE_V1=1

TRACK_ARGS=()
if spike_wandb_enabled; then
  TRACK_ARGS=(
    --with_tracking
    --wandb_project "$WANDB_PROJECT"
    --wandb_group_name "spike-oi-${SLURM_JOB_ID:-manual}"
  )
fi

PASSED_BACKEND=""
LAST_TRAIN_OK=0
LAST_RESUME_OK=0
RESULTS_JSON=$LOCAL/logs/backends.json
echo "{}" > "$RESULTS_JSON"
T0=$SECONDS

run_oi_backend() {
  local backend=$1
  local bdir=$SPIKE_TMP_CKPT/$backend
  local ckpt_dir=$bdir/ckpt
  local out_dir=$bdir/out
  # CRITICAL: ckpt_dir MUST NOT exist on phase 1; open-instruct tries to resume
  # whenever os.path.exists(checkpoint_state_dir) is True and crashes if empty!
  rm -rf "$ckpt_dir"
  mkdir -p "$bdir" "$out_dir"

  # 4 unique prompts * 4 samples = 16 episodes per step -> 48 = 3 steps, 80 = 5 steps.
  local common_args=(
    --dataset_mixer_list "$DATA_DIR/train.jsonl" "$N_SAMPLES"
    --dataset_mixer_list_splits train
    --dataset_mixer_eval_list "$DATA_DIR/eval.jsonl" 8
    --dataset_mixer_eval_list_splits train
    --max_prompt_token_length "$MAX_PROMPT_LEN"
    --response_length "$RESPONSE_LEN"
    --pack_length "$PACK_LEN"
    --per_device_train_batch_size 1
    --num_unique_prompts_rollout 4
    --num_samples_per_prompt_rollout 4
    --num_mini_batches 1
    --num_epochs 1
    --model_name_or_path "$MODEL"
    --learning_rate 1e-6
    --beta 0.0
    --load_ref_policy false
    --apply_verifiable_reward true
    --ground_truths_key ground_truth
    --sft_messages_key messages
    --gradient_checkpointing
    --num_learners_per_node 2
    --vllm_num_engines 2
    --vllm_tensor_parallel_size 1
    --vllm_sync_backend nccl
    --vllm_gpu_memory_utilization 0.80
    --vllm_enable_prefix_caching
    --seed 1
    --local_eval_every 0
    --save_freq 2
    --checkpoint_state_freq 2
    --checkpoint_state_dir "$ckpt_dir"
    --output_dir "$out_dir"
    --push_to_hub false
    --try_auto_save_to_beaker false
    "${TRACK_ARGS[@]}"
  )

  local script="" extra_args=()
  if [ "$backend" = "deepspeed_z3_offload" ]; then
    script="open_instruct/grpo_fast.py"
    extra_args=(
      --deepspeed_stage 3
      --deepspeed_offload_optimizer
      --use_cpu_adam
    )
  elif [ "$backend" = "fsdp2" ]; then
    script="open_instruct/grpo.py"
    extra_args=(
      --fsdp_shard_degree 2
      --fsdp_num_replicas 1
      --activation_memory_budget 0.25
      --inflight_updates True
    )
  else
    say "unknown backend: $backend"
    return 1
  fi

  local log1="$OUT_HOME/${backend}-run1.log"
  local log2="$OUT_HOME/${backend}-resume.log"
  spike_event "[$backend] phase 1: 3-step train + checkpoint at step 2 ($script)"
  local t_start=$SECONDS
  (cd "$OI_DIR" && timeout 2400 "$OI_PY" "$script" \
    --exp_name "spike-oi-${backend}-1-${SLURM_JOB_ID:-m}" \
    --total_episodes 48 \
    "${common_args[@]}" "${extra_args[@]}") > "$log1" 2>&1
  local rc1=$?
  spike_event "[$backend] phase 1 rc=$rc1 ($((SECONDS - t_start))s)"
  if [ "$rc1" -ne 0 ]; then
    tail -30 "$log1" | cut -c1-300
    return 1
  fi

  if [ ! -d "$ckpt_dir" ]; then
    spike_event "[$backend] phase 1 exited 0 but $ckpt_dir was not created"
    return 2
  fi

  spike_event "[$backend] phase 2: resume from $ckpt_dir to step 5"
  local t_res=$SECONDS
  (cd "$OI_DIR" && timeout 1800 "$OI_PY" "$script" \
    --exp_name "spike-oi-${backend}-resume-${SLURM_JOB_ID:-m}" \
    --total_episodes 80 \
    "${common_args[@]}" "${extra_args[@]}") > "$log2" 2>&1
  local rc2=$?
  spike_event "[$backend] phase 2 (resume) rc=$rc2 ($((SECONDS - t_res))s)"
  if [ "$rc2" -ne 0 ]; then
    tail -30 "$log2" | cut -c1-300
    return 2
  fi
  rm -rf "$bdir"
  return 0
}

for backend in $OI_BACKENDS; do
  run_oi_backend "$backend"
  brc=$?
  "$OI_PY" - "$RESULTS_JSON" "$backend" "$brc" "$OI_SHA" "$SYNC_GROUP" <<'PY'
import json, sys
p, b, rc, sha, grp = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
d = json.loads(open(p).read())
d["oi_commit"] = sha
d["cuda_group"] = grp
d.setdefault("backends", {})[b] = {
    "rc": rc,
    "train_ok": rc in (0, 2),
    "resume_ok": rc == 0,
}
open(p, "w").write(json.dumps(d, indent=1))
PY
  if [ "$brc" -eq 0 ]; then
    PASSED_BACKEND=$backend
    LAST_TRAIN_OK=1
    LAST_RESUME_OK=1
    [ "$STOP_ON_PASS" = 1 ] && break
  elif [ "$brc" -eq 2 ] && [ -z "$PASSED_BACKEND" ]; then
    LAST_TRAIN_OK=1
  fi
done

WALL_S=$((SECONDS - T0))
stop_gpu_monitor
cp "$GPU_CSV" "$OUT_HOME/gpu-node0.csv" 2>/dev/null || true
touch "$RDV/done"
# Give Node 1 a brief window to copy gpu-node1.csv.
sleep 8

OI_LOG=""
[ -n "$PASSED_BACKEND" ] && OI_LOG="$OUT_HOME/${PASSED_BACKEND}-run1.log"
NODE0_HOSTS=$(cat "$RDV/node0_host" 2>/dev/null || echo "$NODE_IP")
NODE1_HOSTS=$(cat "$RDV/node1_host" 2>/dev/null || true)
LEARNER_GPUS=""
SYNC_S=""
if [ -n "$OI_LOG" ] && [ -f "$OI_LOG" ]; then
  # shellcheck disable=SC2086
  LEARNER_GPUS=$(PYTHONPATH="$SRC/src" "$OI_PY" -m mas_deepr_eden.grpo.spike_utils \
    detect-learner-gpus --log "$OI_LOG" \
    --node0-hosts $NODE0_HOSTS --node1-hosts $NODE1_HOSTS \
    --ngpus-per-node "$NGPUS_PER_NODE" 2>/dev/null || true)
  SYNC_S=$(PYTHONPATH="$SRC/src" "$OI_PY" -m mas_deepr_eden.grpo.spike_utils \
    parse-sync-seconds --log "$OI_LOG" 2>/dev/null || true)
fi

SUM_ARGS=(
  --engine open-instruct
  --model "$MODEL"
  --mode "${PASSED_BACKEND:-failed}"
  --sync-status "$([ "$LAST_TRAIN_OK" = 1 ] && echo UNVERIFIED || echo FAILED)"
  --wall-seconds "$WALL_S"
  --node0-gpu-csv "$OUT_HOME/gpu-node0.csv"
  --node1-gpu-csv "$OUT_HOME/gpu-node1.csv"
  --learner-node node1
  --extra-json "$RESULTS_JSON"
  --wandb-project "$WANDB_PROJECT"
  --wandb-name "spike-open-instruct-${PASSED_BACKEND:-failed}-${SLURM_JOB_ID:-m}"
  --wandb-group "spike-oi-${SLURM_JOB_ID:-manual}"
  --out "$OUT_HOME/summary.json"
)
[ -n "$LEARNER_GPUS" ] && SUM_ARGS+=(--learner-gpus "$LEARNER_GPUS")
[ -n "$SYNC_S" ] && SUM_ARGS+=(--sync-seconds "$SYNC_S")
[ "$LAST_TRAIN_OK" = 1 ] && SUM_ARGS+=(--train-ok)
[ "$LAST_RESUME_OK" = 1 ] && SUM_ARGS+=(--resume-ok)

echo "=== SPIKE OPEN-INSTRUCT SUMMARY ==="
PYTHONPATH="$SRC/src" "$OI_PY" -m mas_deepr_eden.grpo.spike_utils write-summary "${SUM_ARGS[@]}" || true

if spike_gate_a_passed "$OI_PY" "$OUT_HOME/summary.json"; then
  touch "$OUT_HOME/DONE"
  spike_event "PASS ($PASSED_BACKEND) -> $OUT_HOME/DONE"
  spike_hf_backup "$OI_PY" "$OUT_HOME" "grpo/spikes/open-instruct"
  exit 0
fi
spike_event "FAIL: Gate A did not pass (backend=${PASSED_BACKEND:-failed}; see summary.json)"
spike_hf_backup "$OI_PY" "$OUT_HOME" "grpo/spikes/open-instruct"
exit 1
