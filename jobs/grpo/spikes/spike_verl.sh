#!/bin/bash
# Milestone 2.5 — GRPO Engine Spike 3: verl-project/verl HEAD + Ray.
#
# Supports BOTH cluster shapes automatically:
#   - W4 (TASK_NNODES=2, 4 GPUs): tests V1 disaggregated separate_async
#     (Node 0 = 2 rollout GPUs, Node 1 = 2 FSDP2 learner GPUs), falling back to
#     2-node colocated sync if separate_async fails.
#   - W2 (TASK_NNODES=1, 2 GPUs): tests 1-node colocated HybridEngine
#     (our queue-starvation backup if W4 slots wait >48 h!).
#
# Uses veRL's universal uv.lock (`--extra vllm --extra fsdp`, which pins the
# Eden-compatible torch==2.14.0 + vllm==0.35.0 + prebuilt flash-attn==2.8.3 +
# cupy-cuda13x==14.0.1 ABI world). Auto-detects flash_attn availability for
# use_remove_padding, connects via RAY_ADDRESS env (never non-struct Hydra key),
# proves 3-step train + step-2 checkpoint resume to 5, logs to W&B, and backs
# up to private HF dataset.
set -uo pipefail

VERL_MODE=${VERL_MODE:-auto}   # auto | w4 | w2
NNODES_HINT=${TASK_NNODES:-${SLURM_JOB_NUM_NODES:-1}}
if [ "$VERL_MODE" = "w2" ] || { [ "$VERL_MODE" = "auto" ] && [ "$NNODES_HINT" -lt 2 ]; }; then
  SPIKE_NAME=verl-w2
  RUN_SHAPE=w2
else
  SPIKE_NAME=verl
  RUN_SHAPE=w4
fi

SRC=${SRC:-${CODE:-$HOME/mas-deepr-eden}}
. "$SRC/jobs/grpo/spikes/_spike_common.sh"

trap 'spike_cleanup' EXIT

MODEL=${MODEL:-Qwen/Qwen3-8B}
VERL_REPO=${VERL_REPO:-https://github.com/verl-project/verl.git}
VERL_REF=${VERL_REF:-main}
PROMPT_TOKENS=${PROMPT_TOKENS:-10240}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-12288}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-4096}
PPO_MAX_TOKEN_LEN=${PPO_MAX_TOKEN_LEN:-16384}
N_SAMPLES=${N_SAMPLES:-64}
CPUS_PER_NODE=${SLURM_CPUS_ON_NODE:-32}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-2}

GPU_CSV="$LOCAL/logs/gpu-node${NODE_RANK}.csv"
start_gpu_monitor "$GPU_CSV"
spike_event "start shape=$RUN_SHAPE model=$MODEL ref=$VERL_REF"

# -- 1. Clone & install veRL into identical node-local path on BOTH nodes
VERL_DIR=$SPIKE_ENGINE_DIR/verl
rm -rf "$VERL_DIR"
git clone --depth 1 --branch "$VERL_REF" "$VERL_REPO" "$VERL_DIR" \
  || { git clone -q "$VERL_REPO" "$VERL_DIR" && git -C "$VERL_DIR" checkout -q "$VERL_REF"; } \
  || { spike_event "git clone verl failed"; touch "$RDV/fail"; exit 1; }
VERL_SHA=$(git -C "$VERL_DIR" rev-parse --short HEAD)
say "verl commit=$VERL_SHA"

export UV_PROJECT_ENVIRONMENT=$VERL_DIR/.venv
if ! (cd "$VERL_DIR" && uv sync --frozen --extra vllm --extra fsdp); then
  say "uv sync --frozen failed -> retrying without --frozen"
  (cd "$VERL_DIR" && uv sync --extra vllm --extra fsdp) \
    || { spike_event "verl install failed"; touch "$RDV/fail"; exit 1; }
fi
uv pip install -q --python "$UV_PROJECT_ENVIRONMENT/bin/python" \
  "pyopenssl>=25.1" "tenacity>=9.0" || true

VERL_PY=$UV_PROJECT_ENVIRONMENT/bin/python
VERL_RAY=$UV_PROJECT_ENVIRONMENT/bin/ray

# Auto-detect flash_attn on sm_120 so use_remove_padding never crashes silently.
FA2_OK=0
"$VERL_PY" -c "
import torch, vllm, ray, transformers, verl
print('versions:', 'torch', torch.__version__, 'cuda', torch.version.cuda,
      'vllm', vllm.__version__, 'ray', ray.__version__,
      'transformers', transformers.__version__)
" || { spike_event "verl core imports failed"; touch "$RDV/fail"; exit 1; }
if "$VERL_PY" -c "import flash_attn" >/dev/null 2>&1; then
  FA2_OK=1
  say "flash_attn available -> use_remove_padding=True"
else
  say "flash_attn unavailable -> use_remove_padding=False"
fi
REMOVE_PADDING=${REMOVE_PADDING:-$([ "$FA2_OK" = 1 ] && echo True || echo False)}

# -- 2. Start Ray cluster (2-node for W4, 1-node for W2)
if [ "$RUN_SHAPE" = "w4" ] && [ "$NODE_RANK" != 0 ]; then
  start_ray_worker_and_wait "$VERL_RAY" "$NGPUS_PER_NODE" "$CPUS_PER_NODE"
  rc=$?
  stop_gpu_monitor
  cp "$GPU_CSV" "$OUT_HOME/gpu-node1.csv" 2>/dev/null || true
  exit "$rc"
fi

start_ray_head "$VERL_RAY" "$NGPUS_PER_NODE" "$CPUS_PER_NODE" \
  || { spike_event "Ray head failed"; touch "$RDV/fail"; exit 1; }
EXP_GPUS=$([ "$RUN_SHAPE" = "w4" ] && echo $((NNODES * NGPUS_PER_NODE)) || echo "$NGPUS_PER_NODE")
wait_ray_cluster "$VERL_PY" "$EXP_GPUS" 900 \
  || { spike_event "Ray cluster did not reach ${EXP_GPUS} GPUs"; touch "$RDV/fail"; exit 1; }

# -- 3. Generate synthetic long-context parquet dataset ($RDV/data)
DATA_DIR=$RDV/data
mkdir -p "$DATA_DIR"
PYTHONPATH="$SRC/src" "$VERL_PY" -m mas_deepr_eden.grpo.spike_utils gen-dataset \
  --format verl --n-samples "$N_SAMPLES" --target-prompt-tokens "$PROMPT_TOKENS" \
  --seed 0 --out "$DATA_DIR/train.parquet" || { touch "$RDV/fail"; exit 1; }
PYTHONPATH="$SRC/src" "$VERL_PY" -m mas_deepr_eden.grpo.spike_utils gen-dataset \
  --format verl --n-samples 8 --target-prompt-tokens "$PROMPT_TOKENS" \
  --seed 1 --out "$DATA_DIR/val.parquet" || { touch "$RDV/fail"; exit 1; }

# -- 4. Run veRL modes (train 3 steps w/ save_freq=2, then resume to step 5)
if [ "$RUN_SHAPE" = "w4" ]; then
  VERL_MODES=${VERL_MODES:-"separate_async colocate_w4"}
else
  VERL_MODES=${VERL_MODES:-"colocate_w2"}
fi
STOP_ON_PASS=${STOP_ON_PASS:-1}
RESULTS_JSON=$LOCAL/logs/verl_modes.json
echo "{}" > "$RESULTS_JSON"
PASSED_MODE=""
LAST_TRAIN_OK=0
LAST_RESUME_OK=0
T0=$SECONDS

if spike_wandb_enabled; then
  VERL_LOGGER='["console","wandb"]'
else
  VERL_LOGGER='["console"]'
fi

run_verl_mode() {
  local mode=$1
  local ckpt_dir=$SPIKE_TMP_CKPT/$mode
  rm -rf "$ckpt_dir"
  mkdir -p "$ckpt_dir"

  # Note: ray.init() reads RAY_ADDRESS from env automatically; do NOT pass
  # ray_kwargs.ray_init.address (not in verl's strict Hydra struct!).
  local common_args=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="$DATA_DIR/train.parquet"
    data.val_files="$DATA_DIR/val.parquet"
    data.train_batch_size=8
    data.max_prompt_length="$MAX_PROMPT_LEN"
    data.max_response_length="$MAX_RESPONSE_LEN"
    data.filter_overlong_prompts=True
    data.truncation=left
    actor_rollout_ref.model.path="$MODEL"
    actor_rollout_ref.model.use_remove_padding="$REMOVE_PADDING"
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.ppo_mini_batch_size=8
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$PPO_MAX_TOKEN_LEN"
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.gpu_memory_utilization=0.75
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$PPO_MAX_TOKEN_LEN"
    actor_rollout_ref.rollout.n=4
    trainer.critic_warmup=0
    "trainer.logger=$VERL_LOGGER"
    trainer.project_name="$WANDB_PROJECT"
    trainer.experiment_name="spike-verl-${mode}-${SLURM_JOB_ID:-m}"
    trainer.val_before_train=False
    trainer.test_freq=-1
    trainer.save_freq=2
    trainer.default_local_dir="$ckpt_dir"
    trainer.n_gpus_per_node="$NGPUS_PER_NODE"
    ray_kwargs.ray_init.runtime_env.py_executable=null
  )

  local mode_args=()
  if [ "$mode" = "separate_async" ]; then
    mode_args=(
      trainer.v1.trainer_mode=separate_async
      trainer.nnodes=1
      actor_rollout_ref.rollout.nnodes=1
      actor_rollout_ref.rollout.n_gpus_per_node="$NGPUS_PER_NODE"
      actor_rollout_ref.rollout.checkpoint_engine.backend=nccl
      trainer.v1.separate_async.parameter_sync_step=1
      trainer.v1.separate_async.max_outstanding_batches=2
    )
  elif [ "$mode" = "colocate_w4" ]; then
    mode_args=(
      trainer.v1.trainer_mode=sync
      trainer.nnodes=2
      actor_rollout_ref.rollout.nnodes=0
    )
  elif [ "$mode" = "colocate_w2" ]; then
    mode_args=(
      trainer.v1.trainer_mode=sync
      trainer.nnodes=1
      actor_rollout_ref.rollout.nnodes=0
    )
  else
    say "unknown verl mode: $mode"
    return 1
  fi

  local log1="$OUT_HOME/${mode}-run1.log"
  local log2="$OUT_HOME/${mode}-resume.log"
  spike_event "[$mode] phase 1: 3-step train + checkpoint at step 2"
  local t_s=$SECONDS
  (cd "$VERL_DIR" && timeout 2400 "$VERL_PY" -m verl.trainer.main_ppo \
    "${common_args[@]}" "${mode_args[@]}" \
    trainer.total_training_steps=3 trainer.resume_mode=disable) > "$log1" 2>&1
  local rc1=$?
  spike_event "[$mode] phase 1 rc=$rc1 ($((SECONDS - t_s))s)"
  if [ "$rc1" -ne 0 ]; then
    tail -30 "$log1" | cut -c1-300
    return 1
  fi

  spike_event "[$mode] phase 2: resume from $ckpt_dir to step 5"
  local t_r=$SECONDS
  (cd "$VERL_DIR" && timeout 1800 "$VERL_PY" -m verl.trainer.main_ppo \
    "${common_args[@]}" "${mode_args[@]}" \
    trainer.total_training_steps=5 trainer.resume_mode=auto) > "$log2" 2>&1
  local rc2=$?
  spike_event "[$mode] phase 2 (resume) rc=$rc2 ($((SECONDS - t_r))s)"
  if [ "$rc2" -ne 0 ]; then
    tail -30 "$log2" | cut -c1-300
    return 2
  fi
  rm -rf "$ckpt_dir"
  return 0
}

for mode in $VERL_MODES; do
  run_verl_mode "$mode"
  mrc=$?
  "$VERL_PY" - "$RESULTS_JSON" "$mode" "$mrc" "$VERL_SHA" "$REMOVE_PADDING" <<'PY'
import json, sys
p, m, rc, sha, rp = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
d = json.loads(open(p).read())
d["verl_commit"] = sha
d["use_remove_padding"] = rp
d.setdefault("modes", {})[m] = {
    "rc": rc,
    "train_ok": rc in (0, 2),
    "resume_ok": rc == 0,
}
open(p, "w").write(json.dumps(d, indent=1))
PY
  if [ "$mrc" -eq 0 ]; then
    PASSED_MODE=$mode
    LAST_TRAIN_OK=1
    LAST_RESUME_OK=1
    [ "$STOP_ON_PASS" = 1 ] && break
  elif [ "$mrc" -eq 2 ] && [ -z "$PASSED_MODE" ]; then
    LAST_TRAIN_OK=1
  fi
done

WALL_S=$((SECONDS - T0))
stop_gpu_monitor
cp "$GPU_CSV" "$OUT_HOME/gpu-node0.csv" 2>/dev/null || true
touch "$RDV/done"
[ "$RUN_SHAPE" = "w4" ] && sleep 8

VERL_LOG=""
[ -n "$PASSED_MODE" ] && VERL_LOG="$OUT_HOME/${PASSED_MODE}-run1.log"
NODE0_HOSTS=$(cat "$RDV/node0_host" 2>/dev/null || echo "$NODE_IP")
NODE1_HOSTS=$(cat "$RDV/node1_host" 2>/dev/null || true)
LEARNER_GPUS=""
SYNC_S=""
if [ -n "$VERL_LOG" ] && [ -f "$VERL_LOG" ]; then
  if [ "$PASSED_MODE" = "separate_async" ]; then
    # shellcheck disable=SC2086
    LEARNER_GPUS=$(PYTHONPATH="$SRC/src" "$VERL_PY" -m mas_deepr_eden.grpo.spike_utils \
      detect-learner-gpus --log "$VERL_LOG" \
      --node0-hosts $NODE0_HOSTS --node1-hosts $NODE1_HOSTS \
      --ngpus-per-node "$NGPUS_PER_NODE" 2>/dev/null || true)
  fi
  SYNC_S=$(PYTHONPATH="$SRC/src" "$VERL_PY" -m mas_deepr_eden.grpo.spike_utils \
    parse-sync-seconds --log "$VERL_LOG" 2>/dev/null || true)
fi

if [ "$PASSED_MODE" = "colocate_w4" ]; then
  LEARNER_NODE=both
elif [ "$RUN_SHAPE" = "w4" ]; then
  LEARNER_NODE=node1
else
  LEARNER_NODE=node0
fi
SUM_ARGS=(
  --engine verl
  --model "$MODEL"
  --mode "${PASSED_MODE:-failed}"
  --sync-status "$([ "$LAST_TRAIN_OK" = 1 ] && echo UNVERIFIED || echo FAILED)"
  --wall-seconds "$WALL_S"
  --node0-gpu-csv "$OUT_HOME/gpu-node0.csv"
  --learner-node "$LEARNER_NODE"
  --extra-json "$RESULTS_JSON"
  --wandb-project "$WANDB_PROJECT"
  --wandb-name "spike-${SPIKE_NAME}-${PASSED_MODE:-failed}-${SLURM_JOB_ID:-m}"
  --wandb-group "spike-${SPIKE_NAME}-${SLURM_JOB_ID:-manual}"
  --out "$OUT_HOME/summary.json"
)
[ "$RUN_SHAPE" = "w4" ] && SUM_ARGS+=(--node1-gpu-csv "$OUT_HOME/gpu-node1.csv")
[ -n "$LEARNER_GPUS" ] && SUM_ARGS+=(--learner-gpus "$LEARNER_GPUS")
[ -n "$SYNC_S" ] && SUM_ARGS+=(--sync-seconds "$SYNC_S")
[ "$LAST_TRAIN_OK" = 1 ] && SUM_ARGS+=(--train-ok)
[ "$LAST_RESUME_OK" = 1 ] && SUM_ARGS+=(--resume-ok)

echo "=== SPIKE VERL SUMMARY ==="
PYTHONPATH="$SRC/src" "$VERL_PY" -m mas_deepr_eden.grpo.spike_utils write-summary "${SUM_ARGS[@]}" || true

if spike_gate_a_passed "$VERL_PY" "$OUT_HOME/summary.json"; then
  touch "$OUT_HOME/DONE"
  spike_event "PASS ($PASSED_MODE) -> $OUT_HOME/DONE"
  spike_hf_backup "$VERL_PY" "$OUT_HOME" "grpo/spikes/${SPIKE_NAME}"
  exit 0
fi
spike_event "FAIL: Gate A did not pass (mode=${PASSED_MODE:-failed}; see summary.json)"
spike_hf_backup "$VERL_PY" "$OUT_HOME" "grpo/spikes/${SPIKE_NAME}"
exit 1
