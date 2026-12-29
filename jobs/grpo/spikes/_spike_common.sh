# Shared Eden W4/W2 helpers for GRPO engine spikes (Milestone 2.3-2.5).
# Sourced after setting SPIKE_NAME (e.g. open-instruct | trl | verl | verl-w2).
#
# Compatible with BOTH:
#   - Eden board worker W4/W2 (TASK_NODE_RANK, TASK_NNODES, MASTER_ADDR, TASK_LOCAL, CODE)
#   - Standalone srun -N2 (SLURM_NODEID, SLURM_JOB_NUM_NODES)

SRC=${SRC:-${CODE:-$HOME/mas-deepr-eden}}
. "$SRC/jobs/sft/_common.sh"

SPIKE_NAME=${SPIKE_NAME:?SPIKE_NAME must be set before sourcing _spike_common.sh}
NODE_RANK=${TASK_NODE_RANK:-${SLURM_NODEID:-0}}
NNODES=${TASK_NNODES:-${SLURM_JOB_NUM_NODES:-1}}
JOB_TAG=${SLURM_JOB_ID:-manual}-a${TASK_ATTEMPT:-1}

# Resolve cluster IPv4 on eno16905np1 (cross-node traffic is IPv4-only on Eden).
if [ -z "${NODE_IP:-}" ]; then
  NODE_IP=$(ip -4 -o addr show eno16905np1 2>/dev/null | awk '{print $4}' | cut -d/ -f1)
  NODE_IP=${NODE_IP:-$(hostname -I 2>/dev/null | awk '{print $1}')}
  NODE_IP=${NODE_IP:-127.0.0.1}
fi
export NODE_IP
export MASTER_ADDR=${MASTER_ADDR:-$NODE_IP}
export MASTER_PORT=${MASTER_PORT:-29500}
export RAY_PORT=${RAY_PORT:-$((MASTER_PORT + 100))}

# Eden networking + node-local caches + observability (never write heavy/socket files to Lustre).
export VLLM_HOST_IP=$NODE_IP
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eno16905np1}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-eno16905np1}
export TP_SOCKET_IFNAME=${TP_SOCKET_IFNAME:-eno16905np1}
export NCCL_SOCKET_FAMILY=AF_INET
export NCCL_IB_DISABLE=1
export NCCL_CUMEM_ENABLE=0
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
export HF_HOME=${SPIKE_HF_HOME:-/tmp/$USER-hf}
export FLASHINFER_WORKSPACE_BASE=$LOCAL
export TRITON_CACHE_DIR=$LOCAL/triton
export TORCH_EXTENSIONS_DIR=$LOCAL/torch-ext
export WANDB_PROJECT=${WANDB_PROJECT:-mas-deepr-eden}
export WANDB_DIR=$LOCAL/wandb
# Keep RAY_TMPDIR short (<30 chars) so AF_UNIX plasma socket paths never exceed 108 bytes.
export RAY_TMPDIR="/tmp/r-${SLURM_JOB_ID:-m}-${NODE_RANK}-$$"
# Identical node-local paths across both nodes (avoids 1-second TASK_LOCAL timestamp skew in Ray).
export SPIKE_ENGINE_DIR="/tmp/${USER}-eng-${SPIKE_NAME}-${JOB_TAG}"
export SPIKE_TMP_CKPT="/tmp/${USER}-sc-${SPIKE_NAME}-${JOB_TAG}"
mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$WANDB_DIR" \
  "$RAY_TMPDIR" "$SPIKE_ENGINE_DIR" "$SPIKE_TMP_CKPT"

# Shared rendezvous & persistent results on Lustre home (small JSON/CSV/logs only).
RDV=${RDV:-$REPO/runs/rdv/spike-${SPIKE_NAME}-${JOB_TAG}}
OUT_HOME=${OUT_HOME:-$REPO/runs/grpo/spikes/${SPIKE_NAME}}
mkdir -p "$RDV" "$OUT_HOME" "$LOCAL/logs"
printf '%s %s\n' "$NODE_IP" "$(hostname)" > "$RDV/node${NODE_RANK}_host"

say() { echo "[$(date +%T) ${SPIKE_NAME} r${NODE_RANK}/n${NNODES} $(hostname)] $*"; }

spike_gate_a_passed() {  # spike_gate_a_passed PYTHON_BIN SUMMARY_JSON -> 0 iff gate_a_pass is True
  local py_bin=$1 summary=$2
  [ -s "$summary" ] || return 1
  "$py_bin" - "$summary" <<'PY'
import json, sys
d = json.loads(open(sys.argv[1], encoding="utf-8").read())
sys.exit(0 if d.get("gate_a", {}).get("gate_a_pass") is True else 1)
PY
}

spike_event() {  # append timestamped milestone to persistent OUT_HOME/events.log
  say "$*"
  echo "$(date +%F' '%T) job=${SLURM_JOB_ID:-manual} r${NODE_RANK} $(hostname) $*" \
    >> "$OUT_HOME/events.log" 2>/dev/null || true
}

spike_wandb_enabled() {
  [ -n "${WANDB_API_KEY:-}" ] && [ "${OBS_WANDB:-1}" != 0 ]
}

spike_hf_backup() {  # spike_hf_backup PYTHON_BIN LOCAL_DIR PATH_IN_REPO (best effort)
  local py_bin=$1 dir=$2 repo_path=$3
  if [ -z "${HF_BACKUP_REPO:-}" ] || [ -z "${HF_TOKEN:-}" ]; then
    say "HF backup skipped (no HF_TOKEN/HF_BACKUP_REPO)"
    return 0
  fi
  [ -d "$dir" ] || return 0
  PYTHONPATH="$SRC/src${PYTHONPATH:+:$PYTHONPATH}" timeout -s KILL 600 \
    "$py_bin" -m mas_deepr_eden.sft.hf_backup \
      --dir "$dir" --repo "$HF_BACKUP_REPO" --path-in-repo "$repo_path" \
      --allow '*.json' '*.jsonl' '*.csv' '*.tsv' '*.log' '*.txt' '*.html' '*.yaml' '*DONE' \
    && say "HF backup ok -> ${HF_BACKUP_REPO}:${repo_path}" \
    || say "HF backup warning (non-fatal)"
}

rdv_put() {  # rdv_put FILE VALUE (atomic write)
  local dst=$1 val=$2
  mkdir -p "$(dirname "$dst")"
  printf '%s\n' "$val" > "${dst}.tmp.$$" && mv "${dst}.tmp.$$" "$dst"
}

rdv_wait() {  # rdv_wait FILE TIMEOUT_S -> 0 if exists, 1 on fail/timeout
  local target=$1 timeout=${2:-1200} i
  for i in $(seq 1 $((timeout / 5 + 1))); do
    [ -e "$target" ] && return 0
    [ -e "$RDV/fail" ] && return 1
    sleep 5
  done
  return 1
}

SPIKE_PIDS=()
SMI_PID=""
RAY_BIN_ACTIVE=""

start_gpu_monitor() {  # start_gpu_monitor CSV_PATH
  local csv=$1
  mkdir -p "$(dirname "$csv")"
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used \
    --format=csv,noheader -l 5 > "$csv" 2>/dev/null &
  SMI_PID=$!
}

stop_gpu_monitor() {
  if [ -n "${SMI_PID:-}" ]; then
    kill "$SMI_PID" 2>/dev/null || true
    wait "$SMI_PID" 2>/dev/null || true
    SMI_PID=""
  fi
}

spike_cleanup() {
  stop_gpu_monitor
  cleanup_pids "${SPIKE_PIDS[@]}"
  if [ -n "${RAY_BIN_ACTIVE:-}" ] && [ -x "$RAY_BIN_ACTIVE" ]; then
    "$RAY_BIN_ACTIVE" stop --force >/dev/null 2>&1 || true
  fi
  rm -rf "$RAY_TMPDIR" "$SPIKE_TMP_CKPT" "$SPIKE_ENGINE_DIR" 2>/dev/null || true
}

start_ray_head() {  # start_ray_head RAY_BIN NUM_GPUS NUM_CPUS
  local ray_bin=$1 ngpus=$2 ncpus=$3
  RAY_BIN_ACTIVE=$ray_bin
  "$ray_bin" stop --force >/dev/null 2>&1 || true
  say "starting Ray head at ${MASTER_ADDR}:${RAY_PORT} (gpus=${ngpus} cpus=${ncpus})"
  "$ray_bin" start --head \
    --node-ip-address="$MASTER_ADDR" \
    --port="$RAY_PORT" \
    --num-gpus="$ngpus" \
    --num-cpus="$ncpus" \
    --temp-dir="$RAY_TMPDIR" \
    --disable-usage-stats \
    --include-dashboard=false || return 1
  export RAY_ADDRESS="${MASTER_ADDR}:${RAY_PORT}"
  rdv_put "$RDV/ray_addr" "$RAY_ADDRESS"
  return 0
}

wait_ray_cluster() {  # wait_ray_cluster PYTHON_BIN EXPECTED_GPUS TIMEOUT_S
  local py_bin=$1 exp_gpus=$2 timeout=${3:-600}
  say "waiting for Ray cluster to report >= ${exp_gpus} GPUs (timeout ${timeout}s)"
  "$py_bin" - "$RAY_ADDRESS" "$exp_gpus" "$timeout" <<'PY'
import sys, time, ray
addr, exp_gpus, timeout = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
ray.init(address=addr, ignore_reinit_error=True)
t0 = time.time()
while time.time() - t0 < timeout:
    res = ray.cluster_resources()
    gpus = float(res.get("GPU", 0.0))
    cpus = float(res.get("CPU", 0.0))
    nodes = len([n for n in ray.nodes() if n.get("Alive")])
    print(f"ray_cluster nodes={nodes} gpus={gpus:g} cpus={cpus:g}", flush=True)
    if gpus >= exp_gpus:
        ray.shutdown()
        sys.exit(0)
    time.sleep(5)
ray.shutdown()
sys.exit(1)
PY
}

start_ray_worker_and_wait() {  # start_ray_worker_and_wait RAY_BIN NUM_GPUS NUM_CPUS
  local ray_bin=$1 ngpus=$2 ncpus=$3 addr
  RAY_BIN_ACTIVE=$ray_bin
  rdv_wait "$RDV/ray_addr" 1800 || { say "Ray head never came up"; return 1; }
  addr=$(cat "$RDV/ray_addr")
  "$ray_bin" stop --force >/dev/null 2>&1 || true
  say "joining Ray head at ${addr} from ${NODE_IP} (gpus=${ngpus} cpus=${ncpus})"
  "$ray_bin" start --address="$addr" \
    --node-ip-address="$NODE_IP" \
    --num-gpus="$ngpus" \
    --num-cpus="$ncpus" \
    --temp-dir="$RAY_TMPDIR" \
    --disable-usage-stats || return 1
  export RAY_ADDRESS="$addr"
  # Poll until head writes RDV/done or RDV/fail, or Ray head disappears.
  while true; do
    if [ -e "$RDV/done" ] || [ -e "$RDV/fail" ]; then
      say "head finished -> stopping Ray worker"
      "$ray_bin" stop --force >/dev/null 2>&1 || true
      return 0
    fi
    if ! "$ray_bin" status --address="$addr" >/dev/null 2>&1; then
      say "Ray head unreachable -> stopping Ray worker"
      "$ray_bin" stop --force >/dev/null 2>&1 || true
      return 0
    fi
    sleep 5
  done
}
