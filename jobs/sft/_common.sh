# Sourced by jobs/sft/*.sbatch. Node-local scratch + shared helpers.
export PATH=$HOME/.local/bin:$PATH
export REPO=$HOME/mas-deepr-eden
export LOCAL=/tmp/$USER-${SLURM_JOB_ID:-manual}
mkdir -p "$LOCAL" "$REPO/logs" "$REPO/runs"
export UV_CACHE_DIR=$LOCAL/uv-cache      # many small files -> node-local disk
export HF_HOME=$HOME/hf                  # weights persist on Lustre
# Secrets (WANDB_API_KEY, HF_TOKEN, ...) come from $REPO/.env, chmod 600.
if [ -f "$REPO/.env" ]; then set -a; . "$REPO/.env"; set +a; fi
# Smoke 2025-11-17: vllm 0.34.0 + torch 2.14 imports on sm_120 ONLY with
# pyopenssl>=25.1 (else AttributeError: module lib has no attribute GEN_EMAIL).
export VLLM_SPEC=${VLLM_SPEC:-vllm==0.34.0}
export VLLM_EXTRA=${VLLM_EXTRA:-pyopenssl>=25.1}
free_port() { python3 -c 'import socket;s=socket.socket();s.bind(("",0));print(s.getsockname()[1])'; }
wait_http() {  # wait_http URL PID TIMEOUT_S
  for _ in $(seq 1 $(( $3 / 10 ))); do
    kill -0 "$2" 2>/dev/null || return 1
    curl -sf "$1" >/dev/null && return 0
    sleep 10
  done
  return 1
}
cleanup_pids() { for p in "$@"; do kill "$p" 2>/dev/null; done; wait 2>/dev/null; }
