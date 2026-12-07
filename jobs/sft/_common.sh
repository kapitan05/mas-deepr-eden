# Sourced by jobs/sft/*.sbatch. Node-local scratch + shared helpers.
export PATH=$HOME/.local/bin:$PATH
export REPO=$HOME/mas-deepr-eden
export LOCAL=/tmp/$USER-${SLURM_JOB_ID:-manual}
mkdir -p "$LOCAL" "$REPO/logs" "$REPO/runs"
export UV_CACHE_DIR=$LOCAL/uv-cache      # many small files -> node-local disk
export HF_HOME=$HOME/hf                  # weights persist on Lustre
# Secrets (WANDB_API_KEY, HF_TOKEN, ...) come from $REPO/.env, chmod 600.
if [ -f "$REPO/.env" ]; then set -a; . "$REPO/.env"; set +a; fi
# vLLM version is NOT pinned yet: set after the smoke job reports one.
export VLLM_SPEC=${VLLM_SPEC:-vllm}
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
