# Sourced by jobs/sft/*.sbatch. Node-local scratch + shared helpers.
export PATH=/usr/local/slurm/current/bin:$HOME/.local/bin:$PATH
export REPO=$HOME/mas-deepr-eden
# Inside a board worker every task has its own scratch (TASK_LOCAL, set only by
# src/mas_deepr_eden/queue/worker.py): two tasks of one job must not share it.
export LOCAL=${TASK_LOCAL:-/tmp/$USER-${SLURM_JOB_ID:-manual}}
mkdir -p "$LOCAL" "$REPO/logs" "$REPO/runs"
# Node-local (many small files), shared by jobs on the node: a fresh cache per
# job meant 1.7 GB again each time, 1.5+ h on a slow network day (2065898).
export UV_CACHE_DIR=${UV_CACHE_DIR:-/tmp/$USER-uv-cache}
if [ ! -d "$UV_CACHE_DIR" ]; then  # first job here: start from the fullest old cache
  OLD_CACHE=$(du -s /tmp/"$USER"-*/uv-cache 2>/dev/null | sort -n | tail -1 | cut -f2)
  [ -n "$OLD_CACHE" ] && echo "uv cache seeded from $OLD_CACHE" \
    && cp -al "$OLD_CACHE" "$UV_CACHE_DIR.$$" && mv -T "$UV_CACHE_DIR.$$" "$UV_CACHE_DIR"
fi
export HF_HOME=$HOME/hf                  # weights persist on Lustre
# datasets' arrow caches + .filelock files stay node-local: on Lustre they hung
# load_dataset on a dead OST and eat the 200k-file quota (LF re-tokenizes each
# run anyway: overwrite_cache). Explicit, so it ignores later HF_HOME changes.
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$LOCAL/hf-datasets}
export WANDB_DIR=$REPO/runs/wandb; mkdir -p "$WANDB_DIR"   # W&B local files (gitignored runs/)
export PLAYWRIGHT_BROWSERS_PATH=$HOME/pw-browsers   # crawl4ai Chromium (fetch_page)
export LD_LIBRARY_PATH=$HOME/chromium-libs/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}   # Chromium libs (no root)
# Secrets (WANDB_API_KEY, HF_TOKEN, ...) come from $REPO/.env, chmod 600.
if [ -f "$REPO/.env" ]; then set -a; . "$REPO/.env"; set +a; fi
# Smoke 2025-11-17: vllm 0.34.0 + torch 2.14 imports on sm_120 ONLY with
# pyopenssl>=25.1 (else AttributeError: module lib has no attribute GEN_EMAIL).
export VLLM_SPEC=${VLLM_SPEC:-vllm==0.34.0}
export VLLM_EXTRA=${VLLM_EXTRA:-pyopenssl>=25.1}
# Since ~2026-12-13 the resolved env includes flashinfer 0.7.3 without
# precompiled kernels; vLLM then JIT-builds its sampler and nvcc fails
# (CUDA header mismatch) -> engine dies (probes 2064129/2064130/2064458).
# The Dec-3 runs had FlashInfer disabled and used the PyTorch sampler.
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
free_port() { python3 -c 'import socket;s=socket.socket();s.bind(("",0));print(s.getsockname()[1])'; }
wait_http() {  # wait_http URL PID TIMEOUT_S
  for _ in $(seq 1 $(( $3 / 10 ))); do
    kill -0 "$2" 2>/dev/null || return 1
    curl -sf "$1" >/dev/null && return 0
    sleep 10
  done
  return 1
}
cleanup_pids() {  # cleanup_pids PID...: TERM them, wait for THESE only. A bare
  # `wait` also waits for every other background job (mirror/backup loops, MCP
  # server): generation 2070934 hung after its raw export, GPUs idle (2026-12-26).
  # `|| true`: under set -e a dead pid (kill rc 1) or a TERM exit (wait rc 143)
  # must not abort the caller.
  local p
  for p in "$@"; do kill "$p" 2>/dev/null || true; done
  for p in "$@"; do wait "$p" 2>/dev/null || true; done
  return 0
}
# Per-job settings read at job START: Slurm froze the job script at
# submission, so this is how a queued job gets new settings without being
# resubmitted (which would reset its queue age). runs/overrides/<job id>.env
# holds plain `export VAR=value` lines (last in this file: it can use the
# helpers above); printed into the job log, so no secrets (Eden files are
# public; secrets stay in .env).
# Not inside board tasks (TASK_ID, set by queue/worker.py) or an adopted worker
# (WK_ADOPTED): they share the job id, and an adopt override would make them
# re-enter a worker (2075930). Task settings come from the task spec instead.
if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${TASK_ID:-}" ] && [ -z "${WK_ADOPTED:-}" ] \
  && [ -f "$REPO/runs/overrides/$SLURM_JOB_ID.env" ]; then
  echo "overrides from runs/overrides/$SLURM_JOB_ID.env:"
  sed 's/^/  | /' "$REPO/runs/overrides/$SLURM_JOB_ID.env"
  . "$REPO/runs/overrides/$SLURM_JOB_ID.env"
fi
