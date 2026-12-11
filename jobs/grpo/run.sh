#!/bin/bash
# Real multi-agent GRPO smoke. Node A = vLLM x2 (policy), node B = learner
# (FSDP2, 2 GPUs) + mas-deepr MCP tool server (real tools, S2 key from .env).
# Launch with jobs/grpo/submit.sh (2 nodes, one task each).
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
MODEL=${MODEL:-Qwen/Qwen3-4B-Instruct-2507}
STEPS=${STEPS:-4}
MAX_LEN=${MAX_LEN:-24576}
ROLE=$([ "${SLURM_NODEID}" = 0 ] && echo A || echo B)
RDV=$REPO/runs/rdv/grpo-$SLURM_JOB_ID; mkdir -p "$RDV"
RES=$REPO/runs/grpo/$SLURM_JOB_ID; mkdir -p "$RES"
LOG=$REPO/logs/grpo-$SLURM_JOB_ID
IP=$(ip -4 -o addr show eno16905np1 | awk '{print $4}' | cut -d/ -f1)
export VLLM_HOST_IP=$IP
export NCCL_SOCKET_IFNAME=eno16905np1 GLOO_SOCKET_IFNAME=eno16905np1
export NCCL_SOCKET_FAMILY=AF_INET NCCL_IB_DISABLE=1 NCCL_DEBUG=WARN
say() { echo "[$(date +%T) $ROLE $(hostname)] $*"; }
wait_file() {
  for _ in $(seq 1 $(($2 / 5))); do
    [ -e "$1" ] && return 0; [ -e "$RDV/fail" ] && return 1; sleep 5
  done; return 1
}
PIDS=(); trap 'cleanup_pids "${PIDS[@]}"' EXIT

say "install"
export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
(cd "$REPO" && uv sync --frozen -q) || { touch "$RDV/fail"; exit 1; }
. "$LOCAL/venv/bin/activate"
uv pip install -q "$VLLM_SPEC" "$VLLM_EXTRA" trl==1.18.2 accelerate "transformers[kernels]" \
  || { touch "$RDV/fail"; exit 1; }
uv pip list 2>/dev/null | grep -iE "^(torch|vllm|trl|transformers|mas-deepr|agent-framework-core) " \
  | tr -s ' ' | tr '\n' ';'; echo

if [ "$ROLE" = A ]; then
  P=$(free_port)
  CUDA_VISIBLE_DEVICES=0,1 VLLM_SERVER_DEV_MODE=1 vllm serve "$MODEL" --host 0.0.0.0 --port "$P" \
    --data-parallel-size 2 --enable-scale-out --weight-transfer-config '{"backend":"nccl"}' \
    --logprobs-mode processed_logprobs --max-logprobs -1 --max-model-len "$MAX_LEN" \
    --gpu-memory-utilization 0.85 > "$LOG-vllm.log" 2>&1 &
  PIDS+=($!)
  wait_http "http://localhost:$P/health" "${PIDS[-1]}" 1200 \
    || { say "vllm failed"; tail -30 "$LOG-vllm.log"; touch "$RDV/fail"; exit 1; }
  echo "http://$IP:$P" > "$RDV/url.tmp" && mv "$RDV/url.tmp" "$RDV/url"
  say "vllm up"
  wait_file "$RDV/done" 6600
  grep -E "ERROR" "$LOG-vllm.log" | cut -c1-300 | head -5
  say "end"; rm -rf "$LOCAL"; exit 0
fi

# -- node B: MCP tool server (same mas-deepr commit as the lock) + learner
REV=$(grep -m1 -o 'kapitan05/mas-deepr.git[^"]*#[0-9a-f]\{40\}' "$REPO/uv.lock" | sed 's/.*#//')
(cd "$HOME/mas-deepr" && git fetch -q && git checkout -q "$REV") || { touch "$RDV/fail"; exit 1; }
MCP_PORT=$(free_port)
python "$HOME/mas-deepr/scripts/run_mcp_server.py" --transport http --host 127.0.0.1 \
  --port "$MCP_PORT" > "$LOG-mcp.log" 2>&1 &
PIDS+=($!)
sleep 20; kill -0 "${PIDS[-1]}" || { say "MCP died"; tail -20 "$LOG-mcp.log"; touch "$RDV/fail"; exit 1; }
export MAS_MCP_SERVER_URL="http://127.0.0.1:$MCP_PORT/mcp" MAS_MCP_TRANSPORT=http
# wiki_paper scope; semantic_scholar_search falls back to OpenAlex when S2 429s
export MAS_MCP_ENABLED_TOOLS=${MAS_MCP_ENABLED_TOOLS:-wikipedia_search,fetch_page,semantic_scholar_search,pubmed_search}
export MAS_CONTEXT_WINDOW_TOKENS=$MAX_LEN

wait_file "$RDV/url" 1500 || { say "no vllm url"; exit 1; }
export MODEL STEPS N_LEARN=2 VLLM_URL=$(cat "$RDV/url") OUT=$LOCAL/out STATE=$RES
# RL pool, disjoint from the SFT pool (prep_data.sbatch builds both)
export PROMPTS=${PROMPTS:-$REPO/runs/data/rl_prompts.jsonl} LR=${LR:-1e-6} MEMORY=${MEMORY:-folding}
[ -s "$PROMPTS" ] || { say "missing $PROMPTS (run jobs/sft/prep_data.sbatch)"; touch "$RDV/fail"; exit 1; }
# observability: TRL metrics -> W&B, Weave traces of 2% of rollouts
export WANDB_PROJECT=${WANDB_PROJECT:-mas-deepr-eden} OBS_TRACE_SAMPLE=${OBS_TRACE_SAMPLE:-0.02}
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -l 5 > "$LOG-mem.csv" &
PIDS+=($!)
say "learner url=$VLLM_URL steps=$STEPS"
CUDA_VISIBLE_DEVICES=0,1 timeout 6000 accelerate launch --num_processes 2 --multi_gpu \
  --mixed_precision bf16 --main_process_port "$(free_port)" \
  "$REPO/jobs/grpo/mas_grpo.py" > "$LOG-learner.log" 2>&1
rc=$?
grep -E "^GRPO" "$LOG-learner.log" | cut -c1-600 | tail -60
[ $rc = 0 ] || { say "learner rc=$rc"; grep -vi warn "$LOG-learner.log" | tail -40 | cut -c1-300; }
say "peak MiB: $(awk -F', ' '{if ($2+0>m[$1]) m[$1]=$2+0} END {for (g in m) printf "gpu%s=%d ", g, m[g]}' "$LOG-mem.csv")"
grep -c "429" "$LOG-mcp.log" | xargs echo "mcp 429 lines:"
python -m mas_deepr_eden.obs.summarize "$RES" --wandb-project "$WANDB_PROJECT" \
  --name "grpo-$SLURM_JOB_ID-summary" --job-type grpo > "$RES/summary.stdout" 2>&1 \
  && say "summary -> $RES/summary.json" || say "summary failed"
touch "$RDV/done"; rm -rf "$LOCAL"
say "end rc=$rc"; exit $rc
