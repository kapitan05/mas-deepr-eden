#!/bin/bash
# Colocated teacher generation: the 2-GPU cap means teacher and training can't
# overlap, so one job does: teacher (Qwen3-235B AWQ over both GPUs) + MCP tool
# server + generate.py + filter.py (judge = gpt-oss-120b, served on this job's
# GPUs after the teacher stops; never the teacher). gpt-oss-120b as TEACHER is ruled out: 26.6% invented tool calls. Resumable: on SIGUSR1/TERM
# generate.py exits 3; submit again to continue (finished questions are skipped).
#   sbatch jobs/sft/generate.sbatch                                # full pool, raw only
#   FILTER=1 sbatch ... also judge + filter + filtered export
#   sbatch --time=02:00:00 jobs/sft/generate.sbatch runs/data/pilot500.jsonl
# Same OUT for both, so a good pilot counts towards the full run.
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:2
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 23:30:00
#SBATCH --signal=B:USR1@300
#SBATCH -J sft-generate
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
# 124 GB weights: over the home quota -> node-local disk.
if [ -z "${TEACHER:-}" ]; then
  TEACHER=QuantTrio/Qwen3-235B-A22B-Instruct-2507-AWQ
  TEACHER_HF_HOME=${TEACHER_HF_HOME:-/tmp/$USER-hf}; SERVE_TIMEOUT=${SERVE_TIMEOUT:-3600}
fi
TEACHER_FAMILY=${TEACHER_FAMILY:-qwen3}     # gpt-oss | qwen3
TOOL_PARSER=${TOOL_PARSER:-hermes}          # openai (gpt-oss) | hermes (Qwen3)
TP=${TP:-2}                                 # 1: one replica per GPU; 2: one TP=2 replica
MAX_LEN=${MAX_LEN:-32768}
VLLM_ARGS=${VLLM_ARGS:-}                    # extra vllm serve flags
# Judge for the filter, never the teacher. Default: gpt-oss-120b served here on
# one GPU after generation ($0). Hosted instead: JUDGE_URL + JUDGE_KEY_ENV (env
# var NAME) + prices in USD/1M tokens, e.g. Gemini:
#   JUDGE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
#   JUDGE_MODEL=gemini-3.8-flash JUDGE_KEY_ENV=GEMINI_API_KEY JUDGE_PRICES="0.75 3.75"
JUDGE_URL=${JUDGE_URL:-}
JUDGE_MODEL=${JUDGE_MODEL:-openai/gpt-oss-120b}; JUDGE_KEY_ENV=${JUDGE_KEY_ENV:-WANDB_API_KEY}
JUDGE_PRICES=${JUDGE_PRICES:-0 0}
# Weights too big for the 200G home quota go to node-local disk.
[ -n "${TEACHER_HF_HOME:-}" ] && export HF_HOME=$TEACHER_HF_HOME && mkdir -p "$HF_HOME"
PROMPTS=${1:-${PROMPTS:-runs/data/prompts_v2.jsonl}}
case "$PROMPTS" in /*) ;; *) PROMPTS=$REPO/$PROMPTS ;; esac   # jobs cd around
OUT=${OUT:-$REPO/runs/gen/v2}
EXCHANGES=${EXCHANGES:-$OUT/exchanges.jsonl}   # raw calls, for the trace checks
CFG=${CFG:-$REPO/sft/configs/generate.yaml}
# MCP script from the same mas-deepr commit the library is locked to.
LOCKED_REV=$(grep -m1 -o 'kapitan05/mas-deepr.git[^"]*#[0-9a-f]\{40\}' "$REPO/uv.lock" | sed 's/.*#//')
MAS_DEEPR_REV=${MAS_DEEPR_REV:-${LOCKED_REV:-main}}
mkdir -p "$OUT"
test -s "$PROMPTS" || { echo "missing $PROMPTS (run jobs/sft/prep_data.sbatch)"; exit 1; }
[ "$JUDGE_MODEL" != "$TEACHER" ] || { echo "judge = teacher ($TEACHER): set JUDGE_MODEL"; exit 1; }
[ -z "$JUDGE_URL" ] || [ -n "${!JUDGE_KEY_ENV:-}" ] || { echo "judge key $JUDGE_KEY_ENV not set"; exit 1; }

# -- project env (node-local venv) + mas-deepr checkout (for the MCP script)
export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
(cd "$REPO" && uv sync --frozen) || exit 1
[ -d "$HOME/mas-deepr" ] || git clone https://github.com/kapitan05/mas-deepr.git "$HOME/mas-deepr"
(cd "$HOME/mas-deepr" && git fetch -q && git checkout -q "$MAS_DEEPR_REV") || exit 1
echo "mas-deepr rev $MAS_DEEPR_REV"
# Test an unpushed mas-deepr: MAS_DEEPR_SRC=<dir>/src shadows the locked one.
if [ -n "${MAS_DEEPR_SRC:-}" ]; then
  test -d "$MAS_DEEPR_SRC/mas_deepr" || { echo "no mas_deepr in $MAS_DEEPR_SRC"; exit 1; }
  export PYTHONPATH=$MAS_DEEPR_SRC; echo "mas-deepr overlay $MAS_DEEPR_SRC"
fi
(cd "$REPO" && uv run python -c "from mas_deepr.config import Settings as S; s = S(); \
print('tool budget', s.max_tool_calls_total, 'fetch chars', s.fetch_max_chars)") \
  || { echo "mas-deepr too old: no max_tool_calls_total"; exit 1; }

attn() {  # attn 4b|gptoss -> "--attention-backend X" from the vllm-probe result
  local b=${ATTN_BACKEND:-$(cat "$REPO/runs/vllm_backend_$1" 2>/dev/null)}
  [ -n "$b" ] && [ "$b" != default ] && echo "--attention-backend $b"
}
PIDS=(); URLS=(); TEACHER_PIDS=()
trap 'cleanup_pids "${PIDS[@]}"' EXIT
# Hosted teacher (TEACHER_URL + TEACHER_KEY_ENV, e.g. Gemini): no vLLM, no GPU.
TEACHER_SET=()
if [ -n "${TEACHER_URL:-}" ]; then
  URLS=("$TEACHER_URL")
  TEACHER_SET=(--set teacher_self_hosted=false --set teacher_api_key_env="$TEACHER_KEY_ENV")
else
# FlashInfer JIT cache: node-local (home is near its 200k-file quota).
export FLASHINFER_WORKSPACE_BASE=$LOCAL
# Wait until both GPUs are empty (max 10 min) and log them. (The OOM
# warnings after "Using MarlinExperts" are benign -- also in good runs.)
for _ in $(seq 60); do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  [ "${USED:-0}" -lt 1000 ] && break
  echo "GPU busy (max used ${USED} MiB), waiting"; sleep 10
done
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
if [ "$TP" = 2 ]; then GPU_SETS=("0,1"); else GPU_SETS=(0 1); fi
[ "$TEACHER_FAMILY" = gpt-oss ] && ATTN=$(attn gptoss) || ATTN=""
for g in "${GPU_SETS[@]}"; do
  P=$(free_port)
  CUDA_VISIBLE_DEVICES=$g uv run --no-project --python 3.12 --with "$VLLM_SPEC" --with "$VLLM_EXTRA" \
    vllm serve "$TEACHER" --port "$P" --max-model-len "$MAX_LEN" \
    --gpu-memory-utilization 0.92 --tensor-parallel-size "$TP" \
    --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER" $ATTN $VLLM_ARGS \
    > "$REPO/logs/vllm-gen-$SLURM_JOB_ID-${g/,/}.log" 2>&1 &
  PIDS+=($!); TEACHER_PIDS+=($!); URLS+=("http://localhost:$P/v1")
  wait_http "http://localhost:$P/health" "${PIDS[-1]}" ${SERVE_TIMEOUT:-1500} \
    || { echo "teacher $g failed to start"; tail -40 "$REPO/logs/vllm-gen-$SLURM_JOB_ID-${g/,/}.log"; exit 1; }
done
fi  # self-hosted teacher
TEACHER_URLS=$(IFS=,; echo "${URLS[*]}")

# -- MCP tool server (wiki_paper scope needs no SearXNG; fetch_page needs
#    crawl4ai's Chromium: crawl4ai-setup. UNVERIFIED on Eden nodes).
MCP_PORT=$(free_port)
# SIGUSR2 -> all thread stacks into the MCP log (see the stall watchdog below).
MCP_LOG=$REPO/logs/mcp-$SLURM_JOB_ID.log
(cd "$HOME/mas-deepr" && exec uv run --project "$REPO" python -c "import faulthandler, \
runpy, signal, sys; faulthandler.register(signal.SIGUSR2, all_threads=True); \
sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" \
   scripts/run_mcp_server.py --transport http --host 127.0.0.1 --port "$MCP_PORT") \
   > "$MCP_LOG" 2>&1 &
PIDS+=($!)
sleep 20; kill -0 "${PIDS[-1]}" || { echo "MCP server died"; tail -30 "$MCP_LOG"; exit 1; }
# Stall watchdog: pilot 2 had the tool server silent for 16.6 min (all tools,
# cause unknown). If the log is silent 3 min, dump stacks once per stall.
( dumped=0; while sleep 60; do
    age=$(( $(date +%s) - $(stat -c %Y "$MCP_LOG") ))
    if [ "$age" -gt 180 ] && [ "$dumped" = 0 ]; then
      echo "MCP log silent ${age}s at $(date +%T): dumping stacks" | tee -a "$REPO/logs/mcp-stall-$SLURM_JOB_ID.log"
      pkill -USR2 -u "$USER" -f "run_mcp_server.py --transport http --host 127.0.0.1 --port $MCP_PORT"
      top -b -n1 -u "$USER" | head -25 >> "$REPO/logs/mcp-stall-$SLURM_JOB_ID.log"; dumped=1
    elif [ "$age" -le 180 ]; then dumped=0; fi
  done ) &
PIDS+=($!)

# -- observability: live W&B charts + Weave traces of a sample of questions
# (needs WANDB_API_KEY in .env; local JSONL telemetry is always complete)
export WANDB_PROJECT=${WANDB_PROJECT:-mas-deepr-eden} OBS_TRACE_SAMPLE=${OBS_TRACE_SAMPLE:-0.05}
summarize() { uv run python -m mas_deepr_eden.obs.summarize "$OUT" --wandb-project "$WANDB_PROJECT" \
  --name "${RUN_NAME:-gen}-$SLURM_JOB_ID" --job-type generate --prompts "$PROMPTS" \
  > "$OUT/summary.stdout" 2>&1 || echo "summary failed"; }

# -- generate (resumable); SIGUSR1 is forwarded by generate.py's handler
cd "$REPO"
uv run python -m mas_deepr_eden.sft.generate --config "$CFG" \
  --set prompts="$PROMPTS" --set out_dir="$OUT" \
  --set teacher_model="$TEACHER" --set teacher_base_urls="$TEACHER_URLS" \
  --set teacher_family="$TEACHER_FAMILY" ${EXCHANGES:+--set exchanges_path="$EXCHANGES"} \
  "${TEACHER_SET[@]}" \
  --set concurrency=${CONC:-24} --set mcp_server_url="http://127.0.0.1:$MCP_PORT/mcp" &
GPID=$!
trap 'kill -USR1 $GPID 2>/dev/null' USR1
wait $GPID; RC=$?
while [ $RC -eq 138 ] || [ $RC -eq 158 ]; do wait $GPID; RC=$?; done  # signal-interrupted wait

summarize
if [ $RC -eq 3 ]; then
  echo "interrupted with work left -> resubmit manually or via pre-submitted afterany chain"; exit 0
fi
[ $RC -eq 0 ] || { echo "generate rc=$RC"; exit $RC; }

# -- unfiltered dataset first (raw records stay untouched; filtering is extra)
uv run python -m mas_deepr_eden.sft.export_llamafactory --records "$OUT"/records-*.jsonl \
  --out-dir "${SFT_RAW_OUT:-${SFT_OUT:-$REPO/runs/data/sft}-raw}" --dataset-name mas_deepr_sft_raw \
  --max-tokens 16384 --val-fraction 0.05 || echo "raw export failed"
# FILTER=1: judge + filter + filtered export in this job. Default 0: raw only;
# filter later from the raw records (hosted judge on CPU, or local judge).
if [ "${FILTER:-0}" != 1 ]; then
  summarize; echo "generation + raw export done -> ${SFT_RAW_OUT:-${SFT_OUT:-$REPO/runs/data/sft}-raw}"
  exit 0
fi
# -- judge: hosted, or gpt-oss-120b on GPU 0 once the teacher is gone
read -r JIN JOUT <<< "$JUDGE_PRICES"
JUDGE_SET=(--set judge_model="$JUDGE_MODEL" --set judge_input_price_per_mtok="$JIN"
           --set judge_output_price_per_mtok="$JOUT")
if [ -n "$JUDGE_URL" ]; then
  JUDGE_SET+=(--set judge_base_url="$JUDGE_URL" --set judge_self_hosted=false
              --set judge_api_key_env="$JUDGE_KEY_ENV")
else
  cleanup_pids "${TEACHER_PIDS[@]}"; sleep 20
  P=$(free_port)
  CUDA_VISIBLE_DEVICES=0 uv run --no-project --python 3.12 --with "$VLLM_SPEC" --with "$VLLM_EXTRA" \
    vllm serve "$JUDGE_MODEL" --port "$P" --max-model-len 65536 \
    --gpu-memory-utilization 0.92 $(attn gptoss) \
    > "$REPO/logs/vllm-judge-$SLURM_JOB_ID.log" 2>&1 &
  PIDS+=($!)
  wait_http "http://localhost:$P/health" "${PIDS[-1]}" ${SERVE_TIMEOUT:-1500} \
    || { echo "judge failed to start"; tail -40 "$REPO/logs/vllm-judge-$SLURM_JOB_ID.log"; exit 1; }
  JUDGE_SET+=(--set judge_base_url="http://localhost:$P/v1" --set judge_self_hosted=true
              --set judge_concurrency=32)
fi
uv run python -m mas_deepr_eden.sft.filter --config "$REPO/sft/configs/filter.yaml" \
  --set records="[$OUT]" --set prompts="$PROMPTS" --set out="$OUT/filtered.jsonl" \
  "${JUDGE_SET[@]}" || exit 1
uv run python -m mas_deepr_eden.sft.export_llamafactory --records "$OUT/filtered.jsonl" \
  --out-dir "${SFT_OUT:-$REPO/runs/data/sft}" --max-tokens 16384 --val-fraction 0.05 || exit 1
summarize  # again: now includes judge calls and filter stats
echo "generation + filter + export done -> ${SFT_OUT:-$REPO/runs/data/sft}"
