#!/bin/bash
# Milestone 2.1 — Base Qwen3-8B Thinking Probe (W1, ~1 h).
#
# Runs base Qwen/Qwen3-8B in thinking mode (--reasoning-parser qwen3) on a
# deterministic 50-question slice (25 FRAMES + 25 ResearchQA) through the full
# mas-deepr pipeline (Manager -> Browser* [folding] -> Synthesizer) with real
# MCP tools, then computes R1-Zero feasibility & context-window diagnostics:
#   - valid tool-call %, <think> presence & token p50/p90/max per role
#   - context p99/max vs 16k/20k/24k cutoffs
#   - Browser tool calls/q, FRAMES EM/F1, and R1-Zero feasibility verdict
#
# Worker-ready (W1):
#   TASK_PROFILE=qwen3-8b-think bash jobs/sft/probe_8b_think.sh
# Standalone:
#   MODEL_PROFILE=qwen3-8b-think bash jobs/sft/probe_8b_think.sh
set -uo pipefail

SRC=${SRC:-${CODE:-$HOME/mas-deepr-eden}}
. "$SRC/jobs/sft/_common.sh"
. "$SRC/jobs/sft/_profile.sh"

PROFILE=${MODEL_PROFILE:-${TASK_PROFILE:-qwen3-8b-think}}
load_profile_vars "$PROFILE" || exit 1

MODEL=${MODEL:-$PROFILE_MODEL_ID}
TOKENIZER=${TOKENIZER:-$PROFILE_TOKENIZER}
TOOL_PARSER=${TOOL_PARSER:-$PROFILE_TOOL_PARSER}
REASONING_PARSER=${REASONING_PARSER:-$PROFILE_REASONING_PARSER}
CHAT_TEMPLATE=${CHAT_TEMPLATE:-$PROFILE_CHAT_TEMPLATE}
MAX_LEN=${MAX_LEN:-$PROFILE_MAX_MODEL_LEN}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-$PROFILE_GPU_MEM_UTIL}
THINKING_BOOL=${THINKING_BOOL:-$PROFILE_THINKING_BOOL}
DISABLE_THINKING_BOOL=${DISABLE_THINKING_BOOL:-$PROFILE_DISABLE_THINKING_BOOL}
TEMPERATURE=${TEMPERATURE:-$PROFILE_TEMPERATURE}
TOP_P=${TOP_P:-$PROFILE_TOP_P}
CONC=${CONC:-16}
N_FRAMES=${N_FRAMES:-25}
N_RESEARCH_QA=${N_RESEARCH_QA:-25}
SEED=${SEED:-0}
GPU=${CUDA_VISIBLE_DEVICES:-0}

HOME_OUT=${OUT:-$REPO/runs/probes/8b-think}
case "$HOME_OUT" in /*) ;; *) HOME_OUT=$REPO/$HOME_OUT ;; esac
OUT=$LOCAL/out
LOGS=$LOCAL/logs
mkdir -p "$OUT" "$LOGS" "$HOME_OUT"

# Keep 16 GB weights & JIT caches node-local (never Lustre home quota).
export HF_HOME=${PROBE_HF_HOME:-/tmp/$USER-hf}
export FLASHINFER_WORKSPACE_BASE=$LOCAL
export WANDB_DIR=$LOCAL/wandb
export WANDB_PROJECT=${WANDB_PROJECT:-mas-deepr-eden}
export OBS_TRACE_SAMPLE=${OBS_TRACE_SAMPLE:-1.0}
mkdir -p "$HF_HOME" "$WANDB_DIR"

echo "probe_8b_think: profile=$PROFILE_NAME model=$MODEL gpu=$GPU thinking=$THINKING_BOOL out=$HOME_OUT"

# Seed node-local OUT from HOME_OUT so a resumed attempt keeps finished questions.
timeout 600 cp -a "$HOME_OUT"/. "$OUT"/ 2>/dev/null || true

. "$SRC/jobs/sft/_mas_env.sh"
PY=$UV_PROJECT_ENVIRONMENT/bin/python

mirror_out() {
  timeout -s KILL 300 rsync -a --exclude DONE "$OUT"/ "$HOME_OUT"/ \
    || echo "probe_8b_think: mirror warning (non-fatal)"
  timeout -s KILL 120 rsync -a "$LOGS"/ "$HOME_OUT/logs"/ 2>/dev/null || true
}

PIDS=()
SERVE_PID=""
cleanup() {
  cleanup_pids "${PIDS[@]}"
  mirror_out
}
trap cleanup EXIT

# -- 1. Build or reuse deterministic 50-Q probe slice (25 FRAMES + 25 ResearchQA)
PROMPTS=${PROMPTS:-$HOME_OUT/prompts50.jsonl}
case "$PROMPTS" in /*) ;; *) PROMPTS=$REPO/$PROMPTS ;; esac
if [ ! -s "$PROMPTS" ]; then
  if [ ! -s "$REPO/runs/data/eval/frames.jsonl" ] || [ ! -s "$REPO/runs/data/eval/research_qa.jsonl" ]; then
    echo "building eval sets (frames + research_qa)..."
    (cd "$REPO" && PYTHONPATH="$SRC/src" "$PY" -m mas_deepr_eden.sft.eval_ckpt build-sets \
      --config "$SRC/sft/configs/eval_ckpt.yaml") || echo "eval_ckpt build-sets fallback"
  fi
  "$PY" -m mas_deepr_eden.sft.probe_report slice \
    --frames "$REPO/runs/data/eval/frames.jsonl" \
    --research-qa "$REPO/runs/data/eval/research_qa.jsonl" \
    --fallback "$REPO/runs/data/probe50.jsonl" \
    --n-frames "$N_FRAMES" --n-research-qa "$N_RESEARCH_QA" --seed "$SEED" \
    --out "$OUT/prompts50.jsonl" || exit 1
  cp "$OUT/prompts50.jsonl" "$PROMPTS" 2>/dev/null || true
  PROMPTS=$OUT/prompts50.jsonl
fi
echo "prompts: $PROMPTS ($(wc -l < "$PROMPTS") questions)"

# -- 2. Serve base Qwen/Qwen3-8B in thinking mode on the allocated single GPU
SERVE_EXTRA=()
[ -n "$REASONING_PARSER" ] && SERVE_EXTRA+=(--reasoning-parser "$REASONING_PARSER")
if [ -n "$CHAT_TEMPLATE" ]; then
  TPL=$CHAT_TEMPLATE; [[ "$TPL" = /* ]] || TPL=$SRC/$TPL
  SERVE_EXTRA+=(--chat-template "$TPL")
fi

PORT=$(free_port)
echo "serving $MODEL on GPU=$GPU port=$PORT max_len=$MAX_LEN"
CUDA_VISIBLE_DEVICES=$GPU uv run --no-project --python 3.12 \
  --with "$VLLM_SPEC" --with "$VLLM_EXTRA" \
  vllm serve "$MODEL" --port "$PORT" --served-model-name policy \
  --max-model-len "$MAX_LEN" --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER" \
  "${SERVE_EXTRA[@]}" \
  > "$LOGS/vllm-probe-8b.log" 2>&1 &
SERVE_PID=$!
PIDS+=("$SERVE_PID")
wait_http "http://localhost:$PORT/health" "$SERVE_PID" "${SERVE_TIMEOUT:-1500}" \
  || { echo "vLLM failed to start"; tail -40 "$LOGS/vllm-probe-8b.log"; exit 1; }
SERVE_URL="http://localhost:$PORT/v1"

# -- 3. Preflight thinking + Hermes tool calls, then start MCP tools
PREFLIGHT_EXTRA=()
[ "$THINKING_BOOL" = "true" ] && PREFLIGHT_EXTRA+=(--thinking)
[ "$DISABLE_THINKING_BOOL" = "true" ] && PREFLIGHT_EXTRA+=(--disable-thinking)
"$PY" -m mas_deepr_eden.sft.preflight --out "$OUT/preflight.jsonl" chat \
  --url "$SERVE_URL" --model policy --tools "${PREFLIGHT_EXTRA[@]}" || exit 1

start_mcp "$LOGS/mcp-probe-8b.log" || exit 1
"$PY" -m mas_deepr_eden.sft.preflight --out "$OUT/preflight.jsonl" mcp \
  --url "$MCP_URL" || exit 1

# -- 4. Run full MAS pipeline generation on the 50 questions (resumable)
GEN_EXTRA=(
  --set prompts="$PROMPTS"
  --set out_dir="$OUT"
  --set exchanges_path="$OUT/exchanges.jsonl"
  --set teacher_base_urls="$SERVE_URL"
  --set mcp_server_url="$MCP_URL"
  --set thinking="$THINKING_BOOL"
  --set disable_thinking_in_request="$DISABLE_THINKING_BOOL"
  --set temperature="$TEMPERATURE"
  --set concurrency="$CONC"
  --set run_id="probe-8b-think-${SLURM_JOB_ID:-manual}"
)
[ -n "$TOP_P" ] && GEN_EXTRA+=(--set top_p="$TOP_P")

T0=$SECONDS
cd "$SRC"
"$PY" -m mas_deepr_eden.sft.generate --config "$SRC/sft/configs/eval_gen.yaml" \
  "${GEN_EXTRA[@]}" &
GPID=$!
trap 'kill -USR1 $GPID 2>/dev/null || true' USR1
wait "$GPID"; RC=$?
while [ "$RC" -eq 138 ] || [ "$RC" -eq 158 ]; do wait "$GPID"; RC=$?; done
ELAPSED=$((SECONDS - T0))

# Free GPU before post-processing.
cleanup_pids "${PIDS[@]}"; PIDS=()
mirror_out

if [ "$RC" -eq 3 ]; then
  echo "probe_8b_think: interrupted gracefully (rc=3) -> exiting 75 for resume"
  exit 75
fi
[ "$RC" -eq 0 ] || { echo "probe_8b_think: generate failed rc=$RC"; exit "$RC"; }

# -- 5. Summarize telemetry, context lengths, trace HTML, and R1-Zero verdict
"$PY" -m mas_deepr_eden.obs.summarize "$OUT" --prompts "$PROMPTS" \
  --wandb-project "$WANDB_PROJECT" \
  --name "probe-8b-think-${SLURM_JOB_ID:-manual}" --job-type probe \
  > "$OUT/summary.stdout" 2>&1 || echo "obs.summarize warning"

"$PY" -m mas_deepr_eden.obs.context_report "$OUT" --prompts "$PROMPTS" \
  --profile "$PROFILE_NAME" --out "$OUT/context.json" \
  > "$LOGS/context_report.log" 2>&1 || echo "obs.context_report warning"

"$PY" -m mas_deepr_eden.obs.viewer "$OUT" --prompts "$PROMPTS" \
  --out "$OUT/traces.html" \
  > "$LOGS/viewer.log" 2>&1 || echo "obs.viewer warning"

echo "=== PROBE_8B_THINK REPORT ==="
"$PY" -m mas_deepr_eden.sft.probe_report summarize \
  --run-dir "$OUT" --mode base_8b_think --prompts "$PROMPTS" \
  --context-json "$OUT/context.json" --tokenizer "$TOKENIZER" \
  --elapsed-s "$ELAPSED" --out "$OUT/probe_report.json" \
  --wandb-project "$WANDB_PROJECT" \
  --wandb-name "probe-8b-think-report-${SLURM_JOB_ID:-manual}" \
  --traces-html "$OUT/traces.html" || exit 1

mirror_out
test -s "$HOME_OUT/probe_report.json" || { echo "missing probe_report.json"; exit 1; }
touch "$HOME_OUT/DONE"
if [ -n "${HF_BACKUP_REPO:-}" ] && [ -n "${HF_TOKEN:-}" ]; then
  timeout -s KILL 900 "$PY" -m mas_deepr_eden.sft.hf_backup \
    --dir "$HOME_OUT" --repo "$HF_BACKUP_REPO" --path-in-repo "probes/8b-think" \
    --allow '*.json' '*.jsonl' '*.html' '*.log' '*.txt' '*DONE' \
    || echo "probe_8b_think: HF backup warning (non-fatal)"
fi
echo "probe_8b_think: DONE -> $HOME_OUT"
