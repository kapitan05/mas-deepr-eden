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
. "${CODE:-$HOME/mas-deepr-eden}/jobs/sft/_common.sh"
VLLM_ARGS=${VLLM_ARGS:-}                    # extra vllm serve flags
# Judge for the filter, never the teacher. Default: gpt-oss-120b served here on
# one GPU after generation ($0). Hosted instead: JUDGE_URL + JUDGE_KEY_ENV (env
# var NAME) + prices in USD/1M tokens, e.g. Gemini:
#   JUDGE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
#   JUDGE_MODEL=gemini-3.8-flash JUDGE_KEY_ENV=GEMINI_API_KEY JUDGE_PRICES="0.75 3.75"
JUDGE_URL=${JUDGE_URL:-}
JUDGE_MODEL=${JUDGE_MODEL:-openai/gpt-oss-120b}; JUDGE_KEY_ENV=${JUDGE_KEY_ENV:-WANDB_API_KEY}
JUDGE_PRICES=${JUDGE_PRICES:-0 0}
# Teacher + judge weights (124 + 65 GB) go to node-local disk, never the 200G
# home quota (reused by later jobs on the same node).
export HF_HOME=${TEACHER_HF_HOME:-/tmp/$USER-hf}; mkdir -p "$HF_HOME"; SERVE_TIMEOUT=${SERVE_TIMEOUT:-3600}
PROMPTS=${1:-${PROMPTS:-runs/data/prompts_v2.jsonl}}
case "$PROMPTS" in /*) ;; *) PROMPTS=$REPO/$PROMPTS ;; esac   # jobs cd around
OUT=${OUT:-$REPO/runs/gen/v2}
EXCHANGES=${EXCHANGES:-$OUT/exchanges.jsonl}   # raw calls, for the trace checks
# Code: CODE_REV=<branch|sha> clones this repo from GitHub to node-local disk;
# inside a board worker, $CODE already points to the immutable node-local snapshot.
SRC=${SRC:-${CODE:-$REPO}}
if [ -n "${CODE_REV:-}" ]; then
  SRC=$LOCAL/code
  git clone -q https://github.com/kapitan05/mas-deepr-eden.git "$SRC" && git -C "$SRC" checkout -q "$CODE_REV" \
    || { echo "cannot clone mas-deepr-eden $CODE_REV"; exit 1; }
  echo "code: mas-deepr-eden $(git -C "$SRC" rev-parse --short HEAD) (node-local clone)"
fi
# Optional universal ModelProfile (configs/profiles/<name>.yaml): precedence is
# explicit env override > profile YAML > legacy 4B/Instruct-235B defaults.
if [ -n "${MODEL_PROFILE:-${TASK_PROFILE:-}}" ] && [ -f "$SRC/jobs/sft/_profile.sh" ]; then
  . "$SRC/jobs/sft/_profile.sh"
  load_profile_vars "${MODEL_PROFILE:-${TASK_PROFILE:-}}" || exit 1
  TEACHER=${TEACHER:-$PROFILE_MODEL_ID}
  TEACHER_FAMILY=${TEACHER_FAMILY:-$PROFILE_FAMILY}
  TOOL_PARSER=${TOOL_PARSER:-$PROFILE_TOOL_PARSER}
  REASONING_PARSER=${REASONING_PARSER:-$PROFILE_REASONING_PARSER}
  CHAT_TEMPLATE=${CHAT_TEMPLATE:-$PROFILE_CHAT_TEMPLATE}
  TP=${TP:-$PROFILE_TP}
  MAX_LEN=${MAX_LEN:-$PROFILE_MAX_MODEL_LEN}
  CUTOFF_LEN=${CUTOFF_LEN:-$PROFILE_CUTOFF_LEN}
  LF_TEMPLATE=${LF_TEMPLATE:-$PROFILE_LF_TEMPLATE}
  STUDENT_TOKENIZER=${STUDENT_TOKENIZER:-$PROFILE_TOKENIZER}
  THINKING=${THINKING:-$PROFILE_THINKING}
  DISABLE_THINKING_IN_REQUEST=${DISABLE_THINKING_IN_REQUEST:-$PROFILE_DISABLE_THINKING_IN_REQUEST}
  TEMPERATURE=${TEMPERATURE:-$PROFILE_TEMPERATURE}
  TOP_P=${TOP_P:-$PROFILE_TOP_P}
  # per-call completion cap: a looping thinking turn stops here, not at the
  # 32k context (8B smoke 2026-12-27: 7 min per runaway call)
  MAX_TOKENS=${MAX_TOKENS:-$PROFILE_MAX_COMPLETION_LEN}
  TOP_K=${TOP_K:-${PROFILE_TOP_K:-}} MIN_P=${MIN_P:-${PROFILE_MIN_P:-}}
  PRESENCE_PENALTY=${PRESENCE_PENALTY:-${PROFILE_PRESENCE_PENALTY:-}}
  GPU_MEM_UTIL=${GPU_MEM_UTIL:-$PROFILE_GPU_MEM_UTIL}
  echo "profile: $PROFILE_NAME model=$TEACHER thinking=$THINKING template=$LF_TEMPLATE cutoff=$CUTOFF_LEN"
fi
# Legacy defaults (applied only if neither env nor profile set them).
TEACHER=${TEACHER:-QuantTrio/Qwen3-235B-A22B-Instruct-2507-AWQ}
TEACHER_FAMILY=${TEACHER_FAMILY:-qwen3}     # gpt-oss | qwen3
TOOL_PARSER=${TOOL_PARSER:-hermes}          # openai (gpt-oss) | hermes (Qwen3)
TP=${TP:-2}                                 # 1: one replica per GPU; 2: one TP=2 replica
MAX_LEN=${MAX_LEN:-32768}
REASONING_PARSER=${REASONING_PARSER:-}
CHAT_TEMPLATE=${CHAT_TEMPLATE:-}
CUTOFF_LEN=${CUTOFF_LEN:-16384}
LF_TEMPLATE=${LF_TEMPLATE:-qwen3_nothink}
STUDENT_TOKENIZER=${STUDENT_TOKENIZER:-Qwen/Qwen3-4B-Instruct-2507}
THINKING=${THINKING:-0}
DISABLE_THINKING_IN_REQUEST=${DISABLE_THINKING_IN_REQUEST:-0}
THINKING_BOOL=$([ "$THINKING" = 1 ] && echo true || echo false)
DISABLE_THINKING_BOOL=$([ "$DISABLE_THINKING_IN_REQUEST" = 1 ] && echo true || echo false)
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.92}
CFG=${CFG:-$SRC/sft/configs/generate.yaml}
# MCP script from the same mas-deepr commit the library is locked to.
LOCKED_REV=$(grep -m1 -o 'kapitan05/mas-deepr.git[^"]*#[0-9a-f]\{40\}' "$SRC/uv.lock" | sed 's/.*#//')
MAS_DEEPR_REV=${MAS_DEEPR_REV:-${LOCKED_REV:-main}}
# Lustre home can hang for hours (outage 2026-12-20..22; admins: may recur
# until the January migration) and a hung write freezes the whole job. So by
# default (LOCAL_OUT=1) every write goes to node-local disk: OUT is seeded from
# the home copy (reads still worked during the outage), and a background loop
# mirrors OUT + logs back to home every MIRROR_S. A hung mirror only stalls the
# mirror, never generation. LOCAL_OUT=0: write home directly (old behaviour).
LOGS=$REPO/logs
if [ "${LOCAL_OUT:-1}" = 1 ]; then
  HOME_OUT=$OUT; HOME_LOGS=$LOGS
  OUT=$LOCAL/out; LOGS=$LOCAL/logs; mkdir -p "$OUT" "$LOGS"
  [ "$EXCHANGES" = "$HOME_OUT/exchanges.jsonl" ] && EXCHANGES=$OUT/exchanges.jsonl
  mkdir -p "$HOME_OUT" && timeout 3600 cp -a "$HOME_OUT"/. "$OUT"/ \
    || { echo "cannot seed $OUT from $HOME_OUT"; exit 1; }
  echo "node-local OUT=$OUT (seeded: $(wc -l < "$OUT/done.jsonl" 2>/dev/null || echo 0) done), mirrored to $HOME_OUT; log -> $HOME_LOGS/sft-generate-$SLURM_JOB_ID.local.out"
  exec > "$LOGS/sft-generate-$SLURM_JOB_ID.local.out" 2>&1
  export WANDB_DIR=$LOCAL/wandb; mkdir -p "$WANDB_DIR"
  # jsonl files are append-only -> --append copies only the new tail. done.jsonl
  # is handled last and only up to the lines counted BEFORE the records were
  # copied: a question is done at home only once its records are there.
  # jsonl (append-only, incl. telemetry/*.jsonl: '*/' lets rsync enter subdirs), then the rest
  mirror() {  # mirror [TIMEOUT_S]
    local t=${1:-900} L H
    L=$(wc -l < "$OUT/done.jsonl" 2>/dev/null || echo 0)
    if timeout -s KILL "$t" rsync -a --append --exclude done.jsonl --include '*/' --include '*.jsonl' --exclude '*' "$OUT"/ "$HOME_OUT"/ \
        && timeout -s KILL "$t" rsync -a --exclude '*.jsonl' "$OUT"/ "$HOME_OUT"/ \
        && H=$(timeout 60 bash -c "wc -l < '$HOME_OUT/done.jsonl' 2>/dev/null || echo 0") \
        && { [ "$L" -le "$H" ] || timeout -s KILL 120 bash -c \
             "sed -n '$((H + 1)),${L}p' '$OUT/done.jsonl' >> '$HOME_OUT/done.jsonl'"; }; then
      echo "$(date +%T) mirrored -> $HOME_OUT ($L done)"
    else
      echo "$(date +%T) mirror FAILED/timed out"
    fi
    timeout -s KILL 120 rsync -a "$LOGS"/ "$HOME_LOGS"/
  }
  ( while sleep "${MIRROR_S:-600}"; do mirror; done ) &
  MIRROR_PID=$!
else
  mirror() { :; }; MIRROR_PID=
fi
mkdir -p "$OUT"
test -s "$PROMPTS" || { echo "missing $PROMPTS (run jobs/sft/prep_data.sbatch)"; exit 1; }
[ "$JUDGE_MODEL" != "$TEACHER" ] || { echo "judge = teacher ($TEACHER): set JUDGE_MODEL"; exit 1; }
[ -z "$JUDGE_URL" ] || [ -n "${!JUDGE_KEY_ENV:-}" ] || { echo "judge key $JUDGE_KEY_ENV not set"; exit 1; }

# -- project env (node-local venv) + mas-deepr checkout (for the MCP script)
export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
(cd "$SRC" && uv sync --frozen) || exit 1
MAS_DIR=$HOME/mas-deepr; [ -n "${CODE_REV:-}" ] && MAS_DIR=$LOCAL/mas-deepr
[ -d "$MAS_DIR" ] || git clone -q https://github.com/kapitan05/mas-deepr.git "$MAS_DIR"
[ "$(git -C "$MAS_DIR" rev-parse HEAD 2>/dev/null)" = "$MAS_DEEPR_REV" ] \
  || (cd "$MAS_DIR" && git fetch -q && git checkout -q "$MAS_DEEPR_REV") || exit 1
echo "mas-deepr rev $MAS_DEEPR_REV"
# Test an unpushed mas-deepr: MAS_DEEPR_SRC=<dir>/src shadows the locked one.
if [ -n "${MAS_DEEPR_SRC:-}" ]; then
  test -d "$MAS_DEEPR_SRC/mas_deepr" || { echo "no mas_deepr in $MAS_DEEPR_SRC"; exit 1; }
  export PYTHONPATH=$MAS_DEEPR_SRC; echo "mas-deepr overlay $MAS_DEEPR_SRC"
fi
(cd "$SRC" && uv run python -c "from mas_deepr.config import Settings as S; s = S(); \
print('tool budget', s.max_tool_calls_total, 'fetch chars', s.fetch_max_chars)") \
  || { echo "mas-deepr too old: no max_tool_calls_total"; exit 1; }

# Off-cluster backup: OUT -> private HF dataset HF_BACKUP_REPO every HF_PUSH_S
# (needs HF_TOKEN in .env; restore: hf download <repo> --repo-type dataset).
HF_BACKUP_REPO=${HF_BACKUP_REPO:-}
hf_push() {
  [ -n "$HF_BACKUP_REPO" ] && [ -n "${HF_TOKEN:-}" ] || return 0
  (cd "$SRC" && timeout -s KILL 1500 uv run python -m mas_deepr_eden.sft.hf_backup \
    --dir "$OUT" --repo "$HF_BACKUP_REPO" --path-in-repo "gen/$(basename "${HOME_OUT:-$OUT}")") \
    || echo "$(date +%T) hf backup FAILED"
}
if [ -n "$HF_BACKUP_REPO" ]; then
  [ -n "${HF_TOKEN:-}" ] || echo "HF_BACKUP_REPO set but no HF_TOKEN in .env: no HF backup"
  ( while sleep "${HF_PUSH_S:-1800}"; do hf_push; done ) &
  HF_PID=$!
fi

attn() {  # attn 4b|gptoss -> "--attention-backend X" from the vllm-probe result
  local b=${ATTN_BACKEND:-$(cat "$REPO/runs/vllm_backend_$1" 2>/dev/null)}
  [ -n "$b" ] && [ "$b" != default ] && echo "--attention-backend $b"
}
PIDS=(); URLS=(); TEACHER_PIDS=()
trap 'cleanup_pids "${PIDS[@]}"; kill ${MIRROR_PID:-} ${HF_PID:-} 2>/dev/null; mirror 120' EXIT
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
if [ "$TP" = 2 ]; then GPU_SETS=("${CUDA_VISIBLE_DEVICES:-0,1}"); else GPU_SETS=(0 1); fi
[ "$TEACHER_FAMILY" = gpt-oss ] && ATTN=$(attn gptoss) || ATTN=""
EXTRA_SERVE=()
[ -n "$REASONING_PARSER" ] && EXTRA_SERVE+=(--reasoning-parser "$REASONING_PARSER")
[ -n "$CHAT_TEMPLATE" ] && EXTRA_SERVE+=(--chat-template "$SRC/$CHAT_TEMPLATE")
for g in "${GPU_SETS[@]}"; do
  P=$(free_port)
  CUDA_VISIBLE_DEVICES=$g uv run --no-project --python 3.12 --with "$VLLM_SPEC" --with "$VLLM_EXTRA" \
    vllm serve "$TEACHER" --port "$P" --max-model-len "$MAX_LEN" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" --tensor-parallel-size "$TP" \
    --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER" "${EXTRA_SERVE[@]}" $ATTN $VLLM_ARGS \
    > "$LOGS/vllm-gen-$SLURM_JOB_ID-${g/,/}.log" 2>&1 &
  PIDS+=($!); TEACHER_PIDS+=($!); URLS+=("http://localhost:$P/v1")
  wait_http "http://localhost:$P/health" "${PIDS[-1]}" ${SERVE_TIMEOUT:-1500} \
    || { echo "teacher $g failed to start"; tail -40 "$LOGS/vllm-gen-$SLURM_JOB_ID-${g/,/}.log"; exit 1; }
done
fi  # self-hosted teacher
TEACHER_URLS=$(IFS=,; echo "${URLS[*]}")

# -- MCP tool server (wiki_paper scope needs no SearXNG; fetch_page needs
#    crawl4ai's Chromium: crawl4ai-setup. UNVERIFIED on Eden nodes).
MCP_PORT=$(free_port)
# SIGUSR2 -> all thread stacks into the MCP log (see the stall watchdog below).
MCP_LOG=$LOGS/mcp-$SLURM_JOB_ID.log
(cd "$MAS_DIR" && exec uv run --project "$SRC" python -c "import faulthandler, \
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
      echo "MCP log silent ${age}s at $(date +%T): dumping stacks" | tee -a "$LOGS/mcp-stall-$SLURM_JOB_ID.log"
      pkill -USR2 -u "$USER" -f "run_mcp_server.py --transport http --host 127.0.0.1 --port $MCP_PORT"
      top -b -n1 -u "$USER" | head -25 >> "$LOGS/mcp-stall-$SLURM_JOB_ID.log"; dumped=1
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
cd "$SRC"
GEN_EXTRA=(--set thinking="$THINKING_BOOL" --set disable_thinking_in_request="$DISABLE_THINKING_BOOL")
[ -n "${TEMPERATURE:-}" ] && GEN_EXTRA+=(--set temperature="$TEMPERATURE")
[ -n "${TOP_P:-}" ] && GEN_EXTRA+=(--set top_p="$TOP_P")
[ -n "${MAX_TOKENS:-}" ] && GEN_EXTRA+=(--set max_tokens="$MAX_TOKENS")
[ -n "${TOP_K:-}" ] && GEN_EXTRA+=(--set top_k="$TOP_K")
[ -n "${MIN_P:-}" ] && GEN_EXTRA+=(--set min_p="$MIN_P")
[ -n "${PRESENCE_PENALTY:-}" ] && GEN_EXTRA+=(--set presence_penalty="$PRESENCE_PENALTY")
uv run python -m mas_deepr_eden.sft.generate --config "$CFG" \
  --set prompts="$PROMPTS" --set out_dir="$OUT" \
  --set teacher_model="$TEACHER" --set teacher_base_urls="$TEACHER_URLS" \
  --set teacher_family="$TEACHER_FAMILY" ${EXCHANGES:+--set exchanges_path="$EXCHANGES"} \
  "${TEACHER_SET[@]}" "${GEN_EXTRA[@]}" \
  --set concurrency=${CONC:-24} --set mcp_server_url="http://127.0.0.1:$MCP_PORT/mcp" &
GPID=$!
trap 'kill -USR1 $GPID 2>/dev/null' USR1
wait $GPID; RC=$?
while [ $RC -eq 138 ] || [ $RC -eq 158 ]; do wait $GPID; RC=$?; done  # signal-interrupted wait
hf_push & HFP=$!
mirror 240   # generated data home first (USR1 comes 300 s before the limit;
              # export/filter below can be redone)
wait $HFP 2>/dev/null

summarize
if [ $RC -eq 3 ]; then
  echo "interrupted with work left -> resubmit manually or via pre-submitted afterany chain"; exit 0
fi
[ $RC -eq 0 ] || { echo "generate rc=$RC"; exit $RC; }

EXPORT_EXTRA=(--max-tokens "$CUTOFF_LEN" --template "$LF_TEMPLATE" --tokenizer "$STUDENT_TOKENIZER")
[ -n "$CHAT_TEMPLATE" ] && EXPORT_EXTRA+=(--chat-template "$SRC/$CHAT_TEMPLATE")
# -- unfiltered dataset first (raw records stay untouched; filtering is extra)
uv run python -m mas_deepr_eden.sft.export_llamafactory --records "$OUT"/records-*.jsonl \
  --out-dir "${SFT_RAW_OUT:-${SFT_OUT:-$REPO/runs/data/sft}-raw}" --dataset-name mas_deepr_sft_raw \
  "${EXPORT_EXTRA[@]}" --val-fraction 0.05 || echo "raw export failed"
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
    > "$LOGS/vllm-judge-$SLURM_JOB_ID.log" 2>&1 &
  PIDS+=($!)
  wait_http "http://localhost:$P/health" "${PIDS[-1]}" ${SERVE_TIMEOUT:-1500} \
    || { echo "judge failed to start"; tail -40 "$LOGS/vllm-judge-$SLURM_JOB_ID.log"; exit 1; }
  JUDGE_SET+=(--set judge_base_url="http://localhost:$P/v1" --set judge_self_hosted=true
              --set judge_concurrency=32)
fi
FILTER_EXTRA=(--set max_tokens="$CUTOFF_LEN" --set tokenizer="$STUDENT_TOKENIZER" --set thinking="$THINKING_BOOL")
[ -n "$CHAT_TEMPLATE" ] && FILTER_EXTRA+=(--set chat_template="$SRC/$CHAT_TEMPLATE")
uv run python -m mas_deepr_eden.sft.filter --config "$SRC/sft/configs/filter.yaml" \
  --set records="[$OUT]" --set prompts="$PROMPTS" --set out="$OUT/filtered.jsonl" \
  "${FILTER_EXTRA[@]}" "${JUDGE_SET[@]}" || exit 1
uv run python -m mas_deepr_eden.sft.export_llamafactory --records "$OUT/filtered.jsonl" \
  --out-dir "${SFT_OUT:-$REPO/runs/data/sft}" "${EXPORT_EXTRA[@]}" --val-fraction 0.05 || exit 1
summarize  # again: now includes judge calls and filter stats
echo "generation + filter + export done -> ${SFT_OUT:-$REPO/runs/data/sft}"
