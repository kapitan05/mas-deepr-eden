# Sourced after _common.sh + _mas_env.sh by eval_all.sbatch (and by training
# jobs once TRAIN_DONE exists). Read at job START: queued jobs pick up fixes.
#
# eval_all SFT_OUT evaluates every checkpoint dir SFT_OUT/evals/step-*:
#   1. policy phase, one worker per GPU of the job: vLLM serves the step's
#      weights -> preflight (chat + tools) -> next-turn probe on validation
#      records -> agentic eval sets (resumable) -> score -> metrics.json
#   2. judge phase: gpt-oss-120b (node-local weights) -> graded.json
#   3. W&B backfill (steps scored before the SFT run existed), prune, SUMMARY.tsv
# A step dir is evaluated when it has READY (exported by training) or MODEL_ID
# (an HF id: the base model as step 0). <step>/.lock (mkdir + heartbeat) keeps
# parallel jobs/workers off the same step; a lock without heartbeat for
# LOCK_STALE_S is taken over. Nothing is scored from an incomplete run.
#
# Logs: logs/<job>.out (this), logs/eval-<job>/{vllm,gen,probe,score,grade}-*.log,
# <step>/preflight.jsonl (every check, with timings).

EVAL_SETS=${EVAL_SETS:-indomain frames research_qa}
EVAL_CFG=${EVAL_CFG:-${SRC:-${CODE:-$REPO}}/sft/configs/eval_ckpt.yaml}
EVAL_GEN_CFG=${EVAL_GEN_CFG:-${SRC:-${CODE:-$REPO}}/sft/configs/eval_gen.yaml}
EVAL_DATA_DIR=${EVAL_DATA_DIR:-$REPO/runs/data/sft}
VAL_RECORDS=${VAL_RECORDS:-$EVAL_DATA_DIR/mas_deepr_sft_val.records.jsonl}
JUDGE_MODEL=${JUDGE_MODEL:-openai/gpt-oss-120b}
JUDGE_HF_HOME=${JUDGE_HF_HOME:-/tmp/$USER-hf}
LOCK_STALE_S=${LOCK_STALE_S:-900}
EVAL_GRADE=${EVAL_GRADE:-1}            # 0: policy phase only
# Left unset until eval_all() so MODEL_PROFILE / TASK_PROFILE can fill defaults;
# eval_step() applies the legacy 4B fallbacks when still unset.
EVAL_TP=${EVAL_TP:-}
EVAL_MAX_LEN=${EVAL_MAX_LEN:-}
EVAL_GPU_MEM_UTIL=${EVAL_GPU_MEM_UTIL:-}
EVAL_TOOL_PARSER=${EVAL_TOOL_PARSER:-}
REASONING_PARSER=${REASONING_PARSER:-}
CHAT_TEMPLATE=${CHAT_TEMPLATE:-}
THINKING=${THINKING:-}
DISABLE_THINKING_IN_REQUEST=${DISABLE_THINKING_IN_REQUEST:-}
EVAL_TEMPERATURE=${EVAL_TEMPERATURE:-}
EVAL_TOP_P=${EVAL_TOP_P:-}
EVAL_MAX_TOKENS=${EVAL_MAX_TOKENS:-}   # per-call cap (profile: max_completion_len)
EVAL_TOP_K=${EVAL_TOP_K:-} EVAL_MIN_P=${EVAL_MIN_P:-} EVAL_PRESENCE_PENALTY=${EVAL_PRESENCE_PENALTY:-}
PY=${PY:-$UV_PROJECT_ENVIRONMENT/bin/python}
ELOG=${ELOG:-$REPO/logs/eval-${SLURM_JOB_ID:-manual}}
EVAL_STOP_FILE=$LOCAL/eval.stop
mkdir -p "$ELOG"

elog() { echo "$(date +%F' '%T) [eval${EVAL_WORKER:+ gpu$EVAL_WORKER}] $*"; }

step_model() {  # step_model DIR -> weights dir or HF id; nothing = no weights
  if [ -s "$1/MODEL_ID" ]; then head -1 "$1/MODEL_ID"
  elif ls "$1"/*.safetensors > /dev/null 2>&1; then echo "$1"
  fi
}

step_needs_eval() {  # unscored, or scored before validation records existed
  { [ -f "$1/READY" ] || [ -s "$1/MODEL_ID" ]; } || return 1
  [ -n "$(step_model "$1")" ] || return 1
  [ ! -f "$1/metrics.json" ] && return 0
  [ -s "$VAL_RECORDS" ] && [ ! -s "$1/probe.json" ]
}

step_needs_grade() { [ -f "$1/metrics.json" ] && [ ! -f "$1/graded.json" ]; }

# Newest first: the final and epoch-3 checkpoints (the candidates compared)
# are scored before epoch 1 and the base model if a job runs out of time.
list_steps() { ls -d "$1"/evals/step-*/ 2>/dev/null | sed 's:/$::' | sort -Vr; }

declare -gA LOCK_HB=()
lock_step() {  # lock_step DIR -> 0 = ours (heartbeat running), 1 = busy
  local l=$1/.lock age
  if ! mkdir "$l" 2> /dev/null; then
    age=$(( $(date +%s) - $(stat -c %Y "$l/heartbeat" 2>/dev/null || stat -c %Y "$l") ))
    [ "$age" -gt "$LOCK_STALE_S" ] || return 1
    elog "$(basename "$1"): stale lock (${age}s, $(cat "$l/owner" 2>/dev/null)) -> taking over"
    rm -rf "$l"; mkdir "$l" 2> /dev/null || return 1
  fi
  echo "${SLURM_JOB_ID:-manual} $(hostname) $$ gpu${EVAL_WORKER:-}" > "$l/owner"
  touch "$l/heartbeat"
  ( while [ -d "$l" ]; do touch "$l/heartbeat" 2>/dev/null; sleep 60; done ) &
  LOCK_HB[$1]=$!
}
unlock_step() { kill "${LOCK_HB[$1]:-}" 2>/dev/null; unset "LOCK_HB[$1]"; rm -rf "$1/.lock"; }

stopping() { [ -f "$EVAL_STOP_FILE" ]; }

# -- servers ------------------------------------------------------------------

serve() {  # serve NAME MODEL GPU TIMEOUT_S EXTRA... -> sets SERVE_URL SERVE_PID
  local name=$1 model=$2 gpu=$3 timeout=$4 port log; shift 4
  port=$(free_port); log=$ELOG/vllm-$name.log
  CUDA_VISIBLE_DEVICES=$gpu uv run --no-project --python 3.12 \
    --with "$VLLM_SPEC" --with "$VLLM_EXTRA" vllm serve "$model" --port "$port" "$@" \
    > "$log" 2>&1 &
  SERVE_PID=$!
  if ! wait_http "http://localhost:$port/health" "$SERVE_PID" "$timeout"; then
    elog "server $name ($model) failed to start; tail of $log:"; tail -30 "$log"
    kill "$SERVE_PID" 2>/dev/null; wait "$SERVE_PID" 2>/dev/null
    return 1
  fi
  SERVE_URL=http://localhost:$port/v1
}

stop_server() {  # stop_server PID: TERM, then KILL after 60 s
  kill "$1" 2>/dev/null || return 0
  for _ in $(seq 60); do kill -0 "$1" 2>/dev/null || break; sleep 1; done
  kill -9 "$1" 2>/dev/null; wait "$1" 2>/dev/null
  return 0
}

ensure_mcp() {  # (re)start the shared MCP server if its tools stopped working
  if [ -n "${MCP_URL:-}" ] && "$PY" -m mas_deepr_eden.sft.preflight mcp --url "$MCP_URL" \
      > /dev/null 2>&1; then return 0; fi
  [ -n "${MCP_PID:-}" ] && { elog "MCP tools failing -> restarting the MCP server"; stop_server "$MCP_PID"; }
  start_mcp "$ELOG/mcp-$(date +%s).log" || return 1
  MCP_PID=${PIDS[-1]}
  "$PY" -m mas_deepr_eden.sft.preflight --out "$ELOG/preflight.jsonl" mcp --url "$MCP_URL"
}

# -- policy phase -------------------------------------------------------------

run_gen() {  # run_gen ... -> generate's rc; its pid in $LOCAL/gen-$EVAL_WORKER.pid
  "$PY" -m mas_deepr_eden.sft.generate "$@" &
  local pid=$! rc
  echo "$pid" > "$LOCAL/gen-$EVAL_WORKER.pid"
  while true; do wait "$pid"; rc=$?; kill -0 "$pid" 2>/dev/null || break; done
  rm -f "$LOCAL/gen-$EVAL_WORKER.pid"
  return "$rc"
}

eval_step() {  # eval_step DIR GPU -> 0 scored, 1 incomplete/failed, 2 suspect
  local d=$1 gpu=$2 name model url pid rc s failed=""
  local serve_extra=() preflight_extra=() probe_extra=() gen_extra=()
  local think_bool disable_bool
  think_bool=$([ "${THINKING:-0}" = 1 ] && echo true || echo false)
  disable_bool=$([ "${DISABLE_THINKING_IN_REQUEST:-0}" = 1 ] && echo true || echo false)
  [ -n "${REASONING_PARSER:-}" ] && serve_extra+=(--reasoning-parser "$REASONING_PARSER")
  if [ -n "${CHAT_TEMPLATE:-}" ]; then
    local tpl=$CHAT_TEMPLATE; [[ "$tpl" = /* ]] || tpl=${SRC:-$REPO}/$tpl
    serve_extra+=(--chat-template "$tpl")
  fi
  [ "${EVAL_TP:-1}" -gt 1 ] && serve_extra+=(--tensor-parallel-size "$EVAL_TP")
  [ "${THINKING:-0}" = 1 ] && preflight_extra+=(--thinking)
  [ "${DISABLE_THINKING_IN_REQUEST:-0}" = 1 ] && preflight_extra+=(--disable-thinking)
  probe_extra=(--set thinking="$think_bool" --set disable_thinking_in_request="$disable_bool")
  # the config's 2048 cuts long <think> replies: the probe would score them as misses
  [ "$think_bool" = true ] && [ -n "${EVAL_MAX_TOKENS:-}" ] && probe_extra+=(--set probe_max_tokens="$EVAL_MAX_TOKENS")
  gen_extra=(--set thinking="$think_bool" --set disable_thinking_in_request="$disable_bool")
  [ -n "${EVAL_TEMPERATURE:-}" ] && gen_extra+=(--set temperature="$EVAL_TEMPERATURE")
  [ -n "${EVAL_TOP_P:-}" ] && gen_extra+=(--set top_p="$EVAL_TOP_P")
  [ -n "${EVAL_MAX_TOKENS:-}" ] && gen_extra+=(--set max_tokens="$EVAL_MAX_TOKENS")
  [ -n "${EVAL_TOP_K:-}" ] && gen_extra+=(--set top_k="$EVAL_TOP_K")
  [ -n "${EVAL_MIN_P:-}" ] && gen_extra+=(--set min_p="$EVAL_MIN_P")
  [ -n "${EVAL_PRESENCE_PENALTY:-}" ] && gen_extra+=(--set presence_penalty="$EVAL_PRESENCE_PENALTY")

  name=$(basename "$d"); model=$(step_model "$d")
  elog "$name: serving $model (thinking=$think_bool tp=${EVAL_TP:-1})"
  serve "policy-$name" "$model" "$gpu" 1500 --served-model-name policy \
    --max-model-len "${EVAL_MAX_LEN:-32768}" --gpu-memory-utilization "${EVAL_GPU_MEM_UTIL:-0.85}" \
    --enable-auto-tool-choice --tool-call-parser "${EVAL_TOOL_PARSER:-hermes}" \
    "${serve_extra[@]}" || return 1
  url=$SERVE_URL; pid=$SERVE_PID
  if ! "$PY" -m mas_deepr_eden.sft.preflight --out "$d/preflight.jsonl" chat \
      --url "$url" --model policy --tools "${preflight_extra[@]}"; then
    stop_server "$pid"; return 1
  fi
  if [ -s "$VAL_RECORDS" ] && [ ! -s "$d/probe.json" ]; then
    elog "$name: next-turn probe on $(wc -l < "$VAL_RECORDS") validation records"
    "$PY" -m mas_deepr_eden.sft.eval_ckpt probe --config "$EVAL_CFG" --step-dir "$d" \
      --records "$VAL_RECORDS" --base-url "$url" "${probe_extra[@]}" \
      > "$ELOG/probe-$name.log" 2>&1 \
      || elog "$name: probe failed (see probe-$name.log)"
  fi
  for s in $EVAL_SETS; do
    stopping && { failed="$failed $s"; continue; }
    ensure_mcp || { failed="$failed $s"; continue; }
    elog "$name: eval set $s"
    # OBS_WANDB=0: no live W&B run per set; scores go to the eval run.
    OBS_WANDB=0 run_gen --config "$EVAL_GEN_CFG" \
      --set prompts="$REPO/runs/data/eval/$s.jsonl" --set out_dir="$d/gen/$s" \
      --set exchanges_path="$d/gen/$s/exchanges.jsonl" \
      --set teacher_base_urls="$url" --set mcp_server_url="$MCP_URL" \
      --set run_id="eval-$name-$s" "${gen_extra[@]}" >> "$ELOG/gen-$name-$s.log" 2>&1
    rc=$?
    elog "$name: $s rc=$rc ($(cat "$d/gen/$s/done.jsonl" 2>/dev/null | wc -l) done," \
      "$(cat "$d/gen/$s/failed.jsonl" 2>/dev/null | wc -l) failed)"
    [ "$rc" -eq 0 ] || failed="$failed $s"
  done
  stop_server "$pid"
  # rc 2 (policy down) / 3 (stopped) / crash: questions not run. Not scored:
  # they would count 0. The next eval job resumes them.
  [ -z "$failed" ] || { elog "$name: incomplete:$failed -> not scored"; return 1; }
  "$PY" -m mas_deepr_eden.sft.eval_ckpt score --config "$EVAL_CFG" --step-dir "$d" \
    --sft-output-dir "$EVAL_SFT_OUT" > "$ELOG/score-$name.log" 2>&1
  rc=$?; tail -3 "$ELOG/score-$name.log"
  return "$rc"
}

eval_worker() {  # eval_worker GPU: steps in order until none is left
  EVAL_WORKER=$1
  local d progress rc
  while ! stopping; do
    progress=0
    for d in $(list_steps "$EVAL_SFT_OUT"); do
      stopping && break
      step_needs_eval "$d" || continue
      lock_step "$d" || continue
      step_needs_eval "$d" || { unlock_step "$d"; continue; }   # done meanwhile
      eval_step "$d" "$1"; rc=$?
      unlock_step "$d"
      case $rc in
        0) elog "$(basename "$d"): scored"; progress=1 ;;
        2) elog "$(basename "$d"): SUSPECT (tool server broke) -> stopping this worker"; return 2 ;;
        *) elog "$(basename "$d"): not scored (rc=$rc)" ;;
      esac
    done
    [ "$progress" -eq 1 ] || break   # a pass without progress: nothing left we can do
  done
}

# -- judge phase --------------------------------------------------------------

grade_all() {  # grade_all GPU -> 0 = every scored step graded
  local d todo=() attn url pid failed=0
  for d in $(list_steps "$EVAL_SFT_OUT"); do step_needs_grade "$d" && todo+=("$d"); done
  [ ${#todo[@]} -gt 0 ] || { elog "judge: nothing to grade"; return 0; }
  local cached=$JUDGE_HF_HOME/hub/models--${JUDGE_MODEL/\//--}
  local free_gb; free_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)
  if [ ! -d "$cached/snapshots" ] && [ "$free_gb" -lt "${JUDGE_MIN_FREE_GB:-80}" ]; then
    elog "judge: weights not on this node and /tmp has ${free_gb} GB < ${JUDGE_MIN_FREE_GB:-80} -> no grading"
    return 1
  fi
  attn=$(cat "$REPO/runs/vllm_backend_gptoss" 2>/dev/null)
  [ -n "$attn" ] && [ "$attn" != default ] && attn="--attention-backend $attn" || attn=""
  elog "judge: ${#todo[@]} steps to grade; serving $JUDGE_MODEL"
  # shellcheck disable=SC2086
  HF_HOME=$JUDGE_HF_HOME serve judge "$JUDGE_MODEL" "$1" 3600 --max-model-len 65536 \
    --gpu-memory-utilization 0.92 $attn || return 1
  url=$SERVE_URL; pid=$SERVE_PID
  "$PY" -m mas_deepr_eden.sft.preflight --out "$ELOG/preflight.jsonl" chat --url "$url" \
    --model "$JUDGE_MODEL" || { stop_server "$pid"; return 1; }
  for d in "${todo[@]}"; do
    stopping && break
    lock_step "$d" || continue
    elog "judge: grading $(basename "$d")"
    if "$PY" -m mas_deepr_eden.sft.eval_ckpt grade --config "$EVAL_CFG" --step-dir "$d" \
        --sft-output-dir "$EVAL_SFT_OUT" --judge judge_base_url="$url" \
        --judge judge_model="$JUDGE_MODEL" --judge judge_self_hosted=true \
        > "$ELOG/grade-$(basename "$d").log" 2>&1; then
      elog "judge: $(basename "$d") graded"
    else
      elog "judge: $(basename "$d") NOT graded (see grade-$(basename "$d").log)"
      tail -5 "$ELOG/grade-$(basename "$d").log"; failed=1
    fi
    unlock_step "$d"
  done
  stop_server "$pid"
  return "$failed"
}

# -- main ---------------------------------------------------------------------

eval_stop() {  # USR1 (15 min before the time limit) / TERM
  elog "stop requested: finishing in-flight questions, nothing new starts"
  touch "$EVAL_STOP_FILE"
  local f; for f in "$LOCAL"/gen-*.pid; do [ -f "$f" ] && kill -USR1 "$(cat "$f")" 2>/dev/null; done
}

eval_all() {  # eval_all SFT_OUT [GPU...] (default: the job's GPUs)
  EVAL_SFT_OUT=$1; shift
  if [ -n "${MODEL_PROFILE:-${TASK_PROFILE:-}}" ] && [ -f "${SRC:-$REPO}/jobs/sft/_profile.sh" ]; then
    . "${SRC:-$REPO}/jobs/sft/_profile.sh"
    load_profile_vars "${MODEL_PROFILE:-${TASK_PROFILE:-}}" || return 1
    THINKING=${THINKING:-$PROFILE_THINKING}
    REASONING_PARSER=${REASONING_PARSER:-$PROFILE_REASONING_PARSER}
    DISABLE_THINKING_IN_REQUEST=${DISABLE_THINKING_IN_REQUEST:-$PROFILE_DISABLE_THINKING_IN_REQUEST}
    CHAT_TEMPLATE=${CHAT_TEMPLATE:-$PROFILE_CHAT_TEMPLATE}
    EVAL_TP=${EVAL_TP:-$PROFILE_TP}
    EVAL_MAX_LEN=${EVAL_MAX_LEN:-$PROFILE_MAX_MODEL_LEN}
    EVAL_GPU_MEM_UTIL=${EVAL_GPU_MEM_UTIL:-$PROFILE_GPU_MEM_UTIL}
    EVAL_TOOL_PARSER=${EVAL_TOOL_PARSER:-$PROFILE_TOOL_PARSER}
    EVAL_TEMPERATURE=${EVAL_TEMPERATURE:-$PROFILE_TEMPERATURE}
    EVAL_TOP_P=${EVAL_TOP_P:-$PROFILE_TOP_P}
    EVAL_MAX_TOKENS=${EVAL_MAX_TOKENS:-$PROFILE_MAX_COMPLETION_LEN}
    EVAL_TOP_K=${EVAL_TOP_K:-${PROFILE_TOP_K:-}}
    EVAL_MIN_P=${EVAL_MIN_P:-${PROFILE_MIN_P:-}}
    EVAL_PRESENCE_PENALTY=${EVAL_PRESENCE_PENALTY:-${PROFILE_PRESENCE_PENALTY:-}}
  fi
  local gpus=("$@") pids=() rc=0 g missing=()
  [ ${#gpus[@]} -gt 0 ] || IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-0}"
  rm -f "$EVAL_STOP_FILE"
  elog "eval_all $EVAL_SFT_OUT on gpus ${gpus[*]} sets=[$EVAL_SETS] val=$VAL_RECORDS" \
    "$([ -s "$VAL_RECORDS" ] || echo '(missing: no probe yet)')"
  for s in $EVAL_SETS; do missing+=("$REPO/runs/data/eval/$s.jsonl"); done
  "$PY" -m mas_deepr_eden.sft.preflight --out "$ELOG/preflight.jsonl" files \
    "${missing[@]}" "$EVAL_CFG" "$EVAL_GEN_CFG" || return 1
  ensure_mcp || { elog "MCP tools not working -> abort before any GPU work"; return 1; }
  for g in "${gpus[@]}"; do eval_worker "$g" & pids+=($!); done
  for g in "${pids[@]}"; do
    while true; do wait "$g"; local r=$?; kill -0 "$g" 2>/dev/null || break; done
    [ "$r" -eq 0 ] || rc=$r
  done
  stop_server "${MCP_PID:-}"
  if [ "$EVAL_GRADE" = 1 ] && ! stopping; then EVAL_WORKER=${gpus[0]} grade_all "${gpus[0]}" || rc=1; fi
  if [ -f "$EVAL_SFT_OUT/wandb_run.json" ]; then
    "$PY" -m mas_deepr_eden.sft.eval_ckpt log --config "$EVAL_CFG" \
      --eval-root "$EVAL_SFT_OUT/evals" --sft-output-dir "$EVAL_SFT_OUT" || true
  fi
  "$PY" -m mas_deepr_eden.sft.eval_ckpt prune --config "$EVAL_CFG" \
    --eval-root "$EVAL_SFT_OUT/evals" || true
  "$PY" -m mas_deepr_eden.sft.eval_ckpt summary --eval-root "$EVAL_SFT_OUT/evals" || true
  local left=0 ungraded=0
  for d in $(list_steps "$EVAL_SFT_OUT"); do
    step_needs_eval "$d" && left=$((left + 1))
    step_needs_grade "$d" && ungraded=$((ungraded + 1))
  done
  elog "done: $left steps still to evaluate, $ungraded to grade"
  [ "$left" -eq 0 ] || rc=1
  return "$rc"
}
