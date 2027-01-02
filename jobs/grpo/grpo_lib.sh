# Production GRPO resilience library for Eden (mirrors jobs/sft/train_lib.sh).
# Sourced by production GRPO runners (Milestone 3.4) after setting RUN and
# sourcing jobs/sft/_common.sh.
#
# Provides every battle-tested Eden guardrail from our SFT runs:
#   - Atomic cross-node RUN_LOCK with heartbeat & stale takeover
#   - Persistent events.log across chained 24h W4 jobs
#   - Node-local MCP tool server + persistent SQLite cache + 3-min stall watchdog
#   - Lustre checkpoint + rubric_buffer.json + judge_cache.sqlite restore/mirror
#   - Eval snapshot export (evals/step-N/READY + HF_MODEL_REPO) matching eval_lib.sh
#   - Best-effort off-cluster HF backup via mas_deepr_eden.sft.hf_backup

SRC=${SRC:-${CODE:-$REPO}}
GRPO_RUN=${GRPO_RUN:-${RUN:-grpo-qwen3-8b-think}}
HOME_OUT=${HOME_OUT:-$REPO/runs/grpo/$GRPO_RUN}
NODE_OUT=${NODE_OUT:-/tmp/$USER-grpo/$GRPO_RUN}
LOCK_LIVE_S=${LOCK_LIVE_S:-300}
LOCK_STALE_S=${LOCK_STALE_S:-900}
LOCK_BEAT_S=${LOCK_BEAT_S:-60}
CKPT_QUIET_S=${CKPT_QUIET_S:-60}
GRPO_WATCHDOG_POLL_S=${GRPO_WATCHDOG_POLL_S:-60}
GRPO_MCP_STALL_DUMP_S=${GRPO_MCP_STALL_DUMP_S:-180}
GRPO_MCP_STALL_RESTART_S=${GRPO_MCP_STALL_RESTART_S:-360}
HF_MODEL_REPO=${HF_MODEL_REPO:-${HF_BACKUP_REPO:+${HF_BACKUP_REPO%%/*}/$GRPO_RUN}}

GRPO_LOCK_HB=""
GRPO_LOCK_HELD=0
GRPO_MCP_PID=""
GRPO_WATCHDOG_PID=""
GRPO_MCP_PY=""
GRPO_MCP_DIR=""
GRPO_MCP_PORT=""
GRPO_MCP_LOG=""
GRPO_MCP_STACK_LOG=""
GRPO_MCP_PID_FILE=""
GRPO_MCP_PROBE_TIMEOUT_S=${GRPO_MCP_PROBE_TIMEOUT_S:-30}

_grpo_mtime() {  # cross-platform mtime (Linux GNU stat + macOS BSD stat)
  stat -c %Y "$1" 2>/dev/null || stat -f %m "$1" 2>/dev/null || echo 0
}

_grpo_timeout() {  # _grpo_timeout SECONDS CMD...
  local sec=$1; shift
  if command -v timeout >/dev/null 2>&1; then
    timeout -s KILL "$sec" "$@"
  else
    "$@"
  fi
}

_grpo_line_count() {
  [ -f "$1" ] && wc -l < "$1" | tr -dc '0-9' || echo 0
}

_grpo_ckpt_step() {  # .../checkpoint-50 -> 50 (else 0)
  local base
  base=$(basename "${1:-}")
  case "$base" in
    checkpoint-[0-9]*) echo "${base#checkpoint-}" ;;
    *) echo 0 ;;
  esac
}

_grpo_file_step() {  # read integer step from <file>.step (else 0)
  local sf="${1}.step" v=""
  [ -s "$sf" ] && v=$(tr -dc '0-9' < "$sf" 2>/dev/null)
  echo "${v:-0}"
}

_grpo_status_updated() {  # integer "updated" epoch seconds from status.json (else 0)
  [ -s "$1" ] || { echo 0; return 0; }
  local py_bin=${GRPO_PY:-python3}
  "$py_bin" - "$1" <<'PY' 2>/dev/null || echo 0
import json, sys
try:
    print(max(0, int(float(json.load(open(sys.argv[1], encoding="utf-8")).get("updated", 0)))))
except Exception:
    print(0)
PY
}

_grpo_status_step() {  # read integer step from status.json (else 0)
  [ -s "$1" ] || { echo 0; return 0; }
  local py_bin=${GRPO_PY:-python3}
  "$py_bin" - "$1" <<'PY' 2>/dev/null || echo 0
import json, sys
try:
    s = int(json.load(open(sys.argv[1], encoding="utf-8")).get("step", 0))
    print(max(0, s))
except Exception:
    print(0)
PY
}

_grpo_max_int() {
  local m=0 v
  for v in "$@"; do
    v=${v:-0}
    [ "$v" -gt "$m" ] 2>/dev/null && m=$v
  done
  echo "$m"
}

_grpo_sqlite_backup() {  # _grpo_sqlite_backup SRC_DB DST_DB (WAL-safe atomic snapshot)
  local src=$1 dst=$2 py_bin=${GRPO_PY:-python3}
  [ -s "$src" ] || return 0
  mkdir -p "$(dirname "$dst")" "$NODE_OUT"
  local tmp="$NODE_OUT/.bak-$(basename "$src").$$"
  rm -f "$tmp"
  "$py_bin" - "$src" "$tmp" <<'PY' || { rm -f "$tmp"; return 1; }
import sqlite3, sys
src_conn = sqlite3.connect(sys.argv[1], timeout=30.0)
dst_conn = sqlite3.connect(sys.argv[2])
try:
    src_conn.backup(dst_conn)
finally:
    dst_conn.close()
    src_conn.close()
PY
  _grpo_timeout 300 rsync -aI "$tmp" "$dst" 2>/dev/null
  local rc=$?
  rm -f "$tmp"
  return "$rc"
}

grpo_install_trl() {  # grpo_install_trl VENV_DIR: vLLM + TRL + learner deps (production + probe)
  uv pip install -q --python "$1/bin/python" "$VLLM_SPEC" "$VLLM_EXTRA" "${GRPO_TRL_SPEC:-trl==1.20.0}" \
    accelerate "transformers[kernels]" peft bitsandbytes || return 1
  "$1/bin/python" -c "import trl, vllm; print('trl', trl.__version__, 'vllm', vllm.__version__)"
}

grpo_accelerate_args() {  # grpo_accelerate_args MODE NPROC OUT_DIR PY -> array GRPO_ACC
  # several learners (fsdp2, fsdp2_offload, bnb8bit): FSDP2 from an accelerate
  # config file (offload for fsdp2_offload); --multi_gpu would be plain DDP
  # (memory probe 2026-12-29: 8B OOM at step 1). One learner (W2 LoRA): bf16.
  local mode=$1 nproc=$2 out=$3 py=$4 off=False
  GRPO_ACC=(--num_processes "$nproc" --main_process_port "$(free_port)")
  if [ "$nproc" -gt 1 ]; then
    [ "$mode" = fsdp2_offload ] && off=True
    "$py" -c "from mas_deepr_eden.grpo.runner_core import fsdp2_accelerate_yaml as y; \
print(y(num_processes=$nproc, offload_params=$off), end='')" > "$out/accelerate_fsdp2.yaml" || return 1
    GRPO_ACC+=(--config_file "$out/accelerate_fsdp2.yaml")
  else
    GRPO_ACC+=(--mixed_precision bf16)
  fi
}

grpo_log() { echo "$(date +%F' '%T) [grpo $GRPO_RUN] $*"; }

grpo_event() {
  grpo_log "$*"
  mkdir -p "$HOME_OUT"
  echo "$(date +%F' '%T) job=${SLURM_JOB_ID:-manual} node=$(hostname) $*" \
    >> "$HOME_OUT/events.log" 2>/dev/null || true
}

# -- 1. Atomic cross-node run lock (exact train_lib.sh contract) --------------

grpo_run_lock() {
  mkdir -p "$HOME_OUT"
  local L=$HOME_OUT/RUN_LOCK hb age
  while ! mkdir "$L" 2>/dev/null; do
    hb=$(_grpo_mtime "$L/heartbeat")
    [ "$hb" = 0 ] && hb=$(_grpo_mtime "$L")
    age=$(( $(date +%s) - hb ))
    if [ "$age" -lt "$LOCK_LIVE_S" ]; then
      grpo_event "run lock held by $(cat "$L/owner" 2>/dev/null || echo ?) (hb ${age}s): exiting"
      return 1
    elif [ "$age" -ge "$LOCK_STALE_S" ]; then
      grpo_event "stale run lock (hb ${age}s): taking over"
      mv "$L" "$L.stale.${SLURM_JOB_ID:-$$}" 2>/dev/null && rm -rf "$L.stale.${SLURM_JOB_ID:-$$}"
      mkdir "$L" 2>/dev/null && break
      grpo_event "lost run-lock race: exiting"
      return 1
    fi
    grpo_log "run lock heartbeat ${age}s old: waiting"
    sleep 30
  done
  echo "job=${SLURM_JOB_ID:-manual} node=$(hostname) since=$(date +%F' '%T)" > "$L/owner"
  touch "$L/heartbeat"
  ( while sleep "$LOCK_BEAT_S"; do touch "$L/heartbeat" 2>/dev/null; done ) &
  GRPO_LOCK_HB=$!
  GRPO_LOCK_HELD=1
  return 0
}

grpo_run_unlock() {
  [ "${GRPO_LOCK_HELD:-0}" = 1 ] || return 0
  kill "${GRPO_LOCK_HB:-}" 2>/dev/null || true
  wait "${GRPO_LOCK_HB:-}" 2>/dev/null || true
  grep -q "^job=${SLURM_JOB_ID:-manual} " "$HOME_OUT/RUN_LOCK/owner" 2>/dev/null \
    && rm -rf "$HOME_OUT/RUN_LOCK"
  GRPO_LOCK_HELD=0
}

# -- 2. MCP server + persistent SQLite cache + stall-restarting watchdog ------

_grpo_launch_mcp() {  # _grpo_launch_mcp PY_BIN MAS_DIR PORT LOG_FILE STACK_LOG PID_FILE
  local py_bin=$1 mas_dir=$2 mcp_port=$3 mcp_log=$4 stack_log=$5 pid_file=$6
  # Register SIGUSR2 faulthandler to a SEPARATE stack_log so dumping stacks
  # never touches mcp_log's mtime (otherwise a hung server resets its own timer).
  (cd "$mas_dir" && exec "$py_bin" -c \
    "import faulthandler, runpy, signal, sys; _sf = open(sys.argv[1], 'a', buffering=1); faulthandler.register(signal.SIGUSR2, file=_sf, all_threads=True); sys.argv = sys.argv[2:]; runpy.run_path(sys.argv[0], run_name='__main__')" \
    "$stack_log" scripts/run_mcp_server.py --transport http --host 127.0.0.1 --port "$mcp_port") \
    >> "$mcp_log" 2>&1 &
  GRPO_MCP_PID=$!
  echo "$GRPO_MCP_PID" > "$pid_file"
}

_grpo_probe_mcp() {  # _grpo_probe_mcp PY_BIN -> 0 iff live MCP server answers preflight
  local py_bin=${1:-${GRPO_MCP_PY:-${GRPO_PY:-python3}}}
  [ -n "${MAS_MCP_SERVER_URL:-}" ] || return 1
  PYTHONPATH="$SRC/src${PYTHONPATH:+:$PYTHONPATH}" _grpo_timeout "$GRPO_MCP_PROBE_TIMEOUT_S" \
    "$py_bin" -m mas_deepr_eden.sft.preflight mcp --url "$MAS_MCP_SERVER_URL" >/dev/null 2>&1
}

grpo_ensure_mcp() {  # probe MCP; restart on same port if failing
  local py_bin=${1:-${GRPO_MCP_PY:-${GRPO_PY:-python3}}}
  if _grpo_probe_mcp "$py_bin"; then
    return 0
  fi
  [ -n "$GRPO_MCP_DIR" ] && [ -n "$GRPO_MCP_PORT" ] || return 1
  local cur_pid=""
  [ -s "$GRPO_MCP_PID_FILE" ] && cur_pid=$(cat "$GRPO_MCP_PID_FILE" 2>/dev/null || true)
  cur_pid=${cur_pid:-$GRPO_MCP_PID}
  if [ -n "$cur_pid" ]; then
    grpo_event "MCP preflight failed -> restarting pid=$cur_pid on port $GRPO_MCP_PORT"
    kill "$cur_pid" 2>/dev/null || true
    sleep 2
    kill -9 "$cur_pid" 2>/dev/null || true
  fi
  _grpo_launch_mcp "$py_bin" "$GRPO_MCP_DIR" "$GRPO_MCP_PORT" "$GRPO_MCP_LOG" \
    "$GRPO_MCP_STACK_LOG" "$GRPO_MCP_PID_FILE"
  sleep "${GRPO_MCP_BOOT_S:-20}"
  kill -0 "$GRPO_MCP_PID" 2>/dev/null || return 1
  PYTHONPATH="$SRC/src${PYTHONPATH:+:$PYTHONPATH}" "$py_bin" \
    -m mas_deepr_eden.sft.preflight --out "$HOME_OUT/preflight.jsonl" mcp \
    --url "$MAS_MCP_SERVER_URL"
}

grpo_start_mcp_with_watchdog() {  # grpo_start_mcp_with_watchdog PY_BIN MAS_DIR LOG_DIR
  local py_bin=$1 mas_dir=$2 log_dir=$3
  mkdir -p "$log_dir" "$NODE_OUT"
  local mcp_port mcp_log stack_log stall_log pid_file
  mcp_port=$(free_port)
  mcp_log="$log_dir/mcp-${SLURM_JOB_ID:-manual}.log"
  stack_log="$log_dir/mcp-stacks-${SLURM_JOB_ID:-manual}.log"
  stall_log="$log_dir/mcp-stall-${SLURM_JOB_ID:-manual}.log"
  pid_file="$NODE_OUT/mcp.pid"

  GRPO_MCP_PY=$py_bin
  GRPO_MCP_DIR=$mas_dir
  GRPO_MCP_PORT=$mcp_port
  GRPO_MCP_LOG=$mcp_log
  GRPO_MCP_STACK_LOG=$stack_log
  GRPO_MCP_PID_FILE=$pid_file

  # Persistent SQLite web/search cache on node-local /tmp, seeded from Lustre resume/.
  # mas-deepr reads MAS_CACHE_DB (Settings.cache_db).
  export MAS_CACHE_DB="$NODE_OUT/mcp_cache.sqlite"
  if [ ! -s "$MAS_CACHE_DB" ] && [ -s "$HOME_OUT/resume/mcp_cache.sqlite" ]; then
    rm -f "${MAS_CACHE_DB}-wal" "${MAS_CACHE_DB}-shm"
    cp "$HOME_OUT/resume/mcp_cache.sqlite" "$MAS_CACHE_DB" 2>/dev/null || true
  fi

  _grpo_launch_mcp "$py_bin" "$mas_dir" "$mcp_port" "$mcp_log" "$stack_log" "$pid_file"
  sleep "${GRPO_MCP_BOOT_S:-20}"
  kill -0 "$GRPO_MCP_PID" 2>/dev/null || {
    grpo_event "MCP server died at startup"
    tail -30 "$mcp_log" 2>/dev/null || true
    return 1
  }
  export MAS_MCP_SERVER_URL="http://127.0.0.1:$mcp_port/mcp"
  export MAS_MCP_TRANSPORT=http
  export MAS_MCP_ENABLED_TOOLS=${MAS_MCP_ENABLED_TOOLS:-wikipedia_search,fetch_page,semantic_scholar_search,pubmed_search}

  # Preflight live MCP tools before spending GPU time.
  PYTHONPATH="$SRC/src${PYTHONPATH:+:$PYTHONPATH}" "$py_bin" \
    -m mas_deepr_eden.sft.preflight --out "$HOME_OUT/preflight.jsonl" mcp \
    --url "$MAS_MCP_SERVER_URL" || {
      grpo_event "MCP preflight failed"
      return 1
    }

  # Stall & crash watchdog:
  #   - process dead -> immediate restart on same port
  #   - silent > GRPO_MCP_STALL_DUMP_S (180s) -> SIGUSR2 stack dump to separate stack_log
  #   - still silent > GRPO_MCP_STALL_RESTART_S (360s) -> probe first:
  #       probe OK  -> healthy idle server, do NOT kill
  #       probe FAIL -> genuinely hung, kill & restart on same port
  ( dumped=0
    while sleep "$GRPO_WATCHDOG_POLL_S"; do
      cur_pid=$(cat "$pid_file" 2>/dev/null || echo "$GRPO_MCP_PID")
      if [ -z "$cur_pid" ] || ! kill -0 "$cur_pid" 2>/dev/null; then
        echo "MCP pid=${cur_pid:-?} dead at $(date +%T): restarting on port $mcp_port" >> "$stall_log"
        grpo_event "MCP watchdog: pid=${cur_pid:-?} died -> restarting on port $mcp_port"
        _grpo_launch_mcp "$py_bin" "$mas_dir" "$mcp_port" "$mcp_log" "$stack_log" "$pid_file"
        dumped=0
        continue
      fi
      [ -f "$mcp_log" ] || continue
      age=$(( $(date +%s) - $(_grpo_mtime "$mcp_log") ))
      if [ "$age" -gt "$GRPO_MCP_STALL_RESTART_S" ] && [ "$dumped" = 1 ]; then
        if _grpo_probe_mcp "$py_bin"; then
          echo "MCP log silent ${age}s at $(date +%T): probe OK (healthy idle), keeping pid=$cur_pid" >> "$stall_log"
          touch "$mcp_log" 2>/dev/null || true
          dumped=0
          continue
        fi
        echo "MCP log still silent ${age}s and probe FAILED at $(date +%T): restarting pid=$cur_pid" >> "$stall_log"
        grpo_event "MCP watchdog: stalled ${age}s (probe failed) -> restarting pid=$cur_pid on port $mcp_port"
        kill "$cur_pid" 2>/dev/null || true
        sleep 2
        kill -9 "$cur_pid" 2>/dev/null || true
        _grpo_launch_mcp "$py_bin" "$mas_dir" "$mcp_port" "$mcp_log" "$stack_log" "$pid_file"
        touch "$mcp_log" 2>/dev/null || true
        dumped=0
      elif [ "$age" -gt "$GRPO_MCP_STALL_DUMP_S" ] && [ "$dumped" = 0 ]; then
        echo "MCP log silent ${age}s at $(date +%T): dumping stacks -> $stack_log" >> "$stall_log"
        kill -USR2 "$cur_pid" 2>/dev/null || true
        dumped=1
      elif [ "$age" -le "$GRPO_MCP_STALL_DUMP_S" ]; then
        dumped=0
      fi
    done ) &
  GRPO_WATCHDOG_PID=$!
  grpo_event "MCP up at $MAS_MCP_SERVER_URL (cache=$MAS_CACHE_DB)"
  return 0
}

_grpo_alive() {  # _grpo_alive PID: running (an exited, unreaped child is not)
  local s
  s=$(ps -o stat= -p "$1" 2>/dev/null | tr -d ' ') || return 1
  case $s in ''|Z*) return 1 ;; esac
}

grpo_stop_mcp() {
  kill "${GRPO_WATCHDOG_PID:-}" 2>/dev/null || true
  wait "${GRPO_WATCHDOG_PID:-}" 2>/dev/null || true
  local cur_pid=""
  if [ -n "${GRPO_MCP_PID_FILE:-}" ] && [ -s "$GRPO_MCP_PID_FILE" ]; then
    cur_pid=$(cat "$GRPO_MCP_PID_FILE" 2>/dev/null || true)
    rm -f "$GRPO_MCP_PID_FILE"
  fi
  local i
  for p in "$cur_pid" "${GRPO_MCP_PID:-}"; do
    [ -n "$p" ] || continue
    kill "$p" 2>/dev/null || true
    for i in $(seq 20); do _grpo_alive "$p" || break; sleep 0.5; done
    _grpo_alive "$p" && kill -9 "$p" 2>/dev/null   # hung server (10 s): never block the job end
    wait "$p" 2>/dev/null || true
  done
  GRPO_WATCHDOG_PID=""
  GRPO_MCP_PID=""
}

# -- 3. State restore & Lustre mirroring (checkpoints + rubrics + caches) -----

grpo_ckpt_complete() {  # grpo_ckpt_complete CKPT_DIR [quiet]
  # Marker file (COMPLETE or trainer_state.json) is sufficient for restore,
  # resume, and final mirror at job stop. Pass "quiet" ONLY from the background
  # periodic mirror during active training so in-flight writes settle for
  # CKPT_QUIET_S seconds before copying.
  local d=$1 mode=${2:-} marker=""
  [ -n "$d" ] && [ -d "$d" ] || return 1
  if [ -f "$d/COMPLETE" ]; then
    marker="$d/COMPLETE"
  elif [ -f "$d/trainer_state.json" ]; then
    marker="$d/trainer_state.json"
  else
    return 1
  fi
  if [ "$mode" = "quiet" ]; then
    local age=$(( $(date +%s) - $(_grpo_mtime "$marker") ))
    [ "$age" -ge "${CKPT_QUIET_S:-60}" ]
  fi
}

grpo_prune_cut_checkpoints() {  # remove incomplete checkpoint-* saves before resume
  local dir=${1:-$NODE_OUT} c
  for c in "$dir"/checkpoint-*; do
    [ -d "$c" ] || continue
    case "$c" in
      *.part)
        grpo_event "removing partial $(basename "$c")"
        rm -rf "$c"
        continue
        ;;
    esac
    if [ ! -f "$c/trainer_state.json" ] && [ ! -f "$c/COMPLETE" ]; then
      grpo_event "removing incomplete $(basename "$c") (save was cut)"
      rm -rf "$c"
    fi
  done
}

grpo_latest_ckpt() {  # grpo_latest_ckpt DIR [COMPLETE|quiet] -> newest complete checkpoint-*
  local dir=$1 mode=${2:-} candidates c
  candidates=$(ls -d "$dir"/checkpoint-* 2>/dev/null | grep -v '\.part$' | sort -Vr || true)
  for c in $candidates; do
    [ -d "$c" ] || continue
    if [ "$mode" = "COMPLETE" ]; then
      [ -f "$c/COMPLETE" ] && { echo "$c"; return 0; }
    elif [ "$mode" = "quiet" ]; then
      grpo_ckpt_complete "$c" quiet && { echo "$c"; return 0; }
    else
      grpo_ckpt_complete "$c" && { echo "$c"; return 0; }
    fi
  done
  return 0
}

grpo_restore_state() {
  mkdir -p "$NODE_OUT" "$HOME_OUT/resume" "$HOME_OUT/evals"
  # 1. Remove any cut/incomplete checkpoint saves on this node first.
  grpo_prune_cut_checkpoints "$NODE_OUT"

  # 2. Restore newest complete checkpoint + step-matched rubric buffer from home.
  # Marker check only (no quiet wait): a node checkpoint saved 20s before stop
  # is valid and must NEVER be deleted or rolled back to an older home copy.
  local hc nc hs ns
  hc=$(grpo_latest_ckpt "$HOME_OUT/resume" COMPLETE)
  nc=$(grpo_latest_ckpt "$NODE_OUT")
  hs=$(_grpo_ckpt_step "$hc")
  ns=$(_grpo_ckpt_step "$nc")

  if [ -n "$hc" ] && [ "$hs" -gt "$ns" ]; then
    if [ -n "$nc" ]; then
      grpo_event "node has $(basename "$nc"), home has newer $(basename "$hc"): replacing older node checkpoints"
      local old_c old_s
      for old_c in "$NODE_OUT"/checkpoint-*; do
        [ -d "$old_c" ] || continue
        old_s=$(_grpo_ckpt_step "$old_c")
        [ "$old_s" -lt "$hs" ] && rm -rf "$old_c"
      done
    fi
    grpo_event "restoring $(basename "$hc") from home -> node"
    rm -rf "$NODE_OUT/.restore"
    cp -r "$hc" "$NODE_OUT/.restore" && mv "$NODE_OUT/.restore" "$NODE_OUT/$(basename "$hc")" \
      || { rm -rf "$NODE_OUT/.restore"; grpo_event "checkpoint restore FAILED"; return 1; }
    # Restore rubric_buffer.json locked to the restored checkpoint step.
    if [ -s "$hc/rubric_buffer.json" ]; then
      cp "$hc/rubric_buffer.json" "$NODE_OUT/rubric_buffer.json"
      echo "$hs" > "$NODE_OUT/rubric_buffer.json.step"
    elif [ -s "$HOME_OUT/resume/rubric_buffer.json" ]; then
      cp "$HOME_OUT/resume/rubric_buffer.json" "$NODE_OUT/rubric_buffer.json"
      echo "$hs" > "$NODE_OUT/rubric_buffer.json.step"
    fi
    ns=$hs
  elif [ -n "$hc" ]; then
    grpo_log "node checkpoint $(basename "$nc") >= home $(basename "$hc")"
  fi

  # Also sync rubric_buffer.json when home's recorded step exceeds node's step
  # (e.g. step-25 rubric state without a checkpoint, or fresh node).
  local home_rb_step node_rb_step
  home_rb_step=$(_grpo_max_int "$hs" "$(_grpo_file_step "$HOME_OUT/resume/rubric_buffer.json")")
  node_rb_step=$(_grpo_max_int "$ns" "$(_grpo_file_step "$NODE_OUT/rubric_buffer.json")")
  if [ -s "$HOME_OUT/resume/rubric_buffer.json" ]; then
    if [ ! -s "$NODE_OUT/rubric_buffer.json" ] || [ "$home_rb_step" -gt "$node_rb_step" ]; then
      cp "$HOME_OUT/resume/rubric_buffer.json" "$NODE_OUT/rubric_buffer.json" 2>/dev/null || true
      echo "$home_rb_step" > "$NODE_OUT/rubric_buffer.json.step"
    fi
  fi

  # 3. Restore SQLite caches (clean stale WAL/SHM before replacing).
  local f
  for f in judge_cache.sqlite mcp_cache.sqlite; do
    if [ -s "$HOME_OUT/resume/$f" ] && [ ! -s "$NODE_OUT/$f" ]; then
      rm -f "$NODE_OUT/${f}-wal" "$NODE_OUT/${f}-shm"
      cp "$HOME_OUT/resume/$f" "$NODE_OUT/$f" 2>/dev/null || true
    fi
  done

  # 4. Restore append-only telemetry from $HOME_OUT/$f (same path as mirror)
  # whenever home has more lines than node, so node switches never lose history.
  local h_lines n_lines
  for f in step_metrics.jsonl progress.tsv rollouts.jsonl requests.jsonl; do
    if [ -s "$HOME_OUT/$f" ]; then
      h_lines=$(_grpo_line_count "$HOME_OUT/$f")
      n_lines=$(_grpo_line_count "$NODE_OUT/$f")
      if [ "$h_lines" -gt "$n_lines" ]; then
        cp "$HOME_OUT/$f" "$NODE_OUT/$f" 2>/dev/null || true
      fi
    fi
  done
  if [ -s "$HOME_OUT/status.json" ]; then
    local h_st n_st
    h_st=$(_grpo_status_step "$HOME_OUT/status.json")
    n_st=$(_grpo_status_step "$NODE_OUT/status.json")
    if [ ! -s "$NODE_OUT/status.json" ] || [ "$h_st" -gt "$n_st" ]; then
      cp "$HOME_OUT/status.json" "$NODE_OUT/status.json" 2>/dev/null || true
    fi
  fi
  return 0
}

_grpo_home_free_mb() {  # MB left under the home quota; empty = unknown (no check)
  # GRPO_HOME_LIMIT_GB: the soft quota (Eden 12-29: 200 GiB soft / 220 hard; the
  # project quota's usage reads wrong while an OST is down, the user one works).
  if [ -n "${GRPO_FAKE_HOME_FREE_MB:-}" ]; then cat "$GRPO_FAKE_HOME_FREE_MB"; return 0; fi
  command -v lfs >/dev/null 2>&1 || return 0
  local used
  used=$(_grpo_timeout 60 lfs quota -q -u "$USER" "${GRPO_HOME_FS:-/mnt/evafs}" 2>/dev/null \
    | awk 'NR == 1 {gsub(/[^0-9]/, "", $2); print $2}')
  [[ $used =~ ^[0-9]+$ ]] || return 0
  echo $(( ${GRPO_HOME_LIMIT_GB:-200} * 1024 - used / 1024 ))
}

# Node disk room for full-weight checkpoints (memory probe 12-29: one 8B fsdp2
# checkpoint = 107 GiB; the trainer writes the new one before it deletes the
# oldest, so save_total_limit + 1 must fit beside our HF caches on node /tmp).
# Removes node dirs of finished GRPO runs, then evicts re-downloadable model
# caches (tmp_room.sh). 0 = room ok or not needed | other = still short.
grpo_newest_export() {  # grpo_newest_export HOME_OUT -> newest evals/step-N with READY + weights
  local d best="" bs=0 s
  for d in "$1"/evals/step-*; do
    s=${d##*-}
    [[ $s =~ ^[0-9]+$ ]] && [ -f "$d/READY" ] || continue
    compgen -G "$d/*.safetensors" > /dev/null || continue
    if [ "$s" -gt "$bs" ]; then bs=$s; best=$d; fi
  done
  echo "$best"
}

grpo_home_room() {  # home quota: resume copies of OTHER finished GRPO runs (DONE) are dead weight
  local d n
  for d in "$REPO"/runs/grpo/*/resume; do
    [ -d "$d" ] || continue
    n=$(basename "$(dirname "$d")")
    [ "$n" != "$GRPO_RUN" ] && [ -f "$REPO/runs/grpo/$n/DONE" ] || continue
    compgen -G "$d/checkpoint-*" > /dev/null || continue
    rm -rf "$d"/checkpoint-* && grpo_event "home room: removed resume copy of finished run $n"
  done
}

learner_stop_75() {  # learner_stop_75 LOG: 0 when the learner stopped on request and
  # torchrun's failure report lists exit 75 (+ only SIGTERM -15: torchrun ends the
  # other ranks once the first exits non-zero); torchrun maps that to rc 1.
  # Resume reads only complete checkpoints, so a cut save cannot be resumed.
  local log=$1 codes
  [ -f "$log" ] && grep -q "^GRPO stopped on request at step" "$log" || return 1
  codes=$(grep -oE "exitcode +: +-?[0-9]+" "$log" | grep -oE -- "-?[0-9]+$" | sort -u | tr '\n' ' ')
  case " $codes" in *" 75 "*) ;; *) return 1 ;; esac
  [ -z "$(printf '%s\n' $codes | grep -vxE -- '75|-15')" ]
}

grpo_node_room() {  # grpo_node_room MEMORY_MODE
  case "$1" in fsdp2|fsdp2_offload) ;; *) return 0 ;; esac
  local need base d n lim have=0 c
  # peak: save_total_limit checkpoints + the one being written (+ an eval
  # snapshot, 16 GB). This run's own complete checkpoints already on the node
  # count toward it (TRL rotates them): 12-31, a resume on stud-3 (139 GB free,
  # 1 checkpoint there, SFT checkpoint kept) asked for 230 GB and would fail.
  lim=${GRPO_SAVE_TOTAL_LIMIT:-2}
  for c in "$NODE_OUT"/checkpoint-*/; do
    [ -f "$c/trainer_state.json" ] && have=$((have + 1))
  done
  [ "$have" -gt "$lim" ] && have=$lim
  need=${GRPO_TMP_NEED_GB:-$(( (lim + 1 - have) * ${GRPO_CKPT_GB:-110} + ${GRPO_TMP_MARGIN_GB:-20} ))}
  [ "$need" -gt 0 ] || return 0
  base=${GRPO_NODE_BASE:-/tmp/$USER-grpo}
  if [ "$(dirname "$NODE_OUT")" = "$base" ]; then
    for d in "$base"/*/; do
      [ -d "$d" ] || continue
      n=$(basename "$d")
      [ "$n" != "$GRPO_RUN" ] && [ -f "$REPO/runs/grpo/$n/DONE" ] || continue
      rm -rf "$d" && grpo_event "node room: removed node dir of finished run $n"
    done
  fi
  # SFT node dirs (LF output_dir: 1-2 full 107 GiB checkpoints) of runs whose
  # training is done and final model chosen: removed only once the user said so
  # (runs/sft/<run>/DELETE_OK, user 12-30); until then kept (HF caches go first)
  for d in "${GRPO_SFT_NODE_BASE:-/tmp/$USER-sft}"/*/; do
    [ -d "$d" ] || continue
    n=$(basename "$d")
    [ -f "$REPO/runs/sft/$n/TRAIN_DONE" ] && [ -s "$REPO/runs/sft/$n/FINAL_MODEL" ] || continue
    if [ ! -f "$REPO/runs/sft/$n/DELETE_OK" ]; then
      grpo_event "node room: SFT node dir of $n kept (no DELETE_OK yet)"
      continue
    fi
    rm -rf "$d" && grpo_event "node room: removed SFT node dir of finished run $n (DELETE_OK)"
  done
  NEED_GB=$need TMP_ROOM_DIR=$(dirname "$NODE_OUT") HF_HUB_CACHE=${HF_HOME:-/tmp/$USER-hf}/hub \
    EVICT_HF=${GRPO_TMP_EVICT_HF-QuantTrio/Qwen3-235B-A22B-Thinking-2507-AWQ openai/gpt-oss-120b} \
    bash "$SRC/jobs/sft/tmp_room.sh"
}

_grpo_export_reserve_mb() {  # _grpo_export_reserve_mb STEP: home MB this stage's exports after STEP need
  # exports: every GRPO_EVAL_EVERY steps (trainer) + the final model at GRPO_MAX_STEPS
  local s=${1:-0} e=${GRPO_EVAL_EVERY:-0} m=${GRPO_MAX_STEPS:-0} n=0
  [ -n "$s" ] || s=0
  if [ "$e" -gt 0 ]; then n=$(( m / e - s / e )); [ "$n" -lt 0 ] && n=0; fi
  local c cs   # snapshots on the node not yet exported (still being written)
  for c in "${NODE_OUT:-/nonexistent}"/eval-export/step-*; do
    cs=${c##*-}
    [ -d "$c" ] && [[ $cs =~ ^[0-9]+$ ]] && [ "$cs" -le "$s" ] \
      && [ ! -f "$HOME_OUT/evals/step-$cs/READY" ] && n=$((n + 1))
  done
  if [ ! -f "$HOME_OUT/evals/step-$m/READY" ] \
      && { [ "$e" -le 0 ] || [ $(( m % e )) -ne 0 ] || [ "$n" -eq 0 ]; }; then
    n=$((n + 1))
  fi
  echo $(( n * ${GRPO_EXPORT_MB:-16384} ))
}

grpo_mirror_state() {  # grpo_mirror_state [--quiet] [CKPT_DIR]
  # Pass --quiet from the background periodic watcher during active training so
  # freshly written checkpoints wait CKPT_QUIET_S seconds. Omit --quiet for the
  # final mirror at job stop so a recently finished checkpoint is never skipped.
  local ckpt_mode=""
  if [ "${1:-}" = "--quiet" ]; then
    ckpt_mode="quiet"
    shift
  fi
  mkdir -p "$HOME_OUT/resume"
  local ckpt=${1:-$(grpo_latest_ckpt "$NODE_OUT" "$ckpt_mode")}
  local hc node_step home_step
  hc=$(grpo_latest_ckpt "$HOME_OUT/resume" COMPLETE)
  node_step=$(_grpo_max_int \
    "$(_grpo_ckpt_step "$ckpt")" \
    "$(_grpo_file_step "$NODE_OUT/rubric_buffer.json")" \
    "$(_grpo_status_step "$NODE_OUT/status.json")")
  home_step=$(_grpo_max_int \
    "$(_grpo_ckpt_step "$hc")" \
    "$(_grpo_file_step "$HOME_OUT/resume/rubric_buffer.json")")

  # 1. Mirror rubric_buffer.json ONLY if node step >= home step.
  if [ -s "$NODE_OUT/rubric_buffer.json" ] && [ "$node_step" -ge "$home_step" ]; then
    if _grpo_timeout 300 rsync -aI "$NODE_OUT/rubric_buffer.json" \
        "$HOME_OUT/resume/rubric_buffer.json" 2>/dev/null; then
      echo "$node_step" > "$HOME_OUT/resume/rubric_buffer.json.step"
      echo "$node_step" > "$NODE_OUT/rubric_buffer.json.step"
    fi
  fi

  # 2. Mirror live WAL SQLite databases via sqlite3 backup API (never raw rsync).
  local f
  for f in judge_cache.sqlite mcp_cache.sqlite; do
    [ -s "$NODE_OUT/$f" ] && _grpo_sqlite_backup "$NODE_OUT/$f" "$HOME_OUT/resume/$f" || true
  done

  # 3. Mirror append-only telemetry to $HOME_OUT/$f ONLY when not shrinking home.
  local h_lines n_lines
  for f in progress.tsv step_metrics.jsonl rollouts.jsonl requests.jsonl; do
    if [ -s "$NODE_OUT/$f" ]; then
      n_lines=$(_grpo_line_count "$NODE_OUT/$f")
      h_lines=$(_grpo_line_count "$HOME_OUT/$f")
      if [ "$n_lines" -ge "$h_lines" ]; then
        _grpo_timeout 180 rsync -a "$NODE_OUT/$f" "$HOME_OUT/$f" 2>/dev/null || true
      fi
    fi
  done
  if [ -s "$NODE_OUT/status.json" ]; then
    local n_st h_st
    n_st=$(_grpo_status_step "$NODE_OUT/status.json")
    h_st=$(_grpo_status_step "$HOME_OUT/status.json")
    # after a resume from an older checkpoint the node step is below home's stale
    # step: a newer "updated" (written by this run's trainer) still wins
    if [ "$n_st" -ge "$h_st" ] || \
       [ "$(_grpo_status_updated "$NODE_OUT/status.json")" -gt "$(_grpo_status_updated "$HOME_OUT/status.json")" ]; then
      _grpo_timeout 180 rsync -aI "$NODE_OUT/status.json" "$HOME_OUT/status.json" 2>/dev/null || true
    fi
  fi

  # 4. Mirror newest COMPLETE checkpoint atomically (never mirror a cut or older save!).
  [ -n "$ckpt" ] && grpo_ckpt_complete "$ckpt" "$ckpt_mode" || return 0
  local ckpt_step home_ckpt_step
  ckpt_step=$(_grpo_ckpt_step "$ckpt")
  home_ckpt_step=$(_grpo_ckpt_step "$hc")
  [ "$ckpt_step" -gt "$home_ckpt_step" ] || return 0
  local n; n=$(basename "$ckpt")
  [ -f "$HOME_OUT/resume/$n/COMPLETE" ] && return 0
  rm -rf "$HOME_OUT/resume/$n.part"
  # home quota: the new copy must fit, counting the older copies it replaces;
  # if it fits only without them they go first (the node keeps the newest);
  # if not even then, keep the older copy and skip (one event per checkpoint).
  # The exports still to come (evals/step-N, read by tracking/final evals and
  # the next stage) have priority: their room is reserved first.
  local need_mb free_mb old_mb=0 o reserve_mb
  reserve_mb=$(_grpo_export_reserve_mb "$ckpt_step")
  need_mb=$(( $(du -sm "$ckpt" | cut -f1) + ${GRPO_MIRROR_MARGIN_MB:-5120} + reserve_mb ))
  free_mb=$(_grpo_home_free_mb)
  if [ -n "$free_mb" ] && [ "$free_mb" -lt "$need_mb" ]; then
    for o in "$HOME_OUT"/resume/checkpoint-*; do
      [ -d "$o" ] && old_mb=$(( old_mb + $(du -sm "$o" | cut -f1) ))
    done
    if [ $(( free_mb + old_mb )) -lt "$need_mb" ]; then
      [ -e "$NODE_OUT/.mirror-skipped-$n" ] || grpo_event "checkpoint mirror of $n skipped: home quota (need ${need_mb} MB incl. ${reserve_mb} MB kept for exports to come, free ${free_mb} MB + older copies ${old_mb} MB)"
      touch "$NODE_OUT/.mirror-skipped-$n"
      return 0
    fi
    for o in "$HOME_OUT"/resume/checkpoint-*; do rm -rf "$o"; done
    grpo_event "home quota: older resume copies removed before mirroring $n (need ${need_mb} MB, free ${free_mb} MB)"
  fi
  if _grpo_timeout 3600 cp -r "$ckpt" "$HOME_OUT/resume/$n.part" \
      && { [ ! -s "$NODE_OUT/rubric_buffer.json" ] || cp "$NODE_OUT/rubric_buffer.json" "$HOME_OUT/resume/$n.part/rubric_buffer.json"; } \
      && touch "$HOME_OUT/resume/$n.part/COMPLETE" \
      && mv "$HOME_OUT/resume/$n.part" "$HOME_OUT/resume/$n"; then
    local o
    for o in "$HOME_OUT"/resume/checkpoint-*; do
      [ "$o" = "$HOME_OUT/resume/$n" ] || rm -rf "$o"
    done
    grpo_event "mirrored checkpoint $n -> home/resume"
  else
    rm -rf "$HOME_OUT/resume/$n.part"
    grpo_event "checkpoint mirror of $n FAILED (older copy kept)"
    return 1
  fi
}

# -- 4. Export eval snapshot (matches eval_lib.sh step-N/READY contract) ------

grpo_export_eval_ckpt() {  # grpo_export_eval_ckpt WEIGHTS_DIR STEP PY_BIN
  local src_dir=$1 step=$2 py_bin=$3
  local dst="$HOME_OUT/evals/step-$step"
  [ -f "$dst/READY" ] && return 0
  mkdir -p "$dst"
  timeout -s KILL 1800 cp "$src_dir"/*.safetensors "$dst"/ \
    || { grpo_event "export step-$step FAILED"; return 1; }
  cp "$src_dir"/*.json "$src_dir"/*.txt "$src_dir"/*.jinja "$dst"/ 2>/dev/null || true
  rm -f "$dst/trainer_state.json"
  touch "$dst/KEEP" "$dst/READY"
  grpo_event "exported eval snapshot -> evals/step-$step"
  if [ -n "${HF_MODEL_REPO:-}" ] && [ -n "${HF_TOKEN:-}" ]; then
    PYTHONPATH="$SRC/src${PYTHONPATH:+:$PYTHONPATH}" timeout -s KILL 3600 \
      "$py_bin" -m mas_deepr_eden.sft.hf_backup \
        --dir "$dst" --repo "$HF_MODEL_REPO" --repo-type model \
        --path-in-repo "step-$step" \
        --allow '*.safetensors' '*.json' '*.txt' '*.jinja' \
      && echo "$HF_MODEL_REPO step-$step" > "$dst/ON_HF" \
      || grpo_event "HF weight push step-$step FAILED"
  fi
}

# -- 5. Off-cluster HF artifact backup ----------------------------------------

grpo_backup_artifacts() {  # grpo_backup_artifacts PY_BIN
  local py_bin=$1
  if [ -z "${HF_BACKUP_REPO:-}" ] || [ -z "${HF_TOKEN:-}" ]; then
    grpo_log "HF backup skipped (no HF_TOKEN/HF_BACKUP_REPO)"
    return 0
  fi
  PYTHONPATH="$SRC/src${PYTHONPATH:+:$PYTHONPATH}" timeout -s KILL 600 \
    "$py_bin" -m mas_deepr_eden.sft.hf_backup \
      --dir "$HOME_OUT" --repo "$HF_BACKUP_REPO" --path-in-repo "grpo/$GRPO_RUN" \
      --allow '*.json' '*.jsonl' '*.tsv' '*.csv' '*.log' '*.txt' '*.html' '*.yaml' \
              '*READY' '*KEEP' '*ON_HF' '*DONE' '*GRPO_FAILED' \
    && grpo_log "HF backup ok -> ${HF_BACKUP_REPO}:grpo/$GRPO_RUN" \
    || grpo_log "HF backup warning (non-fatal)"
}
