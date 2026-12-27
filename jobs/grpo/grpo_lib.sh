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
HF_MODEL_REPO=${HF_MODEL_REPO:-${HF_BACKUP_REPO:+${HF_BACKUP_REPO%%/*}/$GRPO_RUN}}

GRPO_LOCK_HB=""
GRPO_LOCK_HELD=0
GRPO_MCP_PID=""
GRPO_WATCHDOG_PID=""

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
    hb=$(stat -c %Y "$L/heartbeat" 2>/dev/null || stat -c %Y "$L" 2>/dev/null || echo 0)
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

# -- 2. MCP server + persistent SQLite cache + 3-min stall watchdog -----------

grpo_start_mcp_with_watchdog() {  # grpo_start_mcp_with_watchdog PY_BIN MAS_DIR LOG_DIR
  local py_bin=$1 mas_dir=$2 log_dir=$3
  mkdir -p "$log_dir" "$NODE_OUT"
  local mcp_port mcp_log stall_log
  mcp_port=$(free_port)
  mcp_log="$log_dir/mcp-${SLURM_JOB_ID:-manual}.log"
  stall_log="$log_dir/mcp-stall-${SLURM_JOB_ID:-manual}.log"

  # Persistent SQLite web/search cache on node-local /tmp, seeded from Lustre resume/.
  export MAS_CACHE_PATH="$NODE_OUT/mcp_cache.sqlite"
  if [ ! -s "$MAS_CACHE_PATH" ] && [ -s "$HOME_OUT/resume/mcp_cache.sqlite" ]; then
    cp "$HOME_OUT/resume/mcp_cache.sqlite" "$MAS_CACHE_PATH" 2>/dev/null || true
  fi

  (cd "$mas_dir" && exec "$py_bin" -c \
    "import faulthandler, runpy, signal, sys; faulthandler.register(signal.SIGUSR2, all_threads=True); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" \
    scripts/run_mcp_server.py --transport http --host 127.0.0.1 --port "$mcp_port") \
    > "$mcp_log" 2>&1 &
  GRPO_MCP_PID=$!
  sleep 20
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

  # Stall watchdog (learned from generation 2070934): dump thread stacks if silent >3 min.
  ( dumped=0
    while sleep 60; do
      [ -f "$mcp_log" ] || continue
      age=$(( $(date +%s) - $(stat -c %Y "$mcp_log" 2>/dev/null || date +%s) ))
      if [ "$age" -gt 180 ] && [ "$dumped" = 0 ]; then
        echo "MCP log silent ${age}s at $(date +%T): dumping stacks" >> "$stall_log"
        kill -USR2 "$GRPO_MCP_PID" 2>/dev/null || true
        dumped=1
      elif [ "$age" -le 180 ]; then
        dumped=0
      fi
    done ) &
  GRPO_WATCHDOG_PID=$!
  grpo_event "MCP up at $MAS_MCP_SERVER_URL (cache=$MAS_CACHE_PATH)"
  return 0
}

grpo_stop_mcp() {
  kill "${GRPO_WATCHDOG_PID:-}" 2>/dev/null || true
  wait "${GRPO_WATCHDOG_PID:-}" 2>/dev/null || true
  kill "${GRPO_MCP_PID:-}" 2>/dev/null || true
  wait "${GRPO_MCP_PID:-}" 2>/dev/null || true
  GRPO_WATCHDOG_PID=""
  GRPO_MCP_PID=""
}

# -- 3. State restore & Lustre mirroring (checkpoints + rubrics + caches) -----

grpo_latest_ckpt() {  # grpo_latest_ckpt DIR -> newest complete checkpoint-*
  ls -d "$1"/checkpoint-* 2>/dev/null | grep -v '\.part$' | sort -V | tail -1
}

grpo_restore_state() {
  mkdir -p "$NODE_OUT" "$HOME_OUT/resume" "$HOME_OUT/evals"
  # Restore persistent RLER rubric buffer & judge SQLite cache.
  for f in rubric_buffer.json judge_cache.sqlite mcp_cache.sqlite step_metrics.jsonl progress.tsv; do
    if [ -s "$HOME_OUT/resume/$f" ] && [ ! -s "$NODE_OUT/$f" ]; then
      cp "$HOME_OUT/resume/$f" "$NODE_OUT/$f" 2>/dev/null || true
    fi
  done
  # Restore newest complete checkpoint if node is behind Lustre resume/.
  local hc nc
  hc=$(grpo_latest_ckpt "$HOME_OUT/resume")
  [ -n "$hc" ] && [ -f "$hc/COMPLETE" ] || return 0
  nc=$(grpo_latest_ckpt "$NODE_OUT")
  if [ -n "$nc" ] && [ "${nc##*-}" -ge "${hc##*-}" ]; then
    grpo_log "node checkpoint $(basename "$nc") >= home $(basename "$hc")"
    return 0
  fi
  grpo_event "restoring $(basename "$hc") from home -> node"
  rm -rf "$NODE_OUT/.restore"
  cp -r "$hc" "$NODE_OUT/.restore" && mv "$NODE_OUT/.restore" "$NODE_OUT/$(basename "$hc")" \
    || { rm -rf "$NODE_OUT/.restore"; grpo_event "checkpoint restore FAILED"; return 1; }
  return 0
}

grpo_mirror_state() {  # grpo_mirror_state [CKPT_DIR]
  mkdir -p "$HOME_OUT/resume"
  # Mirror small persistent state first (fast, protects rubric buffer & judge cache).
  for f in rubric_buffer.json judge_cache.sqlite mcp_cache.sqlite; do
    [ -s "$NODE_OUT/$f" ] && timeout -s KILL 300 rsync -a "$NODE_OUT/$f" "$HOME_OUT/resume/$f" 2>/dev/null || true
  done
  for f in status.json progress.tsv step_metrics.jsonl rollouts.jsonl requests.jsonl; do
    [ -s "$NODE_OUT/$f" ] && timeout -s KILL 180 rsync -a "$NODE_OUT/$f" "$HOME_OUT/$f" 2>/dev/null || true
  done
  # Mirror newest checkpoint atomically if supplied.
  local ckpt=${1:-$(grpo_latest_ckpt "$NODE_OUT")}
  [ -n "$ckpt" ] && [ -d "$ckpt" ] || return 0
  local n; n=$(basename "$ckpt")
  [ -f "$HOME_OUT/resume/$n/COMPLETE" ] && return 0
  rm -rf "$HOME_OUT/resume/$n.part"
  if timeout -s KILL 3600 cp -r "$ckpt" "$HOME_OUT/resume/$n.part" \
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
      && touch "$dst/ON_HF" || grpo_event "HF weight push step-$step FAILED"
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
