# Sourced by train_sft.sbatch after _common.sh. Read when the job STARTS, so
# queued jobs pick up fixes. One job does whatever the run needs next:
#   0. guards: TRAIN_FAILED (needs a human: exit 1); TRAIN_DONE (-> 7)
#   1. data (DATA_CHECK=1): data_ready.py decides; export (CPU) or judge +
#      filter + export; generation incomplete -> this job runs generation
#      (GEN_FALLBACK=1, jobs/sft/generate.sbatch with FILTER=1) and stops
#   2. LLaMA-Factory venv; package versions frozen by the first job
#      (lf-constraints.txt) so every chained job trains on the same stack
#   3. plan (first job): steps/epoch from the data -> save/eval steps
#   4. ZeRO A/B (first job): z3/z2/z1 on the longest + random rows; the
#      fastest that saves, fits and matches z3's losses -> zero.env
#   5. train: explicit resume from the newest complete checkpoint (node-local,
#      else the home copy); first job: stop at the first checkpoint, resume,
#      compare loss + lr at the same step (resume_test.json)
#   6. watcher (every minute): status.json, progress.tsv, NaN guard,
#      exports (EXPORT_EPOCHS + final -> evals/step-N), home checkpoint copy
#   7. after TRAIN_DONE: checkpoint evals on this job's GPUs (eval_lib.sh)
# Everything that happened, across jobs: runs/sft/<run>/events.log.

RUN=${RUN:-qwen3-4b}
DATA_DIR=${DATA_DIR:-$REPO/runs/data/sft}
case "$DATA_DIR" in /*) ;; *) DATA_DIR=$REPO/$DATA_DIR ;; esac
HOME_OUT=$REPO/runs/sft/$RUN                 # small files + latest full checkpoint
NODE_OUT=${NODE_OUT:-/tmp/$USER-sft/$RUN}    # LF output_dir (node-local)
DATA_CHECK=${DATA_CHECK:-1}                  # 0: only need dataset_info.json (smoke)
GEN_FALLBACK=${GEN_FALLBACK:-1}
PROMPTS=${PROMPTS:-$REPO/runs/data/prompts_v2.jsonl}
GEN_DIR=${GEN_DIR:-$REPO/runs/gen/v2}
# Question files that never train (space-separated): the in-domain eval set +
# every non-empty runs/data/eval/train_exclude_*.jsonl (neardup: training questions
# near-duplicating an eval question, 9 ids 2026-12-26; sqav2: verbatim SQAv2 test
# questions inside DR-Tulu's SFT/RL data, 2026-12-28). Name-sorted.
_train_exclude() {
  local f out=$REPO/runs/data/eval/indomain.jsonl
  for f in "$REPO"/runs/data/eval/train_exclude_*.jsonl; do [ -s "$f" ] && out="$out $f"; done
  echo "$out"
}
EXCLUDE=${EXCLUDE:-$(_train_exclude)}
EXTRA_ARGS=${EXTRA_ARGS:-}                   # more key=value overrides for LF
EXPORT_EPOCHS=${EXPORT_EPOCHS:-1 3}          # + final; 0 = first checkpoint seen
GLOBAL_BATCH=${GLOBAL_BATCH:-512}            # rows/update (config: 1 x 256 x 2 GPUs)
EPOCHS=${EPOCHS:-5}
AB=${AB:-1}; AB_STAGES=${AB_STAGES:-z3 z2 z1}; AB_STEPS=${AB_STEPS:-4}; AB_GA=${AB_GA:-8}
AB_STRESS_TOKENS=${AB_STRESS_TOKENS:-0}  # >0: + joined rows LF cuts to cutoff_len (worst case)
AB_ONLY=${AB_ONLY:-0}                    # 1: data + env + ZeRO A/B, then AB_DONE (memory check)
RESUME_TEST=${RESUME_TEST:-1}
EVAL_AFTER=${EVAL_AFTER:-1}; EVAL_MIN_LEFT_S=${EVAL_MIN_LEFT_S:-7200}
MIRROR_EVERY_S=${MIRROR_EVERY_S:-3000}   # ~every checkpoint (copy ~5 min): a node switch loses <= 1 interval
LOCK_LIVE_S=${LOCK_LIVE_S:-300}       # run-lock heartbeat younger than this: holder alive -> exit
LOCK_STALE_S=${LOCK_STALE_S:-900}     # older than this: holder died -> take over (between: wait)
LOCK_BEAT_S=${LOCK_BEAT_S:-60}
WATCH_S=${WATCH_S:-60}; AB_TIMEOUT_S=${AB_TIMEOUT_S:-1500}; CKPT_QUIET_S=${CKPT_QUIET_S:-60}
LOGGING_STEPS=${LOGGING_STEPS:-5}            # = config logging_steps
LF_REV=${LF_REV:-885a4ca}                    # render + loss mask verified (ledger P1)
HF_MODEL_REPO=${HF_MODEL_REPO:-${HF_BACKUP_REPO:+${HF_BACKUP_REPO%%/*}/sft-$RUN}}
# Home quota (Eden project 1638: 200 GB soft with 1 week grace, 220 GB hard).
# An 8B run holds one ~112 GB checkpoint copy + 16 GB epoch exports: exports
# come first (a lost export = a lost candidate model); the checkpoint copy only
# protects a node switch, the node keeps its own checkpoint.
HOME_HARD_GB=${HOME_HARD_GB:-220}; HOME_MARGIN_GB=${HOME_MARGIN_GB:-8}
NPROC=${NPROC:-$(awk -F, '{print NF}' <<< "${CUDA_VISIBLE_DEVICES:-0,1}")}
JOB_T0=$(date +%s)
PHASE=start; STOPPED=0; BG_PID=; TPID=; WATCH_PID=

tlog() { echo "$(date +%F' '%T) [train $PHASE] $*"; }
event() {  # one line per milestone, kept across jobs
  tlog "$*"; echo "$(date +%F' '%T) job=${SLURM_JOB_ID:-manual} node=$(hostname) $*" >> "$HOME_OUT/events.log"
}

job_left_s() {  # seconds until the job's time limit
  local end=${SLURM_JOB_END_TIME:-}
  if [ -z "$end" ] && command -v scontrol > /dev/null; then
    end=$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | grep -o 'EndTime=[^ ]*' | cut -d= -f2)
    [ -n "$end" ] && end=$(date -d "$end" +%s 2>/dev/null)
  fi
  [ -n "$end" ] || end=$(( JOB_T0 + ${JOB_LIMIT_S:-85800} ))
  echo $(( end - $(date +%s) ))
}

run_bg() {  # run_bg CMD...: own process group, interruptible wait -> rc
  setsid "$@" &
  BG_PID=$!
  local rc
  while true; do wait "$BG_PID"; rc=$?; kill -0 "$BG_PID" 2>/dev/null || break; done
  BG_PID=
  return "$rc"
}

alive() {  # alive PID: running (an exited, not yet reaped child is not alive)
  [ -n "$1" ] && [ -e "/proc/$1" ] && [ "$(ps -o stat= -p "$1" 2>/dev/null | cut -c1)" != Z ]
}

group_alive() {  # a process of group PGID still runs (zombies do not count)
  ps -eo pgid=,stat= | awk -v g="$1" '$1 == g && $2 !~ /^Z/ {found=1} END {exit !found}'
}

kill_tree() {  # kill_tree SIG PID: PID and all its descendants (children first)
  local c; for c in $(pgrep -P "$2" 2>/dev/null); do kill_tree "$1" "$c"; done
  kill "-$1" "$2" 2>/dev/null
}

stop_watcher() {  # the watcher and its running cp/rsync/python, then wait: no
  # copy may still write while the final export or the cleanup runs
  [ -n "${WATCH_PID:-}" ] || return 0
  kill_tree TERM "$WATCH_PID"
  local t=0; while alive "$WATCH_PID" && [ $t -lt 30 ]; do sleep 1; t=$((t + 1)); done
  alive "$WATCH_PID" && kill_tree KILL "$WATCH_PID"
  wait "$WATCH_PID" 2>/dev/null; WATCH_PID=
  return 0
}

stop_group() {  # stop_group PID: TERM the whole group, KILL after 120 s
  [ -n "$1" ] || return 0
  kill -TERM -- -"$1" 2>/dev/null || return 0
  for _ in $(seq 120); do group_alive "$1" || break; sleep 1; done
  kill -KILL -- -"$1" 2>/dev/null
  return 0
}

# -- checkpoints --------------------------------------------------------------

# sort -V: names hold '-' (mrazantsau-sft), sort -t- -k2 -n was lexicographic.
latest() { ls -d "$1"/checkpoint-* 2>/dev/null | grep -v '\.part$' | sort -V | tail -1; }
ckpt_complete() {  # HF writes trainer_state.json last; then CKPT_QUIET_S of quiet
  [ -n "$1" ] && [ -f "$1/trainer_state.json" ] \
    && [ $(( $(date +%s) - $(stat -c %Y "$1/trainer_state.json") )) -ge "$CKPT_QUIET_S" ]
}
saving() {  # a checkpoint-N without trainer_state.json is being written
  local c; for c in "$NODE_OUT"/checkpoint-*; do
    [ -d "$c" ] && [ ! -f "$c/trainer_state.json" ] && return 0
  done; return 1
}
json_get() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))$2)" "$1" 2>/dev/null; }

prune_cut_checkpoints() {  # a save cut by a kill would make resume crash
  local c
  for c in "$NODE_OUT"/checkpoint-*; do
    [ -d "$c" ] && [ ! -f "$c/trainer_state.json" ] || continue
    event "removing incomplete $(basename "$c") (save was cut)"; rm -rf "$c"
  done
}

restore_from_home() {  # newest home copy -> node, if the node has none or an older one
  # (copies run on any node: a node's leftover checkpoint can be behind home)
  local c n
  c=$(latest "$HOME_OUT/resume"); [ -n "$c" ] && [ -f "$c/COMPLETE" ] || return 0
  n=$(latest "$NODE_OUT")
  if [ -n "$n" ]; then
    [ "${n##*-}" -ge "${c##*-}" ] && return 0
    event "node has $(basename "$n"), home has newer $(basename "$c"): replacing the node's"
    rm -rf "$NODE_OUT"/checkpoint-*
    cp "$HOME_OUT/trainer_log.jsonl" "$NODE_OUT/trainer_log.jsonl" 2>/dev/null
  fi
  event "restoring $(basename "$c") from home -> node"
  mkdir -p "$NODE_OUT"; rm -rf "$NODE_OUT/.restore"
  cp -r "$c" "$NODE_OUT/.restore" && mv "$NODE_OUT/.restore" "$NODE_OUT/$(basename "$c")" \
    || { rm -rf "$NODE_OUT/.restore"; event "restore FAILED"; return 1; }
  # one trainer log across nodes (LF appends to it on resume)
  [ -f "$NODE_OUT/trainer_log.jsonl" ] || cp "$HOME_OUT/trainer_log.jsonl" "$NODE_OUT/" 2>/dev/null
  return 0
}

home_used_gb() {  # home usage in whole GB (user quota on /mnt/evafs); empty if unknown
  timeout 60 lfs quota -u "$USER" /mnt/evafs 2>/dev/null \
    | awk '$1 == "/mnt/evafs" { gsub(/\*/, "", $2); if ($2 ~ /^[0-9]+$/) printf "%d\n", $2 / 1048576 + 1; exit }'
}
fits_home() {  # fits_home NEED_GB: used + NEED <= hard - margin (unknown usage: yes)
  local u; u=$(home_used_gb)
  [ -z "$u" ] && return 0
  [ $((u + $1)) -le $((HOME_HARD_GB - HOME_MARGIN_GB)) ]
}

export_ckpt() {  # export_ckpt SRC STEP: bf16 weights + tokenizer -> evals/step-N
  local d=$HOME_OUT/evals/step-$2 need
  [ -f "$d/READY" ] && return 0
  need=$(du -sc --block-size=1G "$1"/*.safetensors 2>/dev/null | tail -1 | cut -f1)
  if ! fits_home "${need:-0}" && compgen -G "$HOME_OUT/resume/checkpoint-*" > /dev/null; then
    rm -rf "$HOME_OUT"/resume/checkpoint-*
    event "home quota: home checkpoint copy deleted to make room for the step-$2 export (${need} GB; the node keeps its checkpoint)"
  fi
  mkdir -p "$d"
  timeout -s KILL 1800 cp "$1"/*.safetensors "$d"/ || { event "export step-$2 FAILED"; return 1; }
  cp "$1"/*.json "$1"/*.txt "$1"/*.jinja "$d"/ 2>/dev/null
  rm -f "$d/trainer_state.json"
  touch "$d/KEEP" "$d/READY"; event "exported $(basename "$1") -> evals/step-$2"
  if [ -n "$HF_MODEL_REPO" ] && [ -n "${HF_TOKEN:-}" ]; then
    timeout -s KILL 3600 "$PYP" -m mas_deepr_eden.sft.hf_backup --dir "$d" --repo "$HF_MODEL_REPO" \
      --repo-type model --path-in-repo "step-$2" --allow '*.safetensors' '*.json' '*.txt' '*.jinja' \
      && touch "$d/ON_HF" || event "HF push of step-$2 FAILED"
  fi
}

mirror_ckpt() {  # newest full checkpoint -> home/resume (copy, then delete old;
  # MIRROR_MODE=replace: delete old first, so home holds at most ONE full
  # checkpoint -- an 8B one is ~112 GB, two would exceed the 200 GB quota.
  # Until the new copy is COMPLETE there is no home copy: a node switch then
  # restarts from the node's own checkpoint, else from the last restore.)
  local n; n=$(basename "$1")
  [ -f "$HOME_OUT/resume/$n/COMPLETE" ] && return 0
  rm -rf "$HOME_OUT/resume/$n.part"
  if [ "${MIRROR_MODE:-copy}" = replace ]; then
    local x; for x in "$HOME_OUT"/resume/checkpoint-*; do [ -e "$x" ] && rm -rf "$x"; done
  fi
  local need; need=$(du -s --block-size=1G "$1" 2>/dev/null | cut -f1)
  if ! fits_home "${need:-0}"; then
    event "home quota: no home copy of $n (needs ${need} GB, home $(home_used_gb) of ${HOME_HARD_GB} GB hard; the node keeps its checkpoint)"
    return 1
  fi
  if timeout -s KILL 3600 cp -r "$1" "$HOME_OUT/resume/$n.part" \
      && touch "$HOME_OUT/resume/$n.part/COMPLETE" && mv "$HOME_OUT/resume/$n.part" "$HOME_OUT/resume/$n"; then
    local o; for o in "$HOME_OUT"/resume/checkpoint-*; do [ "$o" = "$HOME_OUT/resume/$n" ] || rm -rf "$o"; done
    event "home copy of $n"
  else
    # e.g. rotated away by save_total_limit mid-copy: the next one is tried
    rm -rf "$HOME_OUT/resume/$n.part"
    if [ "${MIRROR_MODE:-copy}" = replace ]; then event "home copy of $n FAILED (replace mode: no home copy until the next one)"
    else event "home copy of $n FAILED (older copy kept)"; fi
    return 1
  fi
}

# -- run lock -------------------------------------------------------------------
# One job per run at a time, across nodes (copies may start on stud-2 or stud-3).
# mkdir is atomic on Lustre; the holder touches RUN_LOCK/heartbeat every
# LOCK_BEAT_S and removes the lock at exit (normal end, USR1 stop, failure).
# No squeue on compute nodes, so liveness = heartbeat age: < LOCK_LIVE_S -> a
# live copy holds it, this one exits (rc 0); > LOCK_STALE_S -> the holder died
# (hard kill), take over; in between, wait until it is one or the other.

run_lock() {
  local L=$HOME_OUT/RUN_LOCK hb age
  while ! mkdir "$L" 2>/dev/null; do
    hb=$(stat -c %Y "$L/heartbeat" 2>/dev/null || stat -c %Y "$L" 2>/dev/null || echo 0)
    age=$(( $(date +%s) - hb ))
    if [ "$age" -lt "$LOCK_LIVE_S" ]; then
      event "run lock held by $(cat "$L/owner" 2>/dev/null || echo ?) (heartbeat ${age}s ago): this copy exits"
      return 1
    elif [ "$age" -ge "$LOCK_STALE_S" ]; then
      event "stale run lock of $(cat "$L/owner" 2>/dev/null || echo ?) (heartbeat ${age}s ago): taking over"
      mv "$L" "$L.stale.$SLURM_JOB_ID" 2>/dev/null && rm -rf "$L.stale.$SLURM_JOB_ID"
      mkdir "$L" 2>/dev/null && break
      event "lost the run-lock race: this copy exits"; return 1
    fi
    tlog "run lock heartbeat ${age}s old: waiting until it is live or stale"; sleep 30
  done
  echo "job=$SLURM_JOB_ID node=$(hostname) since=$(date +%F' '%T)" > "$L/owner"
  touch "$L/heartbeat"
  ( while sleep "$LOCK_BEAT_S"; do touch "$L/heartbeat" 2>/dev/null; done ) &
  LOCK_HB=$!; LOCK_HELD=1
}

run_unlock() {  # only our own lock
  [ "${LOCK_HELD:-0}" = 1 ] || return 0
  kill "$LOCK_HB" 2>/dev/null; wait "$LOCK_HB" 2>/dev/null
  grep -q "^job=$SLURM_JOB_ID " "$HOME_OUT/RUN_LOCK/owner" 2>/dev/null && rm -rf "$HOME_OUT/RUN_LOCK"
  LOCK_HELD=0
}

# -- 1. data ------------------------------------------------------------------

# Extra (prompt pool : generation dir) sets filtered + exported with the main one:
# EXTRA_GEN="P:G ..." and/or lines of $GEN_DIR/extra_candidates.txt (paths
# relative to $REPO or absolute). Each filter attempt takes the candidates whose
# generation is complete by then; the sets of the attempt that finishes are
# pinned in $GEN_DIR/extra_sets.txt, so a set finishing later never changes the
# data of a started SFT run. Their score caches seed the filter (read-only).
FILTER_POLICY=${FILTER_POLICY-step_drop}
abs_path() { case $1 in /*) echo "$1" ;; *) echo "$REPO/$1" ;; esac; }
pinned_extras() { [ -f "$GEN_DIR/extra_sets.txt" ] && grep -v '^[[:space:]]*$' "$GEN_DIR/extra_sets.txt"; return 0; }
choose_extras() {  # -> $1: the sets this filter attempt uses
  local out=$1 pair p g rc cands
  if [ -f "$GEN_DIR/extra_sets.txt" ]; then pinned_extras > "$out"; return 0; fi
  cands="${EXTRA_GEN:-} $(cat "$GEN_DIR/extra_candidates.txt" 2>/dev/null)"
  : > "$out" || return 1
  for pair in $cands; do
    case $pair in *:*) ;; *) event "extra set '$pair': not PROMPTS:GEN_DIR, ignored"; continue ;; esac
    p=$(abs_path "${pair%%:*}"); g=$(abs_path "${pair#*:}")
    grep -qxF "$p:$g" "$out" && continue
    python3 "$SRC/src/mas_deepr_eden/sft/data_ready.py" --prompts "$p" --gen-dir "$g" \
      --filtered "$g/.none.jsonl" --data-dir "$g/.none" > /dev/null; rc=$?
    if [ "$rc" -eq 11 ]; then
      echo "$p:$g" >> "$out"; event "extra set $g: generation complete -> filtered + exported with $GEN_DIR"
    else
      event "extra set $g: not ready (data_ready rc=$rc) -> not in this filter attempt"
    fi
  done
  return 0
}
data_ready() {
  local pair extra=()
  while read -r pair; do extra+=(--extra "$pair"); done < <(pinned_extras)
  # shellcheck disable=SC2086
  python3 "$SRC/src/mas_deepr_eden/sft/data_ready.py" --prompts "$PROMPTS" \
    --gen-dir "$GEN_DIR" --filtered "$GEN_DIR/filtered.jsonl" --data-dir "$DATA_DIR" \
    --exclude $EXCLUDE "${extra[@]}" ${FILTER_POLICY:+--filter-policy "$FILTER_POLICY"}
}

project_env() {  # project venv + mas-deepr clone + eval helpers (once per job)
  [ -n "${PROJECT_ENV:-}" ] && return 0
  . "${SRC:-$REPO}/jobs/sft/_mas_env.sh" || return 1
  PYP=$UV_PROJECT_ENVIRONMENT/bin/python; PY=$PYP
  . "${SRC:-$REPO}/jobs/sft/eval_lib.sh"
  PROJECT_ENV=1
}

export_data() {
  project_env || return 1
  local e names="" extra=()
  for e in $EXCLUDE; do names="$names $(basename "$e")"; done
  extra=(--max-tokens "${CUTOFF_LEN:-16384}" --template "${LF_TEMPLATE:-qwen3_nothink}" --tokenizer "${TOKENIZER:-Qwen/Qwen3-4B-Instruct-2507}")
  [ -n "${CHAT_TEMPLATE:-}" ] && extra+=(--chat-template "$SRC/$CHAT_TEMPLATE")
  event "export $GEN_DIR/filtered.jsonl -> $DATA_DIR (template=${LF_TEMPLATE:-qwen3_nothink} max=${CUTOFF_LEN:-16384}, excluding:$names)"
  # shellcheck disable=SC2086
  run_bg "$PYP" -m mas_deepr_eden.sft.export_llamafactory --records "$GEN_DIR/filtered.jsonl" \
    --out-dir "$DATA_DIR" "${extra[@]}" --val-fraction 0.05 --exclude-questions $EXCLUDE
}

filter_data() {  # judge on GPU 0, resumable filter (score cache)
  project_env || return 1
  local url pid rc extra=() pair recs=$GEN_DIR prompts=$PROMPTS pools=() seeds=() sets=$GEN_DIR/extra_sets.try
  choose_extras "$sets" || return 1
  while read -r pair; do
    [ -n "$pair" ] || continue
    recs="$recs,${pair#*:}"; pools+=("${pair%%:*}")
    [ -s "${pair#*:}/filtered.cache.jsonl" ] && seeds+=("${pair#*:}/filtered.cache.jsonl")
  done < "$sets"
  [ -s "$GEN_DIR/filtered.early.cache.jsonl" ] && seeds+=("$GEN_DIR/filtered.early.cache.jsonl")
  if [ ${#pools[@]} -gt 0 ]; then  # one prompt map for all sets (awk 1: newline-safe)
    prompts=$GEN_DIR/prompts_filter.jsonl
    awk 1 "$PROMPTS" "${pools[@]}" > "$prompts.tmp" && mv "$prompts.tmp" "$prompts" || return 1
    event "filter: main + ${#pools[@]} extra set(s): $(wc -l < "$prompts") questions"
  fi
  extra=(--set max_tokens="${CUTOFF_LEN:-16384}" --set tokenizer="${TOKENIZER:-Qwen/Qwen3-4B-Instruct-2507}" --set thinking="${THINKING_BOOL:-false}")
  [ -n "${CHAT_TEMPLATE:-}" ] && extra+=(--set chat_template="$SRC/$CHAT_TEMPLATE")
  [ ${#seeds[@]} -gt 0 ] && extra+=(--set "cache_seed=[$(IFS=,; echo "${seeds[*]}")]")
  event "filter: serving judge $JUDGE_MODEL"
  # shellcheck disable=SC2046
  HF_HOME=$JUDGE_HF_HOME serve judge "$JUDGE_MODEL" 0 3600 --max-model-len 65536 \
    --gpu-memory-utilization 0.92 $(attn_flag) || return 1
  url=$SERVE_URL; pid=$SERVE_PID
  run_bg "$PYP" -m mas_deepr_eden.sft.filter --config "$SRC/sft/configs/filter.yaml" \
    --set records="[$recs]" --set prompts="$prompts" --set out="$GEN_DIR/filtered.jsonl" \
    "${extra[@]}" --set judge_model="$JUDGE_MODEL" --set judge_base_url="$url" \
    --set judge_self_hosted=true --set judge_concurrency=32
  rc=$?; stop_server "$pid"; event "filter rc=$rc"
  if [ "$rc" -eq 0 ] && [ ! -f "$GEN_DIR/extra_sets.txt" ]; then
    mv "$sets" "$GEN_DIR/extra_sets.txt" && event "extra sets pinned: $(wc -l < "$GEN_DIR/extra_sets.txt")"
  fi
  return "$rc"
}
attn_flag() {
  local a; a=$(cat "$REPO/runs/vllm_backend_gptoss" 2>/dev/null)
  [ -n "$a" ] && [ "$a" != default ] && echo "--attention-backend $a"
}

data_stage() {
  PHASE=data
  if [ "$DATA_CHECK" != 1 ]; then
    test -s "$DATA_DIR/dataset_info.json" || { event "no dataset in $DATA_DIR"; return 1; }
    return 0
  fi
  local rc tries=0
  while [ $tries -lt 3 ]; do
    tries=$((tries + 1))
    data_ready > "$LOCAL/data_ready.json"; rc=$?
    tlog "data_ready rc=$rc $(cat "$LOCAL/data_ready.json")"
    case $rc in
      0) return 0 ;;
      10) export_data || return 1 ;;
      11) filter_data || return 1; [ "$STOPPED" = 1 ] && return 1 ;;
      12) if [ "$GEN_FALLBACK" = 1 ]; then
            event "generation incomplete -> this job runs generation (+ filter + export)"
            export FILTER=1 SFT_EXPORT_EXCLUDE_QUESTIONS="$EXCLUDE" OUT=$GEN_DIR
            exec bash "$SRC/jobs/sft/generate.sbatch" "$PROMPTS"
          fi
          event "generation incomplete; nothing to train on"; return 1 ;;
      *) event "data_ready rc=$rc: missing input"; return 1 ;;
    esac
  done
  event "data still not ready after export/filter"; return 1
}

# -- 2. LLaMA-Factory environment ---------------------------------------------

lf_env() {
  PHASE=env
  LF=$LOCAL/llama-factory; LFV=$LOCAL/lf-venv
  git clone -q https://github.com/hiyouga/LLaMA-Factory.git "$LF" && git -C "$LF" checkout -q "$LF_REV" \
    || { event "cannot check out LLaMA-Factory $LF_REV"; return 1; }
  uv venv -q --python 3.12 "$LFV" || return 1
  # torch 2.15.0 + deepspeed 0.20.0 = the stack of the working memory probe 1984209
  # (LF 885a4ca lists deepspeed<=0.18.4, but 0.18.4 never ran with this torch).
  local pkgs=(-e "$LF[metrics]" "transformers==5.17.0" "torch==2.15.0" "deepspeed==0.20.0" liger-kernel wandb tenacity)
  local cons=$HOME_OUT/lf-constraints.txt
  if [ -s "$cons" ]; then
    uv pip install -q --python "$LFV/bin/python" "${pkgs[@]}" -c "$cons" || return 1
  else
    uv pip install -q --python "$LFV/bin/python" "${pkgs[@]}" || return 1
    uv pip freeze --python "$LFV/bin/python" --exclude-editable > "$cons.tmp" && mv "$cons.tmp" "$cons"
    event "froze LLaMA-Factory env -> lf-constraints.txt ($(wc -l < "$cons") packages)"
  fi
  "$LFV/bin/python" -c "import torch,transformers,deepspeed;print('torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__,'deepspeed',deepspeed.__version__)"
  PYP=${PYP:-$LFV/bin/python}
}

lf_train() {  # lf_train OUT_DIR DS KEY=VALUE...: background, own group -> TPID
  local out=$1 ds=$2; shift 2   # later KEY=VALUE wins (OmegaConf dotlist)
  # alloc.env (written after a CUDA OOM): allocator setting for every later attempt
  local -a envs=(PATH="$LFV/bin:$PATH" FORCE_TORCHRUN=1 NPROC_PER_NODE="$NPROC" NNODES=1 RECORD_VRAM=1)
  [ -s "$HOME_OUT/alloc.env" ] && envs+=(PYTORCH_CUDA_ALLOC_CONF="$(head -1 "$HOME_OUT/alloc.env")")
  # output also to a node-local copy (OOM detection); $! stays the LF process
  env "${envs[@]}" setsid "$LFV/bin/llamafactory-cli" train "$CFG" output_dir="$out" \
    deepspeed="$SRC/sft/configs/ds_$ds.json" "$@" > >(tee -a "$LOCAL/lf-out.log") 2>&1 &
  TPID=$!
  echo "$TPID" > "$LOCAL/tpid"
}

wait_tpid() {  # -> LF's exit code (signal-safe wait)
  local rc
  while true; do wait "$TPID"; rc=$?; kill -0 "$TPID" 2>/dev/null || break; done
  return "$rc"
}

# -- 3. plan, 4. ZeRO A/B -----------------------------------------------------

plan_stage() {
  PHASE=plan
  if [ ! -s "$HOME_OUT/train_plan.env" ]; then
    if [ -n "${SAVE_STEPS:-}" ]; then
      printf 'PLAN_SAVE_STEPS=%s\nPLAN_EVAL_STEPS=%s\n' "$SAVE_STEPS" "${EVAL_STEPS:-$SAVE_STEPS}" \
        > "$HOME_OUT/train_plan.env"
    else
      PYTHONPATH=$SRC/src python3 -m mas_deepr_eden.sft.train_monitor plan \
        --stats "$DATA_DIR/dataset_stats.json" --global-batch "$GLOBAL_BATCH" --epochs "$EPOCHS" \
        > "$HOME_OUT/train_plan.env.tmp" && mv "$HOME_OUT/train_plan.env.tmp" "$HOME_OUT/train_plan.env" \
        || { event "plan failed"; return 1; }
    fi
    event "plan: $(tr '\n' ' ' < "$HOME_OUT/train_plan.env")"
  fi
  . "$HOME_OUT/train_plan.env"
}

zero_ab() {
  PHASE=zero-ab
  if [ -s "$HOME_OUT/zero.env" ]; then . "$HOME_OUT/zero.env"; tlog "ZeRO $ZERO (decided earlier)"; return 0; fi
  if [ -n "${ZERO:-}" ] || [ "$AB" != 1 ]; then
    ZERO=${ZERO:-z3}; echo "ZERO=$ZERO" > "$HOME_OUT/zero.env"; event "ZeRO $ZERO (set, no A/B)"; return 0
  fi
  local ab=$LOCAL/ab z runs=() choice mem
  PYTHONPATH=$SRC/src python3 -m mas_deepr_eden.sft.train_monitor ab-data \
    --data-dir "$DATA_DIR" --out-dir "$ab/data" --stress-tokens "$AB_STRESS_TOKENS" \
    > "$LOCAL/ab_data.json" || { event "A/B data failed"; return 1; }
  event "A/B data: $(cat "$LOCAL/ab_data.json")"
  for z in $AB_STAGES; do
    [ "$STOPPED" = 1 ] && return 1
    mkdir -p "$ab/$z"; tlog "A/B $z: $AB_STEPS steps x $AB_GA micro-batches on the longest+random rows"
    ( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$ab/$z/mem_samples"; sleep 2; done ) &
    mem=$!
    # EXTRA_ARGS first: the A/B's own settings win (a smoke's max_steps, GA)
    # shellcheck disable=SC2086
    lf_train "$ab/$z/output" "$z" $EXTRA_ARGS dataset=mas_deepr_sft_ab dataset_dir="$ab/data" \
      eval_dataset=null eval_strategy='"no"' max_steps="$AB_STEPS" save_steps="$AB_STEPS" \
      logging_steps=1 gradient_accumulation_steps="$AB_GA" report_to=none \
      overwrite_output_dir=true run_name="ab-$z" > "$ab/$z/lf.log" 2>&1
    ( sleep "$AB_TIMEOUT_S"; kill -TERM -- -"$TPID" 2>/dev/null ) & local guard=$!
    wait_tpid; echo $? > "$ab/$z/rc"
    kill "$guard" "$mem" 2>/dev/null
    sort -n "$ab/$z/mem_samples" 2>/dev/null | tail -1 > "$ab/$z/mem_peak_mib"
    grep -E "Error|error:|Traceback" "$ab/$z/lf.log" | tail -3
    runs+=(--run "$z:$ab/$z")
    # 56 GB of optimizer state + weights; trainer_state.json stays ("saved")
    rm -rf "$ab/$z"/output/checkpoint-*/global_step* "$ab/$z"/output/checkpoint-*/*.safetensors \
      "$ab/$z"/output/*.safetensors
  done
  mkdir -p "$HOME_OUT/zero_ab"
  for z in $AB_STAGES; do cp "$ab/$z/lf.log" "$HOME_OUT/zero_ab/$z.log" 2>/dev/null; done
  choice=$(PYTHONPATH=$SRC/src python3 -m mas_deepr_eden.sft.train_monitor zero-ab "${runs[@]}" \
    --out "$HOME_OUT/zero_ab.json" 2> "$LOCAL/zero_ab.txt")
  cat "$LOCAL/zero_ab.txt"; cat "$LOCAL/zero_ab.txt" >> "$HOME_OUT/events.log"
  if [ -z "$choice" ]; then
    event "A/B: no ZeRO stage passed (see zero_ab.json + zero_ab/*.log) -> TRAIN_FAILED"
    echo "zero A/B: nothing passed" > "$HOME_OUT/TRAIN_FAILED"; return 1
  fi
  ZERO=$choice; echo "ZERO=$ZERO" > "$HOME_OUT/zero.env"; event "A/B chose ZeRO $ZERO"
  rm -rf "$ab"
}

# -- 5./6. train + watcher ----------------------------------------------------

status_once() {  # status.json (+ per-role val losses), NaN guard, progress.tsv
  # -> 3 on NaN/inf loss. progress.tsv every 10 min, or always with "force".
  [ -f "$NODE_OUT/trainer_log.jsonl" ] || return 0
  local c st states=()
  c=$(latest "$NODE_OUT")
  [ -n "$c" ] && states+=(--state "$c/trainer_state.json")
  states+=(--state "$NODE_OUT/trainer_state.json")
  PYTHONPATH=$SRC/src python3 -m mas_deepr_eden.sft.train_monitor status \
    --log "$NODE_OUT/trainer_log.jsonl" --out "$HOME_OUT/status.json" "${states[@]}" > "$LOCAL/status.line"
  st=$?
  [ "$st" -eq 3 ] && return 3
  if [ "${1:-}" = force ] || [ $(( $(date +%s) - LAST_PROGRESS )) -ge 600 ]; then
    LAST_PROGRESS=$(date +%s)
    python3 - "$HOME_OUT/status.json" "$HOME_OUT/progress.tsv" "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" <<'PYEOF'
import json, os, sys
s = json.load(open(sys.argv[1])); path = sys.argv[2]
cols = ["time", "step", "total_steps", "epoch", "loss", "lr", "tokens_per_s",
        "seconds_per_step", "eta_hours", "val_step"]
val = s.get("val_losses") or {}
new = not os.path.exists(path)
with open(path, "a") as f:
    if new:
        f.write("\t".join(cols + ["val_losses", "gpu_mem_mib"]) + "\n")
    row = [str(s.get(c, "")) for c in cols]
    row.append(",".join(f"{k}={v}" for k, v in sorted(val.items())) or "-")
    f.write("\t".join(row) + f"\t{sys.argv[3]}\n")
PYEOF
  fi
  rsync -a "$NODE_OUT"/trainer_log.jsonl "$HOME_OUT"/ 2>/dev/null
  return 0
}

watcher() {  # background: status, NaN guard, exports, home copy, trainer logs
  local last_mirror=0 c ep E now
  LAST_PROGRESS=0
  while sleep "$WATCH_S"; do
    now=$(date +%s)
    if ! status_once; then
      event "NaN/inf loss: $(cat "$LOCAL/status.line") -> stopping (TRAIN_FAILED)"
      echo "nan loss: $(cat "$LOCAL/status.line")" > "$HOME_OUT/TRAIN_FAILED"
      stop_group "$(cat "$LOCAL/tpid")"; return
    fi
    c=$(latest "$NODE_OUT"); ckpt_complete "$c" || continue
    ep=$(json_get "$c/trainer_state.json" "['epoch']+1e-6" | cut -d. -f1)
    for E in $EXPORT_EPOCHS; do              # first checkpoint at/after epoch E
      [ -n "$ep" ] && [ "$ep" -ge "$E" ] && [ ! -f "$HOME_OUT/evals/epoch-$E" ] || continue
      export_ckpt "$c" "${c##*-}" && echo "${c##*-}" > "$HOME_OUT/evals/epoch-$E"
    done
    if [ $((now - last_mirror)) -ge "$MIRROR_EVERY_S" ] && [ ! -f "$HOME_OUT/resume/$(basename "$c")/COMPLETE" ]; then
      mirror_ckpt "$c" && last_mirror=$(date +%s)
    fi
    cp "$c/trainer_state.json" "$HOME_OUT/trainer_state.json" 2>/dev/null
  done
}

main_args() {
  MAIN_ARGS=(run_name="$SFT_RUN_NAME" save_steps="$PLAN_SAVE_STEPS" eval_steps="$PLAN_EVAL_STEPS")
  local c; c=$(latest "$NODE_OUT")
  [ -n "$c" ] && [ -f "$c/trainer_state.json" ] && MAIN_ARGS+=(resume_from_checkpoint="$c")
}

resume_test() {  # first job: stop after the first checkpoint, resume, compare
  local c ck next t=0 poll=$(( WATCH_S < 30 ? WATCH_S : 30 ))
  while alive "$TPID"; do
    c=$(latest "$NODE_OUT"); ckpt_complete "$c" && break; sleep "$poll"
  done
  alive "$TPID" || { event "resume test skipped: no checkpoint stayed unchanged for ${CKPT_QUIET_S}s while training ran (saves too frequent or run too short); the next job repeats it"; return 0; }
  ck=${c##*-}; next=$(( (ck / LOGGING_STEPS + 1) * LOGGING_STEPS ))
  tlog "resume test: checkpoint-$ck complete; waiting for the step-$next log"
  until PYTHONPATH=$SRC/src python3 -c "
import sys; from pathlib import Path
from mas_deepr_eden.sft.train_monitor import read_log, train_entries, step_of
sys.exit(0 if any(step_of(e) >= $next for e in train_entries(read_log(Path('$NODE_OUT/trainer_log.jsonl')))) else 1)"; do
    alive "$TPID" || { event "resume test skipped: training ended before the step-$next log; the next job repeats it"; return 0; }
    sleep "$poll"
  done
  while saving; do sleep 5; done
  stop_group "$TPID"; wait "$TPID" 2>/dev/null
  # resume from what is newest NOW (a save may have landed meanwhile)
  c=$(latest "$NODE_OUT"); ck=${c##*-}
  event "resume test: stopped; resuming from checkpoint-$ck"
  main_args
  # shellcheck disable=SC2086
  lf_train "$NODE_OUT" "$ZERO" dataset_dir="$DATA_DIR" "${MAIN_ARGS[@]}" $EXTRA_ARGS
  until PYTHONPATH=$SRC/src python3 -m mas_deepr_eden.sft.train_monitor resume-check \
      --log "$NODE_OUT/trainer_log.jsonl" --ckpt-step "$ck" --out "$LOCAL/resume_test.json" \
      > "$LOCAL/resume.line" 2>&1; do
    grep -q 'no resumed segment yet\|has no logged step yet' "$LOCAL/resume.line" || break
    alive "$TPID" || break
    t=$((t + poll)); [ $t -lt 3600 ] || break; sleep "$poll"
  done
  if grep -q '"ok": true' "$LOCAL/resume.line"; then
    cp "$LOCAL/resume_test.json" "$HOME_OUT/resume_test.json"
    event "resume test PASSED: $(cat "$LOCAL/resume.line")"
  elif grep -q 'no pre-stop log at step' "$LOCAL/resume.line"; then
    event "resume test inconclusive (a save landed before the stop): $(cat "$LOCAL/resume.line"); next job repeats it"
  else
    cp "$LOCAL/resume_test.json" "$HOME_OUT/resume_test.json" 2>/dev/null
    event "resume test FAILED: $(cat "$LOCAL/resume.line") (training continues; check before the next job)"
    touch "$HOME_OUT/RESUME_FAILED"
  fi
}

train_stage() {
  PHASE=train
  mkdir -p "$NODE_OUT" "$HOME_OUT/evals" "$HOME_OUT/resume"
  prune_cut_checkpoints
  restore_from_home || return 1
  export WANDB_PROJECT=${WANDB_PROJECT:-mas-deepr-eden} WANDB_DIR=$LOCAL/wandb
  PYTHONPATH=$SRC/src "$LFV/bin/python" -m mas_deepr_eden.sft.wandb_meta --output-dir "$HOME_OUT" \
    --data-dir "$DATA_DIR" --config "$CFG" --repo "$SRC" --lf-rev "$LF_REV" --prefix "sft-$RUN" \
    --cli-args "zero=$ZERO save_steps=$PLAN_SAVE_STEPS eval_steps=$PLAN_EVAL_STEPS nproc=$NPROC $EXTRA_ARGS" \
    > "$HOME_OUT/wandb.env" || { event "wandb_meta failed"; return 1; }
  set -a; . "$HOME_OUT/wandb.env"; set +a
  main_args
  event "train: ZeRO $ZERO, save/eval every $PLAN_SAVE_STEPS/$PLAN_EVAL_STEPS steps, ${MAIN_ARGS[*]: -1}"
  watcher & WATCH_PID=$!
  : > "$LOCAL/lf-out.log"   # OOM check below: main-run output only (an A/B OOM is expected)
  # shellcheck disable=SC2086
  lf_train "$NODE_OUT" "$ZERO" dataset_dir="$DATA_DIR" "${MAIN_ARGS[@]}" $EXTRA_ARGS
  if [ "$RESUME_TEST" = 1 ] && [ ! -f "$HOME_OUT/resume_test.json" ]; then resume_test; fi
  wait_tpid; local rc=$?
  [ "$STOPPED" = 1 ] && return 0
  stop_watcher
  LAST_PROGRESS=0; status_once force || true
  if [ -f "$HOME_OUT/TRAIN_FAILED" ]; then event "training stopped: $(cat "$HOME_OUT/TRAIN_FAILED")"; return 1; fi
  if [ $rc -ne 0 ]; then
    # measured worst case (memcheck-8b-think, ZeRO-3, 20k rows): 86.4 of 96 GB;
    # a CUDA OOM later (fragmentation) -> the next attempt resumes with
    # expandable segments (untested in the A/B: only after a real OOM)
    if tail -c 4000000 "$LOCAL/lf-out.log" 2>/dev/null | grep -qE "CUDA out of memory|OutOfMemoryError"; then
      if [ -s "$HOME_OUT/alloc.env" ]; then
        event "CUDA OOM again (PYTORCH_CUDA_ALLOC_CONF=$(head -1 "$HOME_OUT/alloc.env"))"
      else
        echo "expandable_segments:True" > "$HOME_OUT/alloc.env"
        event "CUDA OOM: next attempt resumes with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (alloc.env)"
      fi
    fi
    event "LLaMA-Factory rc=$rc"; return "$rc"
  fi
  local last; last=$(json_get "$NODE_OUT/trainer_state.json" "['global_step']")
  # replace mode (8B: one ~110 GB home checkpoint + exports near the 200 GB home
  # quota): the home copy goes BEFORE the final export (training is over; the
  # node still holds its checkpoint + the final weights)
  if [ "${MIRROR_MODE:-copy}" = replace ] && [ -n "$last" ] && compgen -G "$HOME_OUT/resume/checkpoint-*" > /dev/null; then
    rm -rf "$HOME_OUT"/resume/checkpoint-*; event "home checkpoint copy deleted before the final export (replace mode: home quota)"
  fi
  [ -n "$last" ] && export_ckpt "$NODE_OUT" "$last" || { event "final export failed"; return 1; }
  cp "$NODE_OUT/trainer_state.json" "$HOME_OUT/" 2>/dev/null
  touch "$HOME_OUT/TRAIN_DONE"; event "TRAIN_DONE (final step $last)"
  # full checkpoints after the final export: the home copy goes (home quota for
  # GRPO) once this node holds the final one; the node copy stays until the user
  # confirms (runs/sft/<run>/DELETE_OK, user 12-30). 12-31: this line used to
  # delete the node copy too and lost the 8B checkpoint-265.
  if [ -f "$HOME_OUT/evals/step-$last/READY" ]; then
    local nc; nc=$(latest "$NODE_OUT")
    [ "${nc##*-}" = "$last" ] && rm -rf "$HOME_OUT"/resume/checkpoint-*
    if [ -f "$HOME_OUT/DELETE_OK" ]; then
      rm -rf "$NODE_OUT"/checkpoint-*; event "node checkpoints removed (DELETE_OK)"
    elif [ -n "$nc" ]; then
      printf '{"t": "%s", "host": "%s", "path": "%s", "step": %s, "why": "kept on the node until the user confirms (DELETE_OK, user 12-30)"}\n' \
        "$(date +%FT%T)" "$(hostname)" "$nc" "${nc##*-}" > "$HOME_OUT/resume/KEPT_ON_NODE"
      event "checkpoint $(basename "$nc") kept on $(hostname):$nc until the user confirms (DELETE_OK)"
    fi
  fi
  return 0
}

# -- 7. evals -----------------------------------------------------------------

eval_stage() {
  PHASE=eval
  [ "$EVAL_AFTER" = 1 ] || return 0
  local left; left=$(job_left_s)
  [ "$left" -ge "$EVAL_MIN_LEFT_S" ] || { tlog "evals: only ${left}s left -> next job"; return 0; }
  project_env || return 1
  [ -s "$HOME_OUT/evals/step-0/MODEL_ID" ] || { mkdir -p "$HOME_OUT/evals/step-0"; echo "${BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}" > "$HOME_OUT/evals/step-0/MODEL_ID"; }
  event "evals on GPUs ${CUDA_VISIBLE_DEVICES:-0,1}"
  IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
  eval_all "$HOME_OUT" "${gpus[@]}"; local rc=$?
  event "evals rc=$rc: $(tr '\n' ' ' < "$HOME_OUT/evals/SUMMARY.tsv" 2>/dev/null | cut -c1-400)"
  return "$rc"
}

backup_artifacts() {  # best effort, at job exit: thesis artifacts -> HF (backup_artifacts.sh)
  [ -n "${PYP:-}" ] || return 0   # no python env yet (job died early): nothing new to push
  PY=$PYP SRC=$SRC BACKUP_TIMEOUT_S=240 timeout -s KILL 300 \
    bash "${SRC:-$REPO}/jobs/sft/backup_artifacts.sh" > "$LOCAL/backup.log" 2>&1
  tlog "artifacts backup rc=$?: $(grep -c 'backup ok' "$LOCAL/backup.log") ok, $(grep -c 'backup FAILED' "$LOCAL/backup.log") failed"
}

# -- mid-training eval ------------------------------------------------------------
# A job that stopped training early to evaluate (runs/ops/train-in-2070934.sh):
# export the newest COMPLETE checkpoint (evals/step-N, KEEP, + HF), then evaluate
# everything waiting (that step, an epoch export, step-0's probe). Training is
# untouched: the next job resumes from the same checkpoint.
mid_eval() {
  PHASE=eval
  local c="" d
  for d in $(ls -d "$NODE_OUT"/checkpoint-* 2>/dev/null | grep -v '\.part$' | sort -Vr); do
    ckpt_complete "$d" && { c=$d; break; }
  done
  [ -n "$c" ] || { event "mid-training eval: no complete checkpoint"; return 1; }
  project_env || return 1
  event "mid-training eval: $(basename "$c") (training stopped early for it; the next job resumes)"
  export_ckpt "$c" "${c##*-}" || return 1
  EVAL_AFTER=1 EVAL_MIN_LEFT_S=${MID_EVAL_MIN_LEFT_S:-1200} "${MID_EVAL_FN:-eval_stage}"
}

mid_eval_main() {  # entry point (like train_main, but only mid_eval)
  mkdir -p "$HOME_OUT"
  trap on_stop USR1 TERM
  trap 'cleanup_pids "${PIDS[@]}"; backup_artifacts' EXIT
  PIDS=()
  SRC=${SRC:-${CODE:-$REPO}}; [ -d "$LOCAL/code/.git" ] && SRC=$LOCAL/code   # the training run's clone (CODE_REV)
  export PYTHONPATH=$SRC/src
  mid_eval
}

# -- stop + main --------------------------------------------------------------

on_stop() {  # USR1 (15 min before the limit) / TERM
  STOPPED=1
  event "stop signal in phase $PHASE"
  case $PHASE in
    train)
      local t=0
      while saving && [ $t -lt 600 ]; do sleep 10; t=$((t + 10)); done
      [ $t -gt 0 ] && tlog "waited ${t}s for a checkpoint save"
      stop_group "$TPID"; stop_watcher
      rsync -a "$NODE_OUT"/trainer_log.jsonl "$HOME_OUT"/ 2>/dev/null
      event "stopped; next job resumes from $(basename "$(latest "$NODE_OUT")")"
      exit 0 ;;
    zero-ab) stop_group "$TPID"; exit 0 ;;
    eval) eval_stop ;;
    *) stop_group "$BG_PID"; [ -n "${SERVE_PID:-}" ] && kill "$SERVE_PID" 2>/dev/null; exit 0 ;;
  esac
}

train_main() {
  mkdir -p "$HOME_OUT"
  run_lock || return 0   # another copy of this run is alive (other node): nothing to do
  trap on_stop USR1 TERM
  trap 'stop_group "$TPID"; stop_watcher; cleanup_pids "${PIDS[@]}"; backup_artifacts; run_unlock' EXIT
  PIDS=()
  SRC=${SRC:-${CODE:-$REPO}}
  if [ -n "${CODE_REV:-}" ]; then
    SRC=$LOCAL/code
    git clone -q https://github.com/kapitan05/mas-deepr-eden.git "$SRC" && git -C "$SRC" checkout -q "$CODE_REV" \
      || { echo "cannot clone mas-deepr-eden $CODE_REV"; return 1; }
  fi
  export PYTHONPATH=$SRC/src
  # Optional ModelProfile (MODEL_PROFILE or worker's TASK_PROFILE): fills unset
  # config/template/tokenizer/thinking vars while keeping 4B defaults untouched.
  if [ -n "${MODEL_PROFILE:-${TASK_PROFILE:-}}" ] && [ -f "$SRC/jobs/sft/_profile.sh" ]; then
    . "$SRC/jobs/sft/_profile.sh"
    load_profile_vars "${MODEL_PROFILE:-${TASK_PROFILE:-}}" || return 1
    [ -z "${CFG:-}" ] && [ -n "$PROFILE_SFT_CONFIG" ] && CFG=$SRC/$PROFILE_SFT_CONFIG
    BASE_MODEL=${BASE_MODEL:-$PROFILE_MODEL_ID}
    TOKENIZER=${TOKENIZER:-$PROFILE_TOKENIZER}
    CUTOFF_LEN=${CUTOFF_LEN:-$PROFILE_CUTOFF_LEN}
    LF_TEMPLATE=${LF_TEMPLATE:-$PROFILE_LF_TEMPLATE}
    THINKING=${THINKING:-$PROFILE_THINKING}
    THINKING_BOOL=${THINKING_BOOL:-$PROFILE_THINKING_BOOL}
    REASONING_PARSER=${REASONING_PARSER:-$PROFILE_REASONING_PARSER}
    DISABLE_THINKING_IN_REQUEST=${DISABLE_THINKING_IN_REQUEST:-$PROFILE_DISABLE_THINKING_IN_REQUEST}
    CHAT_TEMPLATE=${CHAT_TEMPLATE:-$PROFILE_CHAT_TEMPLATE}
    EVAL_MAX_LEN=${EVAL_MAX_LEN:-$PROFILE_MAX_MODEL_LEN}
    EVAL_TEMPERATURE=${EVAL_TEMPERATURE:-$PROFILE_TEMPERATURE}
    EVAL_TOP_P=${EVAL_TOP_P:-$PROFILE_TOP_P}
    export BASE_MODEL TOKENIZER CUTOFF_LEN LF_TEMPLATE THINKING THINKING_BOOL \
      REASONING_PARSER DISABLE_THINKING_IN_REQUEST CHAT_TEMPLATE \
      EVAL_MAX_LEN EVAL_TEMPERATURE EVAL_TOP_P
  fi
  CFG=${CFG:-$SRC/sft/configs/qwen3-4b-sft.yaml}
  event "job start: run=$RUN code=$(git -C "$SRC" rev-parse --short HEAD 2>/dev/null || echo home) gpus=${CUDA_VISIBLE_DEVICES:-?} left=$(job_left_s)s"
  df -h /tmp | tail -1
  if [ -f "$HOME_OUT/TRAIN_FAILED" ]; then
    event "TRAIN_FAILED present ($(cat "$HOME_OUT/TRAIN_FAILED")): needs a fix; exiting"; return 1
  fi
  if [ ! -f "$HOME_OUT/TRAIN_DONE" ]; then
    data_stage || return 1
    lf_env || return 1
    plan_stage || return 1
    zero_ab || return 1
    if [ "$AB_ONLY" = 1 ]; then
      cp "$LOCAL/ab_data.json" "$HOME_OUT/zero_ab_data.json" 2>/dev/null
      touch "$HOME_OUT/AB_DONE"; event "AB_ONLY: A/B done, ZeRO $ZERO (no training)"; return 0
    fi
    train_stage || return 1
    [ "$STOPPED" = 1 ] && return 0
  else
    tlog "TRAIN_DONE already: evaluation only"
  fi
  eval_stage
}
