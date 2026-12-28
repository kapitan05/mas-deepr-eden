#!/bin/bash
# Board task (W2): training data for the 8B thinking SFT run. Teacher
# Qwen3-235B-Thinking (profile qwen3-235b-think, TP=2 over both GPUs) ->
# judge gpt-oss-120b filter -> LLaMA-Factory export (template qwen3,
# Qwen3-8B token counts, cutoff 20480). Every phase resumes where the last
# attempt stopped:
#   0. pool      $PROMPTS from the v2 pool (data/think_pool.py --all-kept:
#                every question the 4B run trained on) if missing; its sha is
#                pinned in $OUT/POOL_SHA at the first generation (a changed
#                pool mid-run -> exit 2, needs a human)
#   gate         Gate B (sft/think_gate.py) on the teacher probe report in
#                $GATE_DIR: pass -> $GATE_DIR/APPROVED, generation starts in
#                this same slot; fail -> GATE_FAILED.json, exit 2 (a human
#                decides: touch APPROVED to override). VETO there blocks.
#   1. generate  jobs/sft/generate.sbatch FILTER=0 (teacher + MCP + generate.py
#                + raw export) until every pool question is done or failed
#   2. data      train_lib data_stage: data_ready.py decides -> judge + filter
#                (score cache, resumable) -> export without the in-domain eval
#                set + its near-duplicates -> data_ready rc 0
#   3. checks    export: rows, roles, <think> share of assistant turns ->
#                $OUT/EXPORT_DONE (json; the sft-8b-think task waits for it)
# GEN_LIMIT=N: only the first N pool questions (the pool is ordered so every
# prefix is stratified). Exit 0 = EXPORT_DONE, 75 = stopped / time left too
# short (the next attempt continues), else a failure (retry, then parked).
#   task: TASK_PROFILE=qwen3-235b-think bash jobs/sft/gen_task.sh
# Logs: the task log; generation: logs/sft-generate-<job>.local.out;
# milestones: runs/sft/$RUN/events.log (shared with the training run).
set -uo pipefail
SRC=${SRC:-${CODE:-$HOME/mas-deepr-eden}}
unset CODE_REV   # always the worker's code snapshot ($CODE), never a re-clone
. "$SRC/jobs/sft/_common.sh"
. "$SRC/jobs/sft/_profile.sh"
abs() { case "$1" in /*) echo "$1" ;; *) echo "$REPO/$1" ;; esac; }

PROFILE=${MODEL_PROFILE:-${TASK_PROFILE:-qwen3-235b-think}}
load_profile_vars "$PROFILE" || exit 2
RUN=${RUN:-qwen3-8b-think}                       # events.log of the SFT run
OUT=$(abs "${OUT:-runs/gen/v3-think}")
PROMPTS=$(abs "${PROMPTS:-runs/data/prompts_think.jsonl}")
SFT_OUT=$(abs "${SFT_OUT:-runs/data/sft-8b-think}")
SFT_RAW_OUT=$(abs "${SFT_RAW_OUT:-${SFT_OUT}-raw}")
POOL_SRC=$(abs "${POOL_SRC:-runs/data/prompts_v2.jsonl}")
POOL_VERDICTS=$(abs "${POOL_VERDICTS:-runs/gen/v2/filtered.verdicts.jsonl}")
POOL_ARGS=${POOL_ARGS:---all-kept}               # or e.g. "--quota musique=800 --hard-fraction 0.3"
GATE=${GATE:-1}                                  # 0: no Gate B check (manual runs)
GATE_DIR=$(abs "${GATE_DIR:-runs/probes/teacher-think}")
_train_exclude() {  # in-domain eval + every non-empty train_exclude_*.jsonl (as train_lib)
  local f out=$REPO/runs/data/eval/indomain.jsonl
  for f in "$REPO"/runs/data/eval/train_exclude_*.jsonl; do [ -s "$f" ] && out="$out $f"; done
  echo "$out"
}
EXCLUDE=${EXCLUDE:-$(_train_exclude)}
POOL_EXCLUDE=${POOL_EXCLUDE:-$EXCLUDE$([ -s "$REPO/runs/data/rl_prompts.jsonl" ] && echo " $REPO/runs/data/rl_prompts.jsonl")}
GEN_LIMIT=${GEN_LIMIT:-}
MIN_GEN_LEFT_S=${MIN_GEN_LEFT_S:-5400}           # teacher load ~20-40 min: not worth less
MIN_DATA_LEFT_S=${MIN_DATA_LEFT_S:-2400}
FILTER_POLICY=${FILTER_POLICY-step_drop}        # filter output must use it (data_ready)
MIN_ROWS=${MIN_ROWS:-1000}                       # export sanity floor
MIN_THINK_FRAC=${MIN_THINK_FRAC:-0.5}            # assistant turns with <think> (export check)
GEN_SBATCH=${GEN_SBATCH:-$SRC/jobs/sft/generate.sbatch}
export TOKENIZER=${TOKENIZER:-$PROFILE_TOKENIZER} CUTOFF_LEN=${CUTOFF_LEN:-$PROFILE_CUTOFF_LEN}
export LF_TEMPLATE=${LF_TEMPLATE:-$PROFILE_LF_TEMPLATE} THINKING_BOOL=${THINKING_BOOL:-$PROFILE_THINKING_BOOL}
export CHAT_TEMPLATE=${CHAT_TEMPLATE:-$PROFILE_CHAT_TEMPLATE}
HOME_RUN=$REPO/runs/sft/$RUN; mkdir -p "$HOME_RUN" "$OUT"
T0=$(date +%s); STOP=0; CHILD=
log() { echo "$(date +%F' '%T) [gen-task] $*"; }
event() { log "$*"; echo "$(date +%F' '%T) job=${SLURM_JOB_ID:-manual} node=$(hostname) [data] $*" >> "$HOME_RUN/events.log"; }
left_s() {  # seconds until the worker's deadline (TASK_DEADLINE), else 24 h
  echo $(( ${TASK_DEADLINE:-$(( T0 + 86400 ))} - $(date +%s) ))
}
stopped() { [ "$STOP" = 1 ] && log "stop requested: exiting (75)"; }
on_signal() { STOP=1; [ -n "$CHILD" ] && kill -USR1 "$CHILD" 2>/dev/null; }
trap on_signal USR1
trap 'STOP=1' TERM   # the worker TERMs the whole group: children get it directly
wait_child() {  # wait_child PID -> its rc (signal-safe)
  local rc; CHILD=$1
  while true; do wait "$CHILD"; rc=$?; kill -0 "$CHILD" 2>/dev/null || break; done
  CHILD=; return "$rc"
}
data_ready() {  # -> data_ready.py rc (0 ready, 10 export, 11 filter, 12 gen, 13 missing)
  local pair extra=()  # extra sets pinned by the filter (train_lib.sh pin_extras)
  [ -f "$OUT/extra_sets.txt" ] && while read -r pair; do [ -n "$pair" ] && extra+=(--extra "$pair"); done < "$OUT/extra_sets.txt"
  # shellcheck disable=SC2086
  python3 "$SRC/src/mas_deepr_eden/sft/data_ready.py" --prompts "$PROMPTS_EFF" \
    --gen-dir "$OUT" --filtered "$OUT/filtered.jsonl" --data-dir "$SFT_OUT" --exclude $EXCLUDE \
    "${extra[@]}" ${FILTER_POLICY:+--filter-policy "$FILTER_POLICY"}
}
venv() {  # project venv (node-local; generate.sbatch reuses it: same LOCAL)
  [ -x "$LOCAL/venv/bin/python" ] && return 0
  (cd "$SRC" && UV_PROJECT_ENVIRONMENT=$LOCAL/venv uv sync --frozen -q) || return 1
}
log "profile=$PROFILE_NAME teacher=$PROFILE_MODEL_ID out=$OUT sft_out=$SFT_OUT tokenizer=$TOKENIZER" \
  "template=$LF_TEMPLATE cutoff=$CUTOFF_LEN thinking=$THINKING_BOOL left=$(left_s)s code=${CODE_SHA:-?}"
[ "$THINKING_BOOL" = true ] || log "WARNING: profile $PROFILE_NAME is not a thinking profile"
if [ -s "$OUT/EXPORT_DONE" ]; then log "EXPORT_DONE already: $(head -c 300 "$OUT/EXPORT_DONE")"; exit 0; fi
for e in $EXCLUDE; do [ -s "$e" ] || { log "exclusion file missing: $e"; exit 2; }; done

# -- 0. pool ---------------------------------------------------------------------
if [ ! -s "$PROMPTS" ] || [ ! -s "$PROMPTS.report.json" ]; then
  venv || { log "uv sync failed"; exit 1; }
  log "building the pool -> $PROMPTS"
  # shellcheck disable=SC2086
  "$LOCAL/venv/bin/python" -m mas_deepr_eden.data.think_pool --prompts "$POOL_SRC" \
    --verdicts "$POOL_VERDICTS" --exclude $POOL_EXCLUDE --out "$PROMPTS" $POOL_ARGS \
    || { log "think_pool failed"; exit 1; }
  event "pool built: $(wc -l < "$PROMPTS") questions -> $PROMPTS"
fi
PROMPTS_EFF=$PROMPTS
if [ -n "$GEN_LIMIT" ]; then
  PROMPTS_EFF=${PROMPTS%.jsonl}.first-$GEN_LIMIT.jsonl
  [ -s "$PROMPTS_EFF" ] || { head -n "$GEN_LIMIT" "$PROMPTS" > "$PROMPTS_EFF.tmp" && mv "$PROMPTS_EFF.tmp" "$PROMPTS_EFF"; }
fi
SHA=$(sha256sum "$PROMPTS_EFF" | cut -c1-64)
if [ -s "$OUT/POOL_SHA" ] && [ "$(cat "$OUT/POOL_SHA")" != "$SHA" ]; then
  log "pool changed since generation started ($OUT/POOL_SHA != sha of $PROMPTS_EFF): needs a human"
  exit 2
fi
N_POOL=$(wc -l < "$PROMPTS_EFF")
log "pool $PROMPTS_EFF: $N_POOL questions, sha $SHA"

# -- gate B (before any teacher GPU time) ------------------------------------------
if [ "$GATE" = 1 ]; then
  if [ -e "$GATE_DIR/VETO" ]; then event "Gate B: VETO in $GATE_DIR: not generating (rm VETO + qctl release to go on)"; exit 2; fi
  if [ ! -e "$GATE_DIR/APPROVED" ]; then
    venv || { log "uv sync failed"; exit 1; }
    "$LOCAL/venv/bin/python" -m mas_deepr_eden.sft.think_gate --probe-dir "$GATE_DIR" \
      --pool "$PROMPTS_EFF" --cutoff "$CUTOFF_LEN" \
      ${PROFILE_MAX_COMPLETION_LEN:+--max-tokens "$PROFILE_MAX_COMPLETION_LEN"} > "$LOCAL/gate.json"; G=$?
    case $G in
      0) event "Gate B auto-APPROVED: $(head -c 500 "$LOCAL/gate.json")" ;;
      3) event "Gate B FAILED: $(head -c 700 "$LOCAL/gate.json") -> needs a human (details $GATE_DIR/GATE_FAILED.json; to override: touch $GATE_DIR/APPROVED + qctl release gen-8b-think)"
         exit 2 ;;
      *) event "Gate B check error rc=$G: $(head -c 300 "$LOCAL/gate.json")"; exit 2 ;;
    esac
  else
    log "Gate B: approved before ($(head -c 200 "$GATE_DIR/APPROVED" | tr '\n' ' '))"
  fi
fi

# -- 1. generation -----------------------------------------------------------------
data_ready > "$LOCAL/data_ready.json"; RC=$?
log "data_ready rc=$RC $(cat "$LOCAL/data_ready.json")"
[ "$RC" -eq 13 ] && { log "an input is missing"; exit 2; }
if [ "$RC" -eq 12 ]; then
  stopped && exit 75
  [ "$(left_s)" -ge "$MIN_GEN_LEFT_S" ] || { log "only $(left_s)s left: generation next time"; exit 75; }
  [ -s "$OUT/POOL_SHA" ] || echo "$SHA" > "$OUT/POOL_SHA"
  venv || { log "uv sync failed"; exit 1; }
  stopped && exit 75
  event "generation: teacher $PROFILE_MODEL_ID on $N_POOL questions ($(cat "$LOCAL/data_ready.json" | head -c 200))"
  ( export MODEL_PROFILE=$PROFILE SRC TASK_LOCAL=$LOCAL OUT FILTER=0 SFT_RAW_OUT \
      STUDENT_TOKENIZER=$TOKENIZER RUN_NAME=${RUN_NAME:-gen-8b-think} \
      OBS_TRACE_SAMPLE=${OBS_TRACE_SAMPLE:-0.02} CONC=${CONC:-24}
    exec bash "$GEN_SBATCH" "$PROMPTS_EFF" ) &
  wait_child $!; RC=$?
  log "generate.sbatch rc=$RC (stop=$STOP); its log: $REPO/logs/sft-generate-${SLURM_JOB_ID:-manual}.local.out"
  [ "$STOP" = 1 ] && { event "generation stopped (USR1/TERM): next attempt continues"; exit 75; }
  [ "$RC" -eq 0 ] || { event "generation failed rc=$RC"; exit "$RC"; }
  data_ready > "$LOCAL/data_ready.json"; RC=$?
  log "data_ready rc=$RC $(cat "$LOCAL/data_ready.json")"
  if [ "$RC" -eq 12 ]; then  # generate.py stopped by itself (exit 3) with work left
    event "generation interrupted with work left: next attempt continues"; exit 75
  fi
  event "generation complete: $(cat "$LOCAL/data_ready.json" | head -c 300)"
fi

# -- 2. judge + filter + export (train_lib data_stage) ------------------------------
if [ "$RC" -ne 0 ]; then
  stopped && exit 75
  [ "$(left_s)" -ge "$MIN_DATA_LEFT_S" ] || { log "only $(left_s)s left: filter/export next time"; exit 75; }
  ( export RUN DATA_DIR=$SFT_OUT GEN_DIR=$OUT PROMPTS=$PROMPTS_EFF EXCLUDE GEN_FALLBACK=0 DATA_CHECK=1
    . "$SRC/jobs/sft/train_lib.sh"
    PIDS=()
    data_stop() {
      event "stop signal in the data phase (filter resumes from its score cache)"
      stop_group "${BG_PID:-}"; [ -n "${SERVE_PID:-}" ] && stop_server "$SERVE_PID"
      exit 75
    }
    trap data_stop USR1 TERM
    trap 'cleanup_pids "${PIDS[@]}"; [ -n "${SERVE_PID:-}" ] && stop_server "$SERVE_PID"' EXIT
    data_stage ) &
  wait_child $!; RC=$?
  [ "$STOP" = 1 ] && exit 75
  [ "$RC" -eq 75 ] && exit 75
  [ "$RC" -eq 0 ] || { event "data stage failed rc=$RC"; exit "$RC"; }
  data_ready > "$LOCAL/data_ready.json"; RC=$?
  [ "$RC" -eq 0 ] || { log "data still not ready (rc=$RC): $(cat "$LOCAL/data_ready.json")"; exit 1; }
fi

# -- 3. export checks -> EXPORT_DONE ----------------------------------------------
python3 - "$SFT_OUT" "$OUT" "$PROMPTS_EFF" "$MIN_ROWS" "$MIN_THINK_FRAC" "$THINKING_BOOL" \
  "${CODE_SHA:-}" "$SHA" "$PROMPTS" > "$LOCAL/export_done.json" <<'PY'
import json, sys, time
from pathlib import Path
sft, gen, pool, min_rows, min_think, thinking, code, sha, pool_full = sys.argv[1:]
stats = json.loads((Path(sft) / "dataset_stats.json").read_text())
main = stats["mas_deepr_sft"]
info = json.loads((Path(sft) / "dataset_info.json").read_text())
problems = []
if main["records"] < int(min_rows):
    problems.append(f"only {main['records']} training rows (< {min_rows})")
for role in ("manager", "browser", "synthesizer"):
    if not main["by_role"].get(role):
        problems.append(f"no {role} rows")
    if f"mas_deepr_sft_val_{role}" not in info:
        problems.append(f"no val set for {role}")
turns = think = 0
with (Path(sft) / "mas_deepr_sft.jsonl").open(encoding="utf-8") as f:
    for line in f:
        for m in json.loads(line)["conversations"]:
            if m["from"] in ("gpt", "function_call"):
                turns += 1
                think += m["value"].lstrip().startswith("<think>")
frac = think / turns if turns else 0.0
if thinking == "true" and frac < float(min_think):
    problems.append(f"only {frac:.1%} of assistant turns carry <think> (< {float(min_think):.0%})")
fstats = json.loads((Path(gen) / "filtered.stats.json").read_text())
rep = Path(pool_full + ".report.json")
out = {
    "time": time.strftime("%F %T"), "code": code, "problems": problems,
    "pool": {"file": pool, "questions": sum(1 for _ in open(pool, encoding="utf-8")), "sha256": sha,
             "ids_sha256": json.loads(rep.read_text()).get("ids_sha256") if rep.is_file() else None},
    "filter": {k: fstats.get(k) for k in ("input_questions", "kept_questions", "kept_records",
                                           "question_yield", "kept_by_role", "trajectory_rejects")},
    "export": {k: main.get(k) for k in ("records", "questions", "by_role", "by_source", "tokens")},
    "think_share_of_assistant_turns": round(frac, 4), "assistant_turns": turns,
    "inputs": stats.get("inputs"), "exclude_files": stats.get("exclude_files"),
}
print(json.dumps(out))
sys.exit(1 if problems else 0)
PY
RC=$?
if [ "$RC" -ne 0 ]; then
  event "export checks FAILED: $(head -c 600 "$LOCAL/export_done.json")"
  cp "$LOCAL/export_done.json" "$OUT/EXPORT_CHECK_FAILED.json" 2>/dev/null
  exit 1
fi
cp "$LOCAL/export_done.json" "$OUT/EXPORT_DONE.tmp" && mv "$OUT/EXPORT_DONE.tmp" "$OUT/EXPORT_DONE"
rm -f "$OUT/EXPORT_CHECK_FAILED.json"
event "EXPORT_DONE: $(python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print(json.dumps({k:d[k] for k in ("export","think_share_of_assistant_turns")})[:400])' "$OUT/EXPORT_DONE")"
exit 0
