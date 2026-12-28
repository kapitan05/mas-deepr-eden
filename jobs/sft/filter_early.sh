#!/bin/bash
# Early filter (user decision 2026-12-28 #4): while the main generation still
# runs elsewhere, judge its FINISHED questions on a free node. Scores go to
# $OUT/filtered.early.cache.jsonl, which the main filter reads as a seed
# (train_lib.sh filter_data, cache_seed), so the final filter only judges the
# rest. Its kept-records output stays node-local (never training data).
#
# Env: OUT (default runs/gen/v3-think), PROMPTS (runs/data/prompts_think.jsonl),
#      TASK_PROFILE (teacher profile: tokenizer / cutoff / thinking for counting).
# Exit 0: done ($OUT/FILTER_EARLY_DONE) or nothing to do (the main filter already
# finished with the step-drop policy); 75: stopped (USR1/TERM; resumes from the
# early cache); other: setup failed.
set -uo pipefail
SRC=${SRC:-${CODE:-$HOME/mas-deepr-eden}}
unset CODE_REV
. "$SRC/jobs/sft/_common.sh"
. "$SRC/jobs/sft/_profile.sh"
abs() { case "$1" in /*) echo "$1" ;; *) echo "$REPO/$1" ;; esac; }
PROFILE=${MODEL_PROFILE:-${TASK_PROFILE:-qwen3-235b-think}}
load_profile_vars "$PROFILE" || exit 2
RUN=${RUN:-qwen3-8b-think}
OUT=$(abs "${OUT:-runs/gen/v3-think}")
PROMPTS=$(abs "${PROMPTS:-runs/data/prompts_think.jsonl}")
export TOKENIZER=${TOKENIZER:-$PROFILE_TOKENIZER} CUTOFF_LEN=${CUTOFF_LEN:-$PROFILE_CUTOFF_LEN}
export THINKING_BOOL=${THINKING_BOOL:-$PROFILE_THINKING_BOOL} CHAT_TEMPLATE=${CHAT_TEMPLATE:-$PROFILE_CHAT_TEMPLATE}
MARK=$OUT/FILTER_EARLY_DONE
SNAP=$LOCAL/early
HOME_RUN=$REPO/runs/sft/$RUN; mkdir -p "$HOME_RUN"
log() { echo "$(date +%F' '%T) [filter-early] $*"; }
event() { log "$*"; echo "$(date +%F' '%T) job=${SLURM_JOB_ID:-manual} node=$(hostname) [filter-early] $*" >> "$HOME_RUN/events.log"; }

if [ -s "$OUT/filtered.stats.json" ] && grep -q '"filter_policy": *"step_drop"' "$OUT/filtered.stats.json"; then
  echo "$(date +%F' '%T) main filter already finished: nothing to do" > "$MARK"
  event "main filter already finished: nothing to do"; exit 0
fi

# snapshot: only questions in done.jsonl, only complete lines (shards are being mirrored)
rm -rf "$SNAP"; mkdir -p "$SNAP/records" || exit 1
python3 - "$OUT" "$SNAP/records" > "$SNAP/snapshot.json" <<'PY' || { event "snapshot failed"; exit 1; }
import json, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
done = set()
if (src / "done.jsonl").exists():
    for line in (src / "done.jsonl").open(encoding="utf-8"):
        try:
            done.add(json.loads(line)["question_id"])
        except (ValueError, KeyError, TypeError):
            pass
n = 0
for shard in sorted(src.glob("records-*.jsonl")):
    keep = []
    for line in shard.open(encoding="utf-8"):
        if not line.endswith("\n"):
            continue
        try:
            qid = json.loads(line).get("question_id")
        except ValueError:
            continue
        if qid in done:
            keep.append(line)
    n += len(keep)
    (dst / shard.name).write_text("".join(keep), encoding="utf-8")
print(json.dumps({"questions": len(done), "records": n}))
PY
event "snapshot of finished questions: $(cat "$SNAP/snapshot.json")"

( export RUN GEN_DIR=$OUT PROMPTS DATA_CHECK=1 GEN_FALLBACK=0
  . "$SRC/jobs/sft/train_lib.sh"
  early_stop() {
    event "stop signal: early filter stops (its cache keeps the scores so far)"
    stop_group "${BG_PID:-}"; [ -n "${SERVE_PID:-}" ] && stop_server "$SERVE_PID"
    exit 75
  }
  trap early_stop USR1 TERM
  trap '[ -n "${SERVE_PID:-}" ] && stop_server "$SERVE_PID"' EXIT
  project_env || exit 1
  seeds=()  # the main cache + those of the declared extra sets (read-only)
  for g in "$OUT" $(cut -d: -f2 "$OUT/extra_candidates.txt" 2>/dev/null); do
    g=$(abs "$g"); [ -s "$g/filtered.cache.jsonl" ] && seeds+=("$g/filtered.cache.jsonl")
  done
  extra=(--set max_tokens="$CUTOFF_LEN" --set tokenizer="$TOKENIZER" --set thinking="$THINKING_BOOL")
  [ -n "${CHAT_TEMPLATE:-}" ] && extra+=(--set chat_template="$SRC/$CHAT_TEMPLATE")
  [ ${#seeds[@]} -gt 0 ] && extra+=(--set "cache_seed=[$(IFS=,; echo "${seeds[*]}")]")
  event "serving judge $JUDGE_MODEL (seeds: ${#seeds[@]})"
  # shellcheck disable=SC2046
  HF_HOME=$JUDGE_HF_HOME serve judge "$JUDGE_MODEL" 0 3600 --max-model-len 65536 \
    --gpu-memory-utilization 0.92 $(attn_flag) || exit 1
  run_bg "$PYP" -m mas_deepr_eden.sft.filter --config "$SRC/sft/configs/filter.yaml" \
    --set records="[$SNAP/records]" --set prompts="$PROMPTS" --set out="$SNAP/filtered.jsonl" \
    --set cache_out="$OUT/filtered.early.cache.jsonl" "${extra[@]}" \
    --set judge_model="$JUDGE_MODEL" --set judge_base_url="$SERVE_URL" \
    --set judge_self_hosted=true --set judge_concurrency=32
  rc=$?; event "early filter rc=$rc"; exit "$rc" ) &
CHILD=$!
trap 'kill -USR1 $CHILD 2>/dev/null' USR1
trap 'kill -TERM $CHILD 2>/dev/null' TERM
while true; do wait "$CHILD"; RC=$?; kill -0 "$CHILD" 2>/dev/null || break; done
[ "$RC" -eq 75 ] && exit 75
# best effort: scores are cached even if the filter stopped on grading errors
{ date +%F' '%T; echo "rc=$RC"; cat "$SNAP/snapshot.json"; wc -l < "$OUT/filtered.early.cache.jsonl" 2>/dev/null; } > "$MARK"
event "FILTER_EARLY_DONE (rc=$RC, cache lines $(wc -l < "$OUT/filtered.early.cache.jsonl" 2>/dev/null || echo 0))"
exit 0
