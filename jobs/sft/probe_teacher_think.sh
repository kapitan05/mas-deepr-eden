#!/bin/bash
# Milestone 2.2 — Thinking Teacher Probe (W2, ~1 h).
#
# Serves QuantTrio/Qwen3-235B-A22B-Thinking-2507-AWQ (TP=2, --reasoning-parser qwen3)
# on 50 probe questions via jobs/sft/generate.sbatch, optionally runs the
# gpt-oss-120b filter (FILTER=1 default) + template:qwen3 export using the
# Qwen/Qwen3-8B student tokenizer, then produces:
#   - context_report.json (re-tokenized for Qwen/Qwen3-8B thinking)
#   - traces.html (interactive viewer with collapsible <think> blocks)
#   - probe_report.json (throughput q/h, yield %, Browser tool calls/q,
#     <think> length per role, Gate B recommendation)
#
# Worker-ready (W2):
#   TASK_PROFILE=qwen3-235b-think bash jobs/sft/probe_teacher_think.sh
set -uo pipefail

SRC=${SRC:-${CODE:-$HOME/mas-deepr-eden}}
. "$SRC/jobs/sft/_common.sh"

HOME_OUT=${OUT:-$REPO/runs/probes/teacher-think}
case "$HOME_OUT" in /*) ;; *) HOME_OUT=$REPO/$HOME_OUT ;; esac
mkdir -p "$HOME_OUT"

# Use probe50.jsonl if present, otherwise sample 50 questions from prompts_v2.jsonl.
PROMPTS=${PROMPTS:-$REPO/runs/data/probe50.jsonl}
case "$PROMPTS" in /*) ;; *) PROMPTS=$REPO/$PROMPTS ;; esac
if [ ! -s "$PROMPTS" ]; then
  PROMPTS=$HOME_OUT/prompts50.jsonl
  if [ ! -s "$PROMPTS" ]; then
    SRC_POOL=$REPO/runs/data/prompts_v2.jsonl
    test -s "$SRC_POOL" || { echo "missing $REPO/runs/data/probe50.jsonl and $SRC_POOL"; exit 1; }
    echo "probe50.jsonl absent -> sampling 50 questions from $SRC_POOL"
    python3 - "$SRC_POOL" "$PROMPTS" <<'PY'
import json, random, sys
src, dst = sys.argv[1], sys.argv[2]
rows = [line for line in open(src, encoding="utf-8") if line.strip()]
rng = random.Random(0)
pick = rng.sample(rows, min(50, len(rows)))
with open(dst, "w", encoding="utf-8") as f:
    f.writelines(pick)
print(f"wrote {len(pick)} probe questions -> {dst}")
PY
  fi
fi

# Give generate.sbatch an isolated node-local subdir so its venv & scratch stay intact
# for our post-run context_report + probe_report step.
GEN_LOCAL=$LOCAL/gen
mkdir -p "$GEN_LOCAL"

echo "probe_teacher_think: profile=qwen3-235b-think prompts=$PROMPTS out=$HOME_OUT filter=${FILTER:-1}"
T0=$SECONDS
MODEL_PROFILE=qwen3-235b-think \
  TASK_PROFILE=qwen3-235b-think \
  SRC="$SRC" \
  TASK_LOCAL="$GEN_LOCAL" \
  OUT="$HOME_OUT" \
  SFT_RAW_OUT="$HOME_OUT/export-raw" \
  SFT_OUT="$HOME_OUT/export-filtered" \
  STUDENT_TOKENIZER="${STUDENT_TOKENIZER:-Qwen/Qwen3-8B}" \
  CUTOFF_LEN="${CUTOFF_LEN:-20480}" \
  LF_TEMPLATE="${LF_TEMPLATE:-qwen3}" \
  FILTER="${FILTER:-1}" \
  CONC="${CONC:-16}" \
  OBS_TRACE_SAMPLE="${OBS_TRACE_SAMPLE:-1.0}" \
  RUN_NAME="${RUN_NAME:-probe-teacher-think}" \
  bash "$SRC/jobs/sft/generate.sbatch" "$PROMPTS" &
GEN_PID=$!
trap 'kill -USR1 $GEN_PID 2>/dev/null || true' USR1
wait "$GEN_PID"; RC=$?
while [ "$RC" -eq 138 ] || [ "$RC" -eq 158 ]; do wait "$GEN_PID"; RC=$?; done
ELAPSED=$((SECONDS - T0))

if [ "$RC" -ne 0 ]; then
  echo "probe_teacher_think: generate.sbatch rc=$RC"
  exit "$RC"
fi

# If generate.sbatch was interrupted (rc=0 with incomplete done.jsonl), exit 75 so
# the worker resumes cleanly without falsely marking DONE.
N_PROMPTS=$(wc -l < "$PROMPTS")
N_DONE=$(wc -l < "$HOME_OUT/done.jsonl" 2>/dev/null || echo 0)
N_FAILED=$(wc -l < "$HOME_OUT/failed.jsonl" 2>/dev/null || echo 0)
if [ $((N_DONE + N_FAILED)) -lt "$N_PROMPTS" ]; then
  echo "probe_teacher_think: partial progress ($N_DONE done + $N_FAILED failed < $N_PROMPTS) -> exiting 75 to resume"
  exit 75
fi

# Reuse generate.sbatch's node-local venv (fast) or sync fresh if absent.
export UV_PROJECT_ENVIRONMENT=$GEN_LOCAL/venv
if [ ! -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]; then
  (cd "$SRC" && uv sync --frozen) || exit 1
fi
PY=$UV_PROJECT_ENVIRONMENT/bin/python
export HF_HOME=${TEACHER_HF_HOME:-/tmp/$USER-hf}
export WANDB_PROJECT=${WANDB_PROJECT:-mas-deepr-eden}
export WANDB_DIR=$LOCAL/wandb
mkdir -p "$WANDB_DIR"

"$PY" -m mas_deepr_eden.obs.context_report "$HOME_OUT" --prompts "$PROMPTS" \
  --profile qwen3-8b-think --out "$HOME_OUT/context.json" \
  > "$HOME_OUT/context_report.log" 2>&1 || echo "obs.context_report warning"

"$PY" -m mas_deepr_eden.obs.viewer "$HOME_OUT" --prompts "$PROMPTS" \
  --out "$HOME_OUT/traces.html" \
  > "$HOME_OUT/viewer.log" 2>&1 || echo "obs.viewer warning"

echo "=== PROBE_TEACHER_THINK REPORT ==="
"$PY" -m mas_deepr_eden.sft.probe_report summarize \
  --run-dir "$HOME_OUT" --mode teacher_think --prompts "$PROMPTS" \
  --context-json "$HOME_OUT/context.json" --tokenizer "${STUDENT_TOKENIZER:-Qwen/Qwen3-8B}" \
  --elapsed-s "$ELAPSED" --out "$HOME_OUT/probe_report.json" \
  --wandb-project "$WANDB_PROJECT" \
  --wandb-name "probe-teacher-think-report-${SLURM_JOB_ID:-manual}" \
  --traces-html "$HOME_OUT/traces.html" || exit 1

test -s "$HOME_OUT/probe_report.json" || { echo "missing probe_report.json"; exit 1; }
touch "$HOME_OUT/DONE"
if [ -n "${HF_BACKUP_REPO:-}" ] && [ -n "${HF_TOKEN:-}" ]; then
  timeout -s KILL 900 "$PY" -m mas_deepr_eden.sft.hf_backup \
    --dir "$HOME_OUT" --repo "$HF_BACKUP_REPO" --path-in-repo "probes/teacher-think" \
    --allow '*.json' '*.jsonl' '*.html' '*.log' '*.txt' '*DONE' \
    || echo "probe_teacher_think: HF backup warning (non-fatal)"
fi
echo "probe_teacher_think: DONE -> $HOME_OUT"
