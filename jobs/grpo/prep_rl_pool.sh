#!/bin/bash
# Milestone 3.1 — Build disjoint, decontaminated GRPO RL prompt pools (CPU task).
#
# Outputs under $REPO/runs/data/rl/:
#   - rl_prompts_stage1.jsonl   (verifiable short-form only: MuSiQue 3-4h, 2Wiki, BioASQ, HotpotQA)
#   - rl_prompts_stage2.jsonl   (50/50 interleaved short + DR-Tulu ScholarQA/OpenScholar)
#   - rl_prompts.report.json    (SHA-256 provenance, exclusion/decontam counts)
#   - DONE                      (Task Board done_marker)
#
# Worker-ready (CPU or W1):
#   bash jobs/grpo/prep_rl_pool.sh
set -uo pipefail

SRC=${SRC:-${CODE:-$HOME/mas-deepr-eden}}
. "$SRC/jobs/sft/_common.sh"

# Every required SFT & eval exclusion file MUST exist and be non-empty; never
# silently skip a missing exclude file (which would leak SFT/eval prompts into RL).
REQUIRED_EXCLUDES=(
  "$REPO/runs/data/prompts.jsonl"
  "$REPO/runs/data/prompts_v2.jsonl"
  "$REPO/runs/data/prompts_think.jsonl"
  "$REPO/runs/data/eval/indomain.jsonl"
  "$REPO/runs/data/eval/train_exclude_neardup.jsonl"
  "$REPO/runs/data/eval/train_exclude_sqav2.jsonl"
)
MISSING_EXCLUDES=()
EXCLUDES=()
for candidate in "${REQUIRED_EXCLUDES[@]}"; do
  if [ ! -s "$candidate" ]; then
    MISSING_EXCLUDES+=("$candidate")
  else
    EXCLUDES+=("$candidate")
  fi
done
if [ "${#MISSING_EXCLUDES[@]}" -gt 0 ]; then
  echo "prep_rl_pool: ERROR missing or empty required exclude file(s):" >&2
  printf '  - %s\n' "${MISSING_EXCLUDES[@]}" >&2
  exit 1
fi
# Also include any additional runs/data/eval/train_exclude_*.jsonl files.
for extra in "$REPO"/runs/data/eval/train_exclude_*.jsonl; do
  [ -e "$extra" ] || continue
  if [ ! -s "$extra" ]; then
    echo "prep_rl_pool: ERROR empty exclude file: $extra" >&2
    exit 1
  fi
  seen=0
  for existing in "${EXCLUDES[@]}"; do
    [ "$existing" = "$extra" ] && { seen=1; break; }
  done
  [ "$seen" = 0 ] && EXCLUDES+=("$extra")
done

OUT_DIR=${OUT_DIR:-$REPO/runs/data/rl}
case "$OUT_DIR" in /*) ;; *) OUT_DIR=$REPO/$OUT_DIR ;; esac
N_SHORT=${N_SHORT:-2000}
N_LONG=${N_LONG:-1800}
SEED=${SEED:-1}
mkdir -p "$OUT_DIR"

export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
(cd "$SRC" && uv sync --frozen) || exit 1
PY=$UV_PROJECT_ENVIRONMENT/bin/python

echo "prep_rl_pool: out=$OUT_DIR n_short=$N_SHORT n_long=$N_LONG seed=$SEED excludes=${#EXCLUDES[@]}"
"$PY" -m mas_deepr_eden.grpo.prompts build \
  --out-dir "$OUT_DIR" \
  --n-short "$N_SHORT" \
  --n-long "$N_LONG" \
  --seed "$SEED" \
  --eval-index-cache "$OUT_DIR/eval_index.json" \
  --exclude "${EXCLUDES[@]}" || exit 1

test -s "$OUT_DIR/rl_prompts_stage1.jsonl" || { echo "empty stage1 pool"; exit 1; }
test -s "$OUT_DIR/rl_prompts_stage2.jsonl" || { echo "empty stage2 pool"; exit 1; }
test -s "$OUT_DIR/rl_prompts.report.json" || { echo "missing report"; exit 1; }

if [ -n "${HF_BACKUP_REPO:-}" ] && [ -n "${HF_TOKEN:-}" ]; then
  timeout -s KILL 600 "$PY" -m mas_deepr_eden.sft.hf_backup \
    --dir "$OUT_DIR" --repo "$HF_BACKUP_REPO" --path-in-repo "data/rl" \
    --allow '*.jsonl' '*.json' '*DONE' \
    || echo "prep_rl_pool: HF backup warning (non-fatal)"
fi

touch "$OUT_DIR/DONE"
echo "prep_rl_pool: DONE -> $OUT_DIR"
