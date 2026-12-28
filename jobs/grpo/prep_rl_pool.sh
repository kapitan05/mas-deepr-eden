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

OUT_DIR=${OUT_DIR:-$REPO/runs/data/rl}
case "$OUT_DIR" in /*) ;; *) OUT_DIR=$REPO/$OUT_DIR ;; esac
N_SHORT=${N_SHORT:-2000}
N_LONG=${N_LONG:-2000}
SEED=${SEED:-1}
mkdir -p "$OUT_DIR"

export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
(cd "$SRC" && uv sync --frozen) || exit 1
PY=$UV_PROJECT_ENVIRONMENT/bin/python

# Exclude every SFT & eval-in-domain question file present on Eden.
EXCLUDES=()
for candidate in \
  "$REPO/runs/data/prompts.jsonl" \
  "$REPO/runs/data/prompts_v2.jsonl" \
  "$REPO/runs/data/prompts_think.jsonl" \
  "$REPO/runs/data/eval/indomain.jsonl" \
  "$REPO/runs/data/eval/train_exclude_neardup.jsonl" \
  "$REPO/runs/data/eval/train_exclude_sqav2.jsonl"; do
  [ -s "$candidate" ] && EXCLUDES+=("$candidate")
done

echo "prep_rl_pool: out=$OUT_DIR n_short=$N_SHORT n_long=$N_LONG seed=$SEED excludes=${#EXCLUDES[@]}"
"$PY" -m mas_deepr_eden.grpo.prompts build \
  --out-dir "$OUT_DIR" \
  --n-short "$N_SHORT" \
  --n-long "$N_LONG" \
  --seed "$SEED" \
  --eval-index-cache "$OUT_DIR/eval_index.json" \
  ${EXCLUDES:+--exclude "${EXCLUDES[@]}"} || exit 1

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
