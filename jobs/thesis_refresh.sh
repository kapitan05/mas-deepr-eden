#!/bin/bash
# Thesis dashboard refresh, run on the Mac: pull the small result files from
# Eden (read-only there: rsync reads, never writes or deletes on Eden), then
#   tables   python -m mas_deepr_eden.thesis.collect -> runs/thesis/thesis_data.json
#   figures  tools/thesis/figures.py -> docs/thesis/figures/ (+ tables.md)
#   W&B      tools/thesis/dashboard.py -> run "thesis-data" + report (WANDB=0: skip)
# Figures and the dashboard use their own uv environments (PEP 723): the
# project lockfile, the Eden repo and running jobs are not touched.
#   PULL=0 WANDB=0 bash jobs/thesis_refresh.sh   only plots and tables from the
#   files already in runs/thesis/cache: needs no Eden, no W&B, only uv
set -euo pipefail
cd "$(dirname "$0")/.."
# 8B thinking run by default; the 4B run: RUN=qwen3-4b GEN=v2 DATA=sft
RUN=${RUN:-qwen3-8b-think}; GEN=${GEN:-v3-think}; DATA=${DATA:-sft-8b-think}
BASE=${BASE:-base-qwen3-8b-think}
E=${EDEN:-eden}; R=mas-deepr-eden/runs; C=runs/thesis/cache
GRPO=${GRPO:-grpo-stage1-8b-think,grpo-stage2-8b-think}   # training order
mkdir -p "$C/gen/$GEN" "$C/data/$DATA" "$C/sft/$RUN" "$C/eval_final" "$C/grpo"
pull() {  # pull REMOTE_DIR LOCAL_DIR PATTERN...: only files matching the patterns
  [ "${PULL:-1}" = 0 ] && return 0
  local src=$1 dst=$2; shift 2
  local inc=(--include='*/'); for p in "$@"; do inc+=(--include="$p"); done
  perl -e 'alarm 600; exec @ARGV' rsync -az --prune-empty-dirs "${inc[@]}" --exclude='*' \
    "$E:$src/" "$dst/" || echo "pull $src: incomplete (kept what arrived)"
}
pull "$R/gen/$GEN" "$C/gen/$GEN" '/filtered.stats.json' '/run_stats.json' '/summary.json' '/report/filter_report.json'
pull "$R/data/$DATA" "$C/data/$DATA" '/dataset_stats.json' '/report/leakage.json'
pull "$R/sft/$RUN" "$C/sft/$RUN" '/trainer_state.json' '/trainer_log.jsonl' '/train_plan.env' \
  '/zero_ab.json' '/resume_test.json' '/FINAL_MODEL.json' '/progress.tsv' '/status.json' '/events.log' \
  '/evals/SUMMARY.tsv' '/evals/step-*/metrics.json' '/evals/step-*/graded.json' \
  '/evals/step-*/probe.json' '/evals/step-*/KEEP' '/evals/step-*/gen/*/telemetry/tool_calls.jsonl' \
  '/evals/step-*/track/*/results.json' '/evals/step-*/track/*/per_question.jsonl'
# final benchmarks: per model x bench results + per-question scores + judge agreement (~1 MB each),
# tool and model call logs (names, tokens, times; no question text)
pull "$R/eval_final" "$C/eval_final" '/RESULTS.tsv' '/*/*/results.json' '/*/*/per_question.jsonl' '/*/*/judge_agreement.json' \
  '/*/*/gen/telemetry/tool_calls.jsonl' '/*/*/gen/telemetry/llm_calls.jsonl'
# GRPO: per-step and per-question logs (a few MB per run), tracking evals; no weights
for G in ${GRPO//,/ }; do
  pull "$R/grpo/$G" "$C/grpo/$G" '/step_metrics.jsonl' '/groups.jsonl' '/run_config.json' \
    '/status.json' '/judge_cost.json' '/DONE' '/evals/step-*/metrics.json' \
    '/evals/step-*/graded.json' '/evals/step-*/KEEP' \
    '/evals/step-*/gen/*/telemetry/tool_calls.jsonl' \
    '/evals/step-*/track/*/results.json' '/evals/step-*/track/*/per_question.jsonl'
done
# per run: the 4B run's figures stay in docs/thesis/figures/ (committed before this split)
FIG=${FIG_DIR:-docs/thesis/figures/$RUN}; J=runs/thesis/thesis_data-$RUN.json
# standard library only: no project environment (torch, vLLM) needed
PYTHONPATH=src uv run --no-project --python '>=3.12' python -m mas_deepr_eden.thesis.collect --root "$C" --run "$RUN" --gen "$GEN" \
  --data "$DATA" --base "$BASE" --grpo "$GRPO" --out "$J"
uv run tools/thesis/figures.py "$J" "$FIG"
# the list of all figures and tables, with images and links (.md and .html)
uv run tools/thesis/figure_plan.py "$J" "$FIG" docs/thesis/oleksii
[ "${WANDB:-1}" = 0 ] || uv run tools/thesis/dashboard.py "$J" "$FIG"
