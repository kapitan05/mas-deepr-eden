#!/bin/bash
# Thesis dashboard refresh, run on the Mac: pull the small result files from
# Eden (read-only there: rsync reads, never writes or deletes on Eden), then
#   tables   python -m mas_deepr_eden.thesis.collect -> runs/thesis/thesis_data.json
#   figures  tools/thesis/figures.py -> docs/thesis/figures/ (+ tables.md)
#   W&B      tools/thesis/dashboard.py -> run "thesis-data" + report (WANDB=0: skip)
# Figures and the dashboard use their own uv environments (PEP 723): the
# project lockfile, the Eden repo and running jobs are not touched.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${RUN:-qwen3-4b}; E=${EDEN:-eden}; R=mas-deepr-eden/runs; C=runs/thesis/cache
mkdir -p "$C/gen/v2" "$C/data/sft" "$C/sft/$RUN"
pull() {  # pull REMOTE_DIR LOCAL_DIR PATTERN...: only files matching the patterns
  local src=$1 dst=$2; shift 2
  local inc=(--include='*/'); for p in "$@"; do inc+=(--include="$p"); done
  perl -e 'alarm 600; exec @ARGV' rsync -az --prune-empty-dirs "${inc[@]}" --exclude='*' \
    "$E:$src/" "$dst/" || echo "pull $src: incomplete (kept what arrived)"
}
pull "$R/gen/v2" "$C/gen/v2" '/filtered.stats.json' '/run_stats.json' '/summary.json' '/report/filter_report.json'
pull "$R/data/sft" "$C/data/sft" '/dataset_stats.json' '/report/leakage.json'
pull "$R/sft/$RUN" "$C/sft/$RUN" '/trainer_state.json' '/trainer_log.jsonl' '/train_plan.env' \
  '/zero_ab.json' '/resume_test.json' '/progress.tsv' '/status.json' '/events.log' \
  '/evals/SUMMARY.tsv' '/evals/step-*/metrics.json' '/evals/step-*/graded.json' \
  '/evals/step-*/probe.json' '/evals/step-*/KEEP' '/evals/step-*/gen/*/telemetry/tool_calls.jsonl'
uv run python -m mas_deepr_eden.thesis.collect --root "$C" --run "$RUN" --out runs/thesis/thesis_data.json
uv run tools/thesis/figures.py runs/thesis/thesis_data.json docs/thesis/figures
[ "${WANDB:-1}" = 0 ] || uv run tools/thesis/dashboard.py runs/thesis/thesis_data.json docs/thesis/figures
