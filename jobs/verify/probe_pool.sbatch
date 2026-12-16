#!/bin/bash
# CPU job: v2 prompt pool stats + stratified probe file.
#   sbatch jobs/verify/probe_pool.sbatch                        # 10/source, probe50
#   sbatch jobs/verify/probe_pool.sbatch 60 probe300 1 runs/data/probe50.jsonl
# (args: per source, output name, seed, pool to exclude)
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:30:00
#SBATCH -J probe-pool
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -euo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
cd "$REPO" && uv sync --frozen
# Exclude the RL pool if one exists (keeps SFT probe disjoint from GRPO).
EXCL=(); [ -s runs/data/rl_prompts.jsonl ] && EXCL=(--exclude runs/data/rl_prompts.jsonl)
[ -n "${4:-}" ] && EXCL+=(--exclude "$4")
uv run python -m mas_deepr_eden.data.prompt_pool --recipe v2 \
  --out "runs/data/${2:-probe50}.jsonl" --per-source "${1:-10}" --seed "${3:-0}" "${EXCL[@]}" \
  --data-dir "$HOME/.cache/mas_deepr_eden/data"
