#!/bin/bash
# CPU job: v2 prompt pool stats + stratified probe file (10 per source).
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
uv run python -m mas_deepr_eden.data.prompt_pool --recipe v2 \
  --out runs/data/probe50.jsonl --per-source ${1:-10} --seed 0 "${EXCL[@]}" \
  --data-dir "$HOME/.cache/mas_deepr_eden/data"
