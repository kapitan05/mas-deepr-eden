#!/bin/bash
# CPU only: list pool/rl vs eval overlaps with texts (runs/verify/overlap).
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:40:00
#SBATCH -J overlap
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
cd "$REPO" && uv sync --frozen -q
uv run --frozen python jobs/verify/overlap_inspect.py runs/data/prompts.jsonl \
  runs/verify/overlap 8 2>&1 | grep -v -i warn | tail -5
rm -rf "$LOCAL"
