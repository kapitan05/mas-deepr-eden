#!/bin/bash
# CPU only: live S2 A/B replay (uses SEMANTIC_SCHOLAR_API_KEY from .env).
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:45:00
#SBATCH -J s2-replay
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
cd "$REPO" && uv sync --frozen -q
uv run --frozen python jobs/verify/s2_replay.py ${N:-300} runs/gen/v1/records-0000*.jsonl
rm -rf "$LOCAL"
