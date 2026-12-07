#!/bin/bash
# CPU only: measure the sustained S2 rate for our key (no retries).
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -J s2-key
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
cd "$REPO" && uv sync --frozen -q
uv run --frozen python jobs/verify/s2_key_probe.py 120 \
  runs/gen/v1/records-0000*.jsonl
rm -rf "$LOCAL"
