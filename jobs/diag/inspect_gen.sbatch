#!/bin/bash
# CPU only: inspect the existing generation data (runs/gen/v1).
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:20:00
#SBATCH -J inspect-gen
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
REPO=$HOME/mas-deepr-eden
cd "$REPO"
RUN=${RUN:-runs/gen/v1}
JOB=${JOB:-1991027}
echo "locked $(grep -m1 -oE 'mas-deepr.git#[0-9a-f]{7}' uv.lock)"
echo ".env modified: $(stat -c %y .env 2>/dev/null)"
sacct=/usr/local/slurm/current/bin/sacct
[ -x $sacct ] && $sacct -j "$JOB" -X -n --format=Start,End
echo "SEMANTIC key set in env file: $(grep -c '^SEMANTIC_SCHOLAR_API_KEY=.' .env)"
python3 jobs/diag/inspect_gen.py "$RUN" runs/diag/inspect-"$JOB" \
  logs/mcp-"$JOB".log logs/vllm-gen-"$JOB"-*.log logs/sft-generate-"$JOB".out
