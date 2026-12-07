#!/bin/bash
# CPU only: render exported rows with LLaMA-Factory's own code (pinned
# commit in sft/llama-factory) and check text + label mask vs Qwen3 template.
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -J lf-check
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
LF=$REPO/sft/llama-factory
echo "lf commit $(git -C "$LF" rev-parse --short HEAD)"
uv venv -q --python 3.12 "$LOCAL/v" && . "$LOCAL/v/bin/activate"
uv pip install -q --torch-backend cpu -e "$LF" "transformers==5.17.0" || exit 1
IN=$REPO/runs/verify/lf
for cutoff in 24576 8192; do
  echo "cutoff=$cutoff"; python "$REPO/jobs/verify/lf_render_check.py" \
    "$IN/rows.json" "$IN/records.jsonl" "$cutoff" 2>&1 | grep -v -i warn | tail -3
done
rm -rf "$LOCAL"
