#!/bin/bash
# CPU only. 1) eval sets (in-domain = held-out validation questions of the
# pool, FRAMES, ResearchQA) -> runs/data/eval/*.jsonl; 2) LLaMA-Factory export
# with per-role validation sets, the in-domain eval questions left out, and
# dataset_stats.json.
#   sbatch jobs/sft/prep_eval.sbatch                         # filtered records
#   RECORDS='runs/gen/v2/records-*.jsonl' OUT=runs/data/sft-smoke sbatch ...
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -J sft-prep-eval
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
cd "$REPO" && uv sync --frozen || exit 1
RECORDS=${RECORDS:-runs/gen/v2/filtered.jsonl}
OUT=${OUT:-runs/data/sft}
if [ ! -s runs/data/eval/indomain.jsonl ] || [ "${REBUILD_SETS:-0}" = 1 ]; then
  uv run python -m mas_deepr_eden.sft.eval_ckpt build-sets --config sft/configs/eval_ckpt.yaml || exit 1
fi
wc -l runs/data/eval/*.jsonl
# shellcheck disable=SC2086
uv run python -m mas_deepr_eden.sft.export_llamafactory --records $RECORDS \
  --out-dir "$OUT" --dataset-name mas_deepr_sft --max-tokens 16384 \
  --val-fraction 0.05 --val-per-role-max 300 \
  --exclude-questions runs/data/eval/indomain.jsonl || exit 1
python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print(json.dumps({k:(v.get('export'),v.get('records'),v.get('tokens')) if isinstance(v,dict) else v for k,v in d.items()},indent=1))" "$OUT/dataset_stats.json"
