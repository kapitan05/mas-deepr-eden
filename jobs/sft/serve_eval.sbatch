#!/bin/bash
# Serve a trained checkpoint for mas-deepr evals (hermes tool parser).
# Usage: CKPT=runs/sft/qwen3-4b sbatch jobs/sft/serve_eval.sbatch
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -J sft-serve-eval
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
CKPT=${CKPT:?set CKPT=<checkpoint dir>}
case "$CKPT" in /*) ;; *) CKPT=$REPO/$CKPT ;; esac
mkdir -p "$REPO/runs/endpoints"
P=$(free_port)
echo "SLM_BASE_URL=http://$(hostname):$P/v1" > "$REPO/runs/endpoints/eval.env"
cat "$REPO/runs/endpoints/eval.env"
exec uv run --no-project --python 3.12 --with "$VLLM_SPEC" --with "$VLLM_EXTRA" \
  vllm serve "$CKPT" --served-model-name policy --port "$P" \
  --max-model-len 32768 --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice --tool-call-parser hermes
