#!/bin/bash
# Judge-grade every scored checkpoint eval that has no graded.json yet:
# gpt-oss-120b (MXFP4) on one GPU, never the teacher. Long answers
# (judge_long), ResearchQA rubrics, short-answer judge fallback.
#   sbatch jobs/sft/grade_evals.sbatch runs/sft/qwen3-4b
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -J sft-grade
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
SFT_OUT=${1:?usage: grade_evals.sbatch SFT_OUTPUT_DIR}
case "$SFT_OUT" in /*) ;; *) SFT_OUT=$REPO/$SFT_OUT ;; esac
JUDGE_MODEL=${JUDGE_MODEL:-openai/gpt-oss-120b}
# Judge weights (~65 GB) on node-local disk, not the 200 GB home quota: the
# first job on a node downloads them, later jobs there reuse them.
export HF_HOME=${JUDGE_HF_HOME:-/tmp/$USER-hf}; mkdir -p "$HF_HOME"
. "$REPO/jobs/sft/_mas_env.sh"
PIDS=(); trap 'cleanup_pids "${PIDS[@]}"' EXIT
export WANDB_PROJECT=${WANDB_PROJECT:-mas-deepr-eden} FLASHINFER_WORKSPACE_BASE=$LOCAL
ATTN=$(cat "$REPO/runs/vllm_backend_gptoss" 2>/dev/null)
[ -n "$ATTN" ] && [ "$ATTN" != default ] && ATTN="--attention-backend $ATTN" || ATTN=""
P=$(free_port)
uv run --no-project --python 3.12 --with "$VLLM_SPEC" --with "$VLLM_EXTRA" \
  vllm serve "$JUDGE_MODEL" --port "$P" --max-model-len 65536 \
  --gpu-memory-utilization 0.92 $ATTN > "$REPO/logs/vllm-grade-$SLURM_JOB_ID.log" 2>&1 &
PIDS+=($!)
wait_http "http://localhost:$P/health" "${PIDS[-1]}" 3600 \
  || { echo "judge failed to start"; tail -40 "$REPO/logs/vllm-grade-$SLURM_JOB_ID.log"; exit 1; }
cd "$REPO"
uv run python -m mas_deepr_eden.sft.eval_ckpt grade --config sft/configs/eval_ckpt.yaml \
  --eval-root "$SFT_OUT/evals" --sft-output-dir "$SFT_OUT" \
  --judge judge_base_url="http://localhost:$P/v1" --judge judge_model="$JUDGE_MODEL" \
  --judge judge_self_hosted=true || exit 1
uv run python -m mas_deepr_eden.sft.eval_ckpt prune --config sft/configs/eval_ckpt.yaml \
  --eval-root "$SFT_OUT/evals"
echo "graded -> $SFT_OUT/evals/*/graded.json"
