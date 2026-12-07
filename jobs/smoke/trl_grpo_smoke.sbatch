#!/bin/bash
# Real TRL GRPO step with an external vLLM server (weight sync via NCCL), 1 node 2 GPUs.
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:2
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 00:40:00
#SBATCH -J trl-grpo
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
uv venv --python 3.12 "$LOCAL/trl" >/dev/null; . "$LOCAL/trl/bin/activate"
uv pip install -q "$VLLM_SPEC" "$VLLM_EXTRA" trl peft deepspeed liger-kernel mergekit || exit 1
P=$(free_port); export VLLM_PORT=$P OUT=$LOCAL/out
CUDA_VISIBLE_DEVICES=0 trl vllm-serve --model Qwen/Qwen3-0.6B --port $P \
  --gpu-memory-utilization 0.5 --max-model-len 4096 > $REPO/logs/trl-vllm-$SLURM_JOB_ID.log 2>&1 &
VP=$!; trap 'kill $VP 2>/dev/null' EXIT
wait_http http://localhost:$P/health/ $VP 900 || { echo "vllm-serve failed"; tail -30 $REPO/logs/trl-vllm-$SLURM_JOB_ID.log; exit 1; }
echo "vllm-serve up"
CUDA_VISIBLE_DEVICES=1 python $REPO/jobs/smoke/trl_grpo_smoke.py 2>&1 | grep -vE "^$|Warning|warn" | tail -40
echo "rc=${PIPESTATUS[0]}"
