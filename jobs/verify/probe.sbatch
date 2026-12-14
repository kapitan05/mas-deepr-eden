#!/bin/bash
# Trace-health probe, one teacher arm per job (docs/plan/trace-probe.md).
#   sbatch jobs/verify/probe.sbatch gptoss      # gpt-oss-120b, 2 replicas
#   sbatch jobs/verify/probe.sbatch qwen        # Qwen3-235B AWQ, TP=2
# Args, not --export (that leaves jobs held on Eden). Same fixed judge for
# both arms (gpt-oss-20b on W&B Inference, != either teacher).
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:2
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 04:00:00
#SBATCH -J probe
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
ARM=${1:?arm: gptoss|qwen}
REPO=$HOME/mas-deepr-eden
export PROMPTS=${2:-$REPO/runs/data/probe50.jsonl}
export OUT=$REPO/runs/gen/probe-$ARM
export EXCHANGES=$OUT/exchanges.jsonl
export CFG=$REPO/jobs/verify/probe.yaml
export SFT_OUT=$REPO/runs/verify/probe-sft-$ARM
export RUN_NAME=probe-$ARM
export CONC=16 OBS_TRACE_SAMPLE=1.0
export JUDGE_URL=https://api.inference.wandb.ai/v1 JUDGE_MODEL=openai/gpt-oss-20b
export JUDGE_KEY_ENV=WANDB_API_KEY
case "$ARM" in
  gptoss) export TEACHER=openai/gpt-oss-120b TEACHER_FAMILY=gpt-oss TOOL_PARSER=openai TP=1 ;;
  qwen)   export TEACHER=QuantTrio/Qwen3-235B-A22B-Instruct-2507-AWQ \
                 TEACHER_FAMILY=qwen3 TOOL_PARSER=hermes TP=2 SERVE_TIMEOUT=3600 \
                 TEACHER_HF_HOME=/tmp/$USER-hf \
                 VLLM_USE_FLASHINFER_SAMPLER=0
          # 124 GB weights: over the home quota -> node-local disk.
          # Sampler: probe 2064130 died JIT-building FlashInfer sampling
          # (nvcc vs CUDA headers mismatch); PyTorch sampler avoids the JIT.
          ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
test -s "$PROMPTS" || { echo "missing $PROMPTS"; exit 1; }
exec bash "$REPO/jobs/sft/generate.sbatch"
