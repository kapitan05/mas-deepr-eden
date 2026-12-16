#!/bin/bash
# Trace-health probe, one teacher arm per job (docs/plan/trace-probe.md).
#   sbatch jobs/verify/probe.sbatch gptoss      # gpt-oss-120b, 2 replicas
#   sbatch jobs/verify/probe.sbatch qwen        # Qwen3-235B AWQ, TP=2
#   sbatch jobs/verify/probe.sbatch qwen "" v2 ~/mas-deepr-parity/src
# (arg 3: output tag; arg 4: unpushed mas-deepr source to test)
# Args, not --export (that leaves jobs held on Eden). Judge on W&B
# Inference: gpt-oss-120b, or 20b for the gptoss arm (never the teacher).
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
NAME=$ARM${3:+-$3}
export MAS_DEEPR_SRC=${4:-}
export OUT=$REPO/runs/gen/probe-$NAME
export EXCHANGES=$OUT/exchanges.jsonl
export CFG=$REPO/jobs/verify/probe.yaml
export SFT_OUT=$REPO/runs/verify/probe-sft-$NAME
export RUN_NAME=probe-$NAME
export CONC=16 OBS_TRACE_SAMPLE=1.0
export JUDGE_URL=https://api.inference.wandb.ai/v1 JUDGE_MODEL=openai/gpt-oss-120b
export JUDGE_KEY_ENV=WANDB_API_KEY
case "$ARM" in
  gptoss) export JUDGE_MODEL=openai/gpt-oss-20b TEACHER=openai/gpt-oss-120b TEACHER_FAMILY=gpt-oss TOOL_PARSER=openai TP=1 ;;
  qwen)   export TEACHER=QuantTrio/Qwen3-235B-A22B-Instruct-2507-AWQ \
                 TEACHER_FAMILY=qwen3 TOOL_PARSER=hermes TP=2 SERVE_TIMEOUT=3600 \
                 TEACHER_HF_HOME=/tmp/$USER-hf
          # 124 GB weights: over the home quota -> node-local disk.
          ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
test -s "$PROMPTS" || { echo "missing $PROMPTS"; exit 1; }
exec bash "$REPO/jobs/sft/generate.sbatch"
