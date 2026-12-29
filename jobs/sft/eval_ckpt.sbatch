#!/bin/bash
# Evaluate one SFT checkpoint (plan step 5): vLLM serves the weights in
# STEP_DIR, then
#   1. next-turn probe on validation records (no tools run)
#   2. agentic runs of the mas-deepr system (student spec) on the eval sets
#   3. score (no judge) -> metrics.json + W&B point at train/global_step
#   4. prune eval weights (keep best k + KEEP)
# Long answers / rubrics are judged later in batches (grade_evals.sbatch).
#   sbatch jobs/sft/eval_ckpt.sbatch runs/sft/qwen3-4b/evals/step-150 runs/sft/qwen3-4b
# Base model as step 0 (weights from HF):
#   MODEL=Qwen/Qwen3-4B-Instruct-2507 sbatch jobs/sft/eval_ckpt.sbatch \
#     runs/sft/qwen3-4b/evals/step-0 runs/sft/qwen3-4b
# eval_watch.sh submits these with -J sft-eval-<run> --dependency=singleton
# (one eval job per SFT run at a time).
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 05:00:00
#SBATCH -J sft-eval
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
STEP_DIR=${1:?usage: eval_ckpt.sbatch STEP_DIR SFT_OUTPUT_DIR}
SFT_OUT=${2:?usage: eval_ckpt.sbatch STEP_DIR SFT_OUTPUT_DIR}
case "$STEP_DIR" in /*) ;; *) STEP_DIR=$REPO/$STEP_DIR ;; esac
case "$SFT_OUT" in /*) ;; *) SFT_OUT=$REPO/$SFT_OUT ;; esac
MODEL=${MODEL:-$STEP_DIR}                       # HF id for the base model (step 0)
DATA_DIR=${DATA_DIR:-$REPO/runs/data/sft}
VAL_RECORDS=${VAL_RECORDS:-$DATA_DIR/mas_deepr_sft_val.records.jsonl}
SETS=${SETS:-frames research_qa}   # fixed test subsets (indomain: optional)
EVAL_CFG=$REPO/sft/configs/eval_ckpt.yaml
mkdir -p "$STEP_DIR"
. "$REPO/jobs/sft/_mas_env.sh"
PIDS=(); trap 'cleanup_pids "${PIDS[@]}"' EXIT
export WANDB_PROJECT=${WANDB_PROJECT:-mas-deepr-eden} FLASHINFER_WORKSPACE_BASE=$LOCAL

# -- policy server (same flags as serve_eval.sbatch)
P=$(free_port)
uv run --no-project --python 3.12 --with "$VLLM_SPEC" --with "$VLLM_EXTRA" \
  vllm serve "$MODEL" --served-model-name policy --port "$P" \
  --max-model-len 32768 --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  > "$REPO/logs/vllm-eval-$SLURM_JOB_ID.log" 2>&1 &
PIDS+=($!)
wait_http "http://localhost:$P/health" "${PIDS[-1]}" 1500 \
  || { echo "policy server failed"; tail -40 "$REPO/logs/vllm-eval-$SLURM_JOB_ID.log"; exit 1; }
URL=http://localhost:$P/v1
cd "$REPO"

# -- 1. next-turn probe
if [ -s "$VAL_RECORDS" ] && [ ! -s "$STEP_DIR/probe.json" ]; then
  uv run python -m mas_deepr_eden.sft.eval_ckpt probe --config "$EVAL_CFG" \
    --step-dir "$STEP_DIR" --records "$VAL_RECORDS" --base-url "$URL" || echo "probe failed"
fi

# -- 2. agentic runs (resumable: done questions are skipped on resubmit)
start_mcp "$REPO/logs/mcp-eval-$SLURM_JOB_ID.log" || exit 1
FAILED=""
for S in $SETS; do
  test -s "$REPO/runs/data/eval/$S.jsonl" || { echo "missing eval set $S (build-sets)"; continue; }
  # OBS_WANDB=0: no per-set live W&B run; metrics go to the eval run below.
  OBS_WANDB=0 uv run python -m mas_deepr_eden.sft.generate --config "$REPO/sft/configs/eval_gen.yaml" \
    --set prompts="$REPO/runs/data/eval/$S.jsonl" --set out_dir="$STEP_DIR/gen/$S" \
    --set exchanges_path="$STEP_DIR/gen/$S/exchanges.jsonl" \
    --set teacher_base_urls="$URL" --set mcp_server_url="$MCP_URL" \
    --set run_id="eval-$(basename "$STEP_DIR")-$S"
  RC=$?; [ $RC -eq 0 ] || { echo "generate $S rc=$RC"; FAILED="$FAILED $S"; }
done
cleanup_pids "${PIDS[@]}"; PIDS=()
# rc 2 (aborted: server down) / 3 (stopped) / crash = questions not run. Do not
# score: they would count 0 and metrics.json would block a rerun. Resubmit the
# same command; done questions are skipped.
[ -z "$FAILED" ] || { echo "generate incomplete:$FAILED -> not scored; resubmit"; exit 1; }

# -- 3. score (no judge) + W&B, 4. prune weights
uv run python -m mas_deepr_eden.sft.eval_ckpt score --config "$EVAL_CFG" \
  --step-dir "$STEP_DIR" --sft-output-dir "$SFT_OUT" || exit 1
[ "$MODEL" = "$STEP_DIR" ] && uv run python -m mas_deepr_eden.sft.eval_ckpt prune \
  --config "$EVAL_CFG" --eval-root "$(dirname "$STEP_DIR")"
echo "eval done -> $STEP_DIR/metrics.json"
