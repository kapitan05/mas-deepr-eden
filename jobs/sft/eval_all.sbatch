#!/bin/bash
# Evaluate + judge-grade every exported checkpoint of one SFT run (all logic in
# jobs/sft/eval_lib.sh, read when the job STARTS: fixes reach queued jobs).
#   sbatch jobs/sft/eval_all.sbatch runs/sft/qwen3-4b
# Base model as step 0: echo Qwen/Qwen3-4B-Instruct-2507 > <run>/evals/step-0/MODEL_ID
# Safe to queue several (and next to a training job): per-step locks, every
# phase resumable, nothing scored from an incomplete run. Status:
#   column -t <run>/evals/SUMMARY.tsv ; logs/eval-<job>/
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -J sft-eval
#SBATCH --signal=B:USR1@900
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
SFT_OUT=${1:?usage: eval_all.sbatch SFT_OUTPUT_DIR}
case "$SFT_OUT" in /*) ;; *) SFT_OUT=$REPO/$SFT_OUT ;; esac
. "$REPO/jobs/sft/_mas_env.sh"
export WANDB_PROJECT=${WANDB_PROJECT:-mas-deepr-eden} FLASHINFER_WORKSPACE_BASE=$LOCAL
PIDS=(); trap 'cleanup_pids "${PIDS[@]}"' EXIT
. "$REPO/jobs/sft/eval_lib.sh"
trap eval_stop USR1 TERM
cd "$REPO"
eval_all "$SFT_OUT"
RC=$?
echo "eval_all rc=$RC"
# thesis artifacts off Eden (best effort; skipped without HF settings in .env)
PY=$PY timeout -s KILL 900 bash "$REPO/jobs/sft/backup_artifacts.sh" || echo "artifacts backup incomplete"
exit $RC
