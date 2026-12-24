#!/bin/bash
# SFT run job (all logic in jobs/sft/train_lib.sh, read when the job STARTS,
# so fixes reach queued jobs). Each job does what the run needs next: data
# (export / filter / even generation), ZeRO A/B, training with resume, evals
# after TRAIN_DONE. Queue several identical copies pinned to one node
# (jobs/sft/chain_train.sh): each picks up where the last stopped.
#   CODE_REV=sft-train-eval sbatch -w stud-3 jobs/sft/train_sft.sbatch
# Status (login node): cat runs/sft/<run>/status.json; tail runs/sft/<run>/events.log
#   column -t runs/sft/<run>/progress.tsv ; runs/sft/<run>/evals/SUMMARY.tsv
# Storage: full checkpoints node-local (/tmp/$USER-sft/<run>, save_total_limit 1)
# + one home copy (runs/sft/<run>/resume, every MIRROR_EVERY_S); eval weights
# runs/sft/<run>/evals/step-N (epochs EXPORT_EPOCHS + final, + HF if set).
# -c/--mem fit a generation job too (GEN_FALLBACK: same node, same slot).
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:2
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 23:50:00
#SBATCH --signal=B:USR1@900
#SBATCH -J sft-train
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
. "$REPO/jobs/sft/train_lib.sh"
train_main
RC=$?
echo "train_main rc=$RC"
exit $RC
