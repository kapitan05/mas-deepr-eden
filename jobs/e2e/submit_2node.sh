#!/bin/bash
# Run on the LOGIN node. 2 nodes x 2 GPUs, launched with srun under nohup.
set -euo pipefail
cd "$HOME/mas-deepr-eden"
HOLD_MIN=${HOLD_MIN:-45} nohup srun -A 22-stud-2627-z -p student -N 2 --ntasks-per-node=1 \
  --gres=gpu:rtx6000:2 -c 16 --mem=128G -t 02:00:00 -J e2e-2node \
  -o "logs/%x-%j-%N.out" bash jobs/e2e/run.sh > logs/e2e-2node.srun.log 2>&1 < /dev/null &
