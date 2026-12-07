#!/bin/bash
# Run on the LOGIN node. 2 nodes x 2 GPUs, 2 h: real multi-agent GRPO smoke.
set -euo pipefail
cd "$HOME/mas-deepr-eden"
nohup /usr/local/slurm/current/bin/srun -A 22-stud-2627-z -p student -N 2 \
  --ntasks-per-node=1 --gres=gpu:rtx6000:2 -c 16 --mem=128G -t 02:00:00 -J grpo-mas \
  -o "logs/%x-%j-%N.out" bash jobs/grpo/run.sh > logs/grpo-mas.srun.log 2>&1 < /dev/null &
