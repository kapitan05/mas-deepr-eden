#!/bin/bash
# Run on the login node. Queues a 2-node srun in the background (G GPUs per node).
set -euo pipefail
cd "$HOME/mas-deepr-eden"
G=${G:-1}
G=$G nohup srun -A 22-stud-2627-z -p student -N 2 --ntasks-per-node=1 \
  --gres=gpu:rtx6000:$G -c 8 --mem=32G -t 00:20:00 -J "two-node-g$G" \
  -o "logs/%x-%j-%N.out" bash jobs/smoke/two_node.sh \
  > "logs/two-node-g$G.srun.log" 2>&1 < /dev/null &
