#!/bin/bash
# Submit one worker job: submit.sh W4|W2|W1|CPU [NAME] [extra sbatch args] -> job id.
# While pending, resources can change without losing queue age, e.g.
#   scontrol update JobId=J TimeLimit=12:00:00 NumNodes=2 TresPerNode=gres/gpu:rtx6000:2 NumCPUs=32 MinMemoryNode=204800
# Names wk-<shape>-* are counted by the keeper's top-up; wk-test* = test board.
set -euo pipefail
export PATH=/usr/local/slurm/current/bin:$PATH
REPO=${REPO:-$HOME/mas-deepr-eden}
shape=${1:?usage: submit.sh W4|W2|W1|CPU [NAME]}
lc=$(echo "$shape" | tr 'A-Z' 'a-z')
name=${2:-wk-$lc-$(date +%m%d-%H%M%S)}
case "$shape" in
  W4) res="-N 2 --ntasks-per-node=1 --gres=gpu:rtx6000:2 -c 32 --mem=200G -t 23:50:00" ;;
  W2) res="-N 1 --gres=gpu:rtx6000:2 -c 32 --mem=200G -t 23:50:00" ;;
  W1) res="-N 1 --gres=gpu:rtx6000:1 -c 16 --mem=96G -t 12:00:00" ;;
  CPU) res="-N 1 -c 16 --mem=64G -t 23:50:00" ;;
  *) echo "shape must be W4|W2|W1|CPU" >&2; exit 2 ;;
esac
cd "$REPO"
# shellcheck disable=SC2086
sbatch --parsable -A 22-stud-2627-z -p student -J "$name" $res "${@:3}" jobs/worker/worker.sbatch
