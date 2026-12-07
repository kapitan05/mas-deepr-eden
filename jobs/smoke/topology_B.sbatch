#!/bin/bash
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:2
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 01:30:00
#SBATCH -J topo-B
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
# Node B of the GRPO-topology smoke: 2 stand-in learner ranks. See topology_A.
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
TAG=${TAG:?set TAG}; RDV=$REPO/runs/rdv/$TAG; SMOKE=$REPO/jobs/smoke
for i in $(seq 1 360); do [ -s "$RDV/addr" ] && break; sleep 10; done   # <= 60 min
[ -s "$RDV/addr" ] || { echo "no peer A"; exit 1; }
export MASTER_ADDR=$(cat "$RDV/addr") MASTER_PORT=29544 WORLD_SIZE=3 N_PARAMS_B=${N_PARAMS_B:-8}
export NCCL_SOCKET_IFNAME=eno16905np1 GLOO_SOCKET_IFNAME=eno16905np1 STEPS=3
echo "B=$(hostname) master=$MASTER_ADDR"
R="uv run --no-project --python 3.12 --with torch python $SMOKE/grpo_topology.py"
RANK=1 CUDA_DEV=0 $R & P1=$!
RANK=2 CUDA_DEV=1 $R & P2=$!
wait $P1; wait $P2
