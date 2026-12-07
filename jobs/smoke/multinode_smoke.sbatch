#!/bin/bash
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:rtx6000:2
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 00:20:00
#SBATCH -J eden-multinode
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
# 2 nodes x 2 GPU: NCCL across nodes over the 100G mlx5 link (eno16905np1).
set -uo pipefail
export PATH=$HOME/.local/bin:$PATH
SMOKE=$HOME/mas-deepr-eden/jobs/smoke
MASTER=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -1)
export NCCL_SOCKET_IFNAME=eno16905np1 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
export GLOO_SOCKET_IFNAME=eno16905np1
srun bash -c '
  export UV_CACHE_DIR=/tmp/$USER-$SLURM_JOB_ID-uv
  uv run --no-project --python 3.12 --with torch torchrun --nnodes=2 --nproc-per-node=2 \
    --node-rank=$SLURM_NODEID --master-addr='$MASTER' --master-port=29533 '$SMOKE'/nccl_multinode.py 2>&1 \
    | grep -E "world=|NET/|Using network|Error|error|busbw" '
