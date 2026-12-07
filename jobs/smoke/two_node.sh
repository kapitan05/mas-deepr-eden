#!/bin/bash
# One task per node. Launch from the LOGIN node (compute nodes have no srun):
#   G=1 bash jobs/smoke/two_node_submit.sh    # G = GPUs per node
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
export NCCL_SOCKET_IFNAME=eno16905np1 GLOO_SOCKET_IFNAME=eno16905np1
export NCCL_SOCKET_FAMILY=AF_INET NCCL_IB_DISABLE=1 NCCL_DEBUG=WARN
echo "node $SLURM_NODEID $(hostname) gpus=$CUDA_VISIBLE_DEVICES $(date +%T)"
uv venv --python 3.12 "$LOCAL/v" >/dev/null && uv pip install -q --python "$LOCAL/v/bin/python" torch || exit 1
mkdir -p "$REPO/runs/rdv"
export STORE=$REPO/runs/rdv/two-node-$SLURM_JOB_ID WORLD=$((SLURM_NNODES * G))
PIDS=()
for l in $(seq 0 $((G - 1))); do
  RANK=$((SLURM_NODEID * G + l)) LOCAL_RANK=$l timeout 900 \
    "$LOCAL/v/bin/python" "$REPO/jobs/smoke/two_node_test.py" &
  PIDS+=($!)
done
rc=0; for p in "${PIDS[@]}"; do wait "$p" || rc=1; done
rm -rf "$LOCAL"; echo "node $SLURM_NODEID rc=$rc $(date +%T)"; exit $rc
