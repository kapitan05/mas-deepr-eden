#!/bin/bash
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:rtx6000:1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 00:40:00
#SBATCH -J eden-disagg
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
# Imitate GRPO split: node A learner, node B vLLM. Measures rollout HTTP A->B,
# weight-sync broadcast (8B), cross-node vs intra-node ZeRO-3 all_gather.
set -uo pipefail
export PATH=/usr/local/slurm/current/bin:$HOME/.local/bin:$PATH HF_HOME=$HOME/hf
SMOKE=$HOME/mas-deepr-eden/jobs/smoke
NODES=($(scontrol show hostnames $SLURM_JOB_NODELIST)); A=${NODES[0]}; Bn=${NODES[1]}
IFACE=eno16905np1
BIP=$(srun -N1 -w $Bn bash -c "ip -4 -o addr show $IFACE | awk '{print \$4}' | cut -d/ -f1")
PORT=18000
RUN="uv run --no-project --python 3.12"
echo "A=$A B=$Bn BIP=$BIP"
echo "== [1] vLLM on B (GPU0) <- 64 concurrent requests from A"
srun -N1 -w $Bn --overlap bash -c "export UV_CACHE_DIR=/tmp/\$USER-$SLURM_JOB_ID-uv; CUDA_VISIBLE_DEVICES=0 $RUN --with vllm==0.34.0 --with pyopenssl>=25.1 vllm serve Qwen/Qwen3-4B-Instruct-2507 --host 0.0.0.0 --port $PORT --max-model-len 8192 --gpu-memory-utilization 0.8 > \$HOME/mas-deepr-eden/logs/disagg-vllm-$SLURM_JOB_ID.log 2>&1" &
VP=$!
for i in $(seq 1 90); do curl -sf http://$BIP:$PORT/health >/dev/null && break; sleep 10; done
srun -N1 -w $A --overlap python3 $SMOKE/rollout_client.py http://$BIP:$PORT Qwen/Qwen3-4B-Instruct-2507 64 1024
srun -N1 -w $A --overlap python3 $SMOKE/rollout_client.py http://$BIP:$PORT Qwen/Qwen3-4B-Instruct-2507 256 1024
scancel --signal=TERM $SLURM_JOB_ID.1 2>/dev/null; pkill -P $$ -f "vllm serve" 2>/dev/null
srun -N1 -w $Bn --overlap pkill -f "vllm serve"; sleep 15
echo "== [2] NCCL: 8B weight sync + ZeRO-3 gather cost (iface $IFACE)"
export NCCL_SOCKET_IFNAME=$IFACE GLOO_SOCKET_IFNAME=$IFACE NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
srun bash -c "export UV_CACHE_DIR=/tmp/\$USER-$SLURM_JOB_ID-uv2; $RUN --with torch torchrun --nnodes=2 --nproc-per-node=1 --node-rank=\$SLURM_NODEID --master-addr=$A --master-port=29533 $SMOKE/nccl_disagg.py 8 2>&1 | grep -E '^\[|NET/|Using network|rror'"
