#!/bin/bash
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:rtx6000:2
#SBATCH -c 24
#SBATCH --mem=200G
#SBATCH -t 01:30:00
#SBATCH -J eden-topology
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
# Target GRPO topology: node A GPU0 = gpt-oss-120b judge, GPU1 = policy vLLM;
# node B 2 GPUs = learner. Fake loop: rollout -> judge -> traj to B -> sync.
set -uo pipefail
export PATH=/usr/local/slurm/current/bin:$HOME/.local/bin:$PATH HF_HOME=$HOME/hf
SMOKE=$HOME/mas-deepr-eden/jobs/smoke; LOGS=$HOME/mas-deepr-eden/logs
NODES=($(scontrol show hostnames $SLURM_JOB_NODELIST)); A=${NODES[0]}; Bn=${NODES[1]}
IFACE=eno16905np1
AIP=$(srun -N1 -w $A bash -c "ip -4 -o addr show $IFACE | awk '{print \$4}' | cut -d/ -f1")
POL=Qwen/Qwen3-4B-Instruct-2507; JUD=openai/gpt-oss-120b
RUN="uv run --no-project --python 3.12"
VL="--with vllm==0.34.0 --with pyopenssl>=25.1"
echo "A=$A B=$Bn AIP=$AIP"
srun -N1 -w $A --overlap bash -c "export UV_CACHE_DIR=/tmp/\$USER-$SLURM_JOB_ID-uvj; CUDA_VISIBLE_DEVICES=0 $RUN $VL vllm serve $JUD --port 18001 --max-model-len 16384 --gpu-memory-utilization 0.92 --enable-auto-tool-choice --tool-call-parser openai > $LOGS/topo-judge-$SLURM_JOB_ID.log 2>&1" &
srun -N1 -w $A --overlap bash -c "export UV_CACHE_DIR=/tmp/\$USER-$SLURM_JOB_ID-uvp; CUDA_VISIBLE_DEVICES=1 $RUN $VL vllm serve $POL --port 18002 --max-model-len 16384 --gpu-memory-utilization 0.5 --enable-auto-tool-choice --tool-call-parser hermes > $LOGS/topo-policy-$SLURM_JOB_ID.log 2>&1" &
for p in 18002 18001; do
  for i in $(seq 1 180); do curl -sf localhost:$p/health >/dev/null 2>&1 && break
    srun -N1 -w $A --overlap curl -sf localhost:$p/health >/dev/null 2>&1 && break; sleep 10; done
  echo "port $p up? $(srun -N1 -w $A --overlap curl -s -o /dev/null -w '%{http_code}' localhost:$p/health)"
done
export MASTER_ADDR=$AIP MASTER_PORT=29544 WORLD_SIZE=3 NCCL_SOCKET_IFNAME=$IFACE GLOO_SOCKET_IFNAME=$IFACE
export N_PARAMS_B=8 STEPS=3 N_ROLLOUTS=64
T="export UV_CACHE_DIR=/tmp/\$USER-$SLURM_JOB_ID-uvt; $RUN --with torch python $SMOKE/grpo_topology.py"
srun -N1 -w $A --overlap bash -c "RANK=0 CUDA_DEV=1 POLICY_URL=http://localhost:18002 JUDGE_URL=http://localhost:18001 POLICY_MODEL=$POL JUDGE_MODEL=$JUD bash -c '$T'" &
srun -N1 -w $Bn --overlap bash -c "(RANK=1 CUDA_DEV=0 bash -c '$T') & (RANK=2 CUDA_DEV=1 bash -c '$T') & wait" &
wait %3 %4
srun -N1 -w $A --overlap pkill -f "vllm serve"
echo "free GPU mem during run was shared: see topo-*.log"
