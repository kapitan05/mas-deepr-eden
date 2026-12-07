#!/bin/bash
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:2
#SBATCH -c 24
#SBATCH --mem=200G
#SBATCH -t 01:30:00
#SBATCH -J topo-A
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
# Node A of the GRPO-topology smoke: GPU0 gpt-oss-120b judge, GPU1 policy vLLM
# + rank0 orchestrator. Compute nodes have no srun/sbatch/ssh, so A and B are
# two independent jobs rendezvousing via $RDV on Lustre. Submit with TAG=...
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
TAG=${TAG:?set TAG}; RDV=$REPO/runs/rdv/$TAG; rm -rf "$RDV"; mkdir -p "$RDV"
SMOKE=$REPO/jobs/smoke; IFACE=eno16905np1
AIP=$(ip -4 -o addr show $IFACE | awk '{print $4}' | cut -d/ -f1)
POL=Qwen/Qwen3-4B-Instruct-2507; JUD=openai/gpt-oss-120b
attn() {  # attn 4b|gptoss -> "--attention-backend X" from the vllm-probe result
  local b=${ATTN_BACKEND:-$(cat "$REPO/runs/vllm_backend_$1" 2>/dev/null)}
  [ -n "$b" ] && [ "$b" != default ] && echo "--attention-backend $b"
}
VL="--with $VLLM_SPEC --with $VLLM_EXTRA"; PIDS=(); trap 'cleanup_pids "${PIDS[@]}"' EXIT
CUDA_VISIBLE_DEVICES=0 uv run --no-project --python 3.12 $VL vllm serve $JUD --port 18001 \
  --max-model-len 16384 --gpu-memory-utilization 0.92 --enable-auto-tool-choice \
  --tool-call-parser openai $(attn gptoss) > "$REPO/logs/topo-judge-$SLURM_JOB_ID.log" 2>&1 & PIDS+=($!)
CUDA_VISIBLE_DEVICES=1 uv run --no-project --python 3.12 $VL vllm serve $POL --port 18002 \
  --max-model-len 16384 --gpu-memory-utilization 0.5 --enable-auto-tool-choice \
  --tool-call-parser hermes $(attn 4b) > "$REPO/logs/topo-policy-$SLURM_JOB_ID.log" 2>&1 & PIDS+=($!)
wait_http http://localhost:18002/health ${PIDS[1]} 900 || { echo policy failed; exit 1; }
wait_http http://localhost:18001/health ${PIDS[0]} 1500 || { echo judge failed; exit 1; }
echo "$AIP" > "$RDV/addr"; echo "A=$(hostname) AIP=$AIP servers up"
export MASTER_ADDR=$AIP MASTER_PORT=29544 WORLD_SIZE=3 RANK=0 CUDA_DEV=1
export NCCL_SOCKET_IFNAME=$IFACE GLOO_SOCKET_IFNAME=$IFACE N_PARAMS_B=${N_PARAMS_B:-8}
export STEPS=3 N_ROLLOUTS=64 POLICY_URL=http://localhost:18002 JUDGE_URL=http://localhost:18001
export POLICY_MODEL=$POL JUDGE_MODEL=$JUD
uv run --no-project --python 3.12 --with torch python $SMOKE/grpo_topology.py
echo "rank0 rc=$?"
