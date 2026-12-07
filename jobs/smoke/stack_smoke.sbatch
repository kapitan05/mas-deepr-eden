#!/bin/bash
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:2
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -J eden-stack-smoke
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
# Blackwell stack smoke: torch cu128 sm_120, NCCL 2-GPU, vLLM + hermes tool call.
set -uo pipefail
export PATH=$HOME/.local/bin:$PATH
LOCAL=/tmp/$USER-$SLURM_JOB_ID; mkdir -p $LOCAL
export UV_CACHE_DIR=$LOCAL/uv-cache            # many small files -> local disk
export HF_HOME=$HOME/hf                         # weights persist on Lustre
SMOKE=$HOME/mas-deepr-eden/jobs/smoke
RUN="uv run --no-project --python 3.12 --with vllm==0.34.0 --with pyopenssl>=25.1"
echo "== node $(hostname)"

echo "== [1] torch"
$RUN python $SMOKE/torch_check.py

echo "== [2] NCCL all_reduce (P2P on)"
$RUN python $SMOKE/nccl_check.py && P2P=ok || P2P=fail
echo "P2P=$P2P"
if [ $P2P = fail ]; then
  echo "== [2b] NCCL all_reduce (NCCL_P2P_DISABLE=1)"
  NCCL_P2P_DISABLE=1 $RUN python $SMOKE/nccl_check.py
fi

# shared node: 8000 may belong to someone else -> pick a free port
PORT=$(python3 -c "import socket;s=socket.socket();s.bind((\"\",0));print(s.getsockname()[1])")
export PORT
LOGDIR=$HOME/mas-deepr-eden/logs; VLOG=$LOGDIR/vllm-$SLURM_JOB_ID.log
echo "== [3] vLLM port=$PORT serve Qwen3-4B-Instruct-2507 (GPU0, hermes)"
CUDA_VISIBLE_DEVICES=0 $RUN vllm serve Qwen/Qwen3-4B-Instruct-2507 \
  --port $PORT --max-model-len 32768 --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice --tool-call-parser hermes > $VLOG 2>&1 &
VPID=$!
for i in $(seq 1 120); do kill -0 $VPID 2>/dev/null || break; curl -sf localhost:$PORT/health >/dev/null && break; sleep 10; done
kill -0 $VPID 2>/dev/null && curl -sf localhost:$PORT/health >/dev/null && echo "vllm up after ~$((i*10))s" || { echo "vllm FAILED"; tail -60 $VLOG; }
$RUN python $SMOKE/tool_call_check.py
grep -iE "vLLM|attention backend|flash|error" $VLOG | head -20
kill $VPID; wait $VPID 2>/dev/null
rm -rf $LOCAL
echo "== done"
