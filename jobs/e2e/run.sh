#!/bin/bash
# End-to-end async GRPO. Node A = vLLM (N_VLLM replicas), node B = learner.
# 2 nodes: one task per node (submit_2node.sh). 1 node: LAYOUT=single
# (rehearsal; GPU0 = vLLM, GPU1 = learner).
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
LAYOUT=${LAYOUT:-two}
MODEL=${MODEL:-Qwen/Qwen3-4B-Instruct-2507}
STEPS=${STEPS:-6}
HOLD_MIN=${HOLD_MIN:-0}   # keep GPUs this long after a failure, for debugging
if [ "$LAYOUT" = single ]; then N_VLLM=1 N_LEARN=1 ROLE=both
else N_VLLM=2 N_LEARN=2; ROLE=$([ "${SLURM_NODEID}" = 0 ] && echo A || echo B); fi
RDV=$REPO/runs/rdv/e2e-$SLURM_JOB_ID; mkdir -p "$RDV"
LOG=$REPO/logs/e2e-$SLURM_JOB_ID
IP=$(ip -4 -o addr show eno16905np1 | awk '{print $4}' | cut -d/ -f1)
export VLLM_HOST_IP=$IP
export NCCL_SOCKET_IFNAME=eno16905np1 GLOO_SOCKET_IFNAME=eno16905np1
export NCCL_SOCKET_FAMILY=AF_INET NCCL_IB_DISABLE=1 NCCL_DEBUG=WARN
say() { echo "[$(date +%T) $ROLE $(hostname)] $*"; }

say "install"
uv venv --python 3.12 "$LOCAL/v" >/dev/null && . "$LOCAL/v/bin/activate" || exit 1
uv pip install -q "$VLLM_SPEC" "$VLLM_EXTRA" trl==1.18.2 "transformers[kernels]" \
  accelerate datasets aiohttp jmespath || { touch "$RDV/fail"; exit 1; }
uv pip list 2>/dev/null | grep -iE "^(torch|vllm|trl|transformers|accelerate|kernels) " | tr -s ' ' | tr '\n' ';'; echo
touch "$RDV/ready-$ROLE"

wait_file() {  # wait_file PATH SECONDS
  for _ in $(seq 1 $(($2 / 5))); do
    [ -e "$1" ] && return 0
    [ -e "$RDV/fail" ] && return 1
    sleep 5
  done
  return 1
}

if [ "$LAYOUT" = two ]; then
  say "stage0 NCCL"
  wait_file "$RDV/ready-A" 1200 && wait_file "$RDV/ready-B" 1200 || { say "peer missing"; exit 1; }
  PIDS=()
  for l in 0 1; do
    RANK=$((SLURM_NODEID * 2 + l)) WORLD=4 LOCAL_RANK=$l STORE=$RDV/nccl-store \
      timeout 900 python "$REPO/jobs/smoke/two_node_test.py" 2>&1 | grep -E "RESULT|Error" &
    PIDS+=($!)
  done
  for p in "${PIDS[@]}"; do wait "$p"; done
fi

start_vllm() {
  local gpus; gpus=$(seq -s, 0 $((N_VLLM - 1)))
  P=$(free_port)
  say "stage1 vLLM serve $MODEL replicas=$N_VLLM"
  CUDA_VISIBLE_DEVICES=$gpus VLLM_SERVER_DEV_MODE=1 vllm serve "$MODEL" --host 0.0.0.0 --port "$P" \
    --data-parallel-size "$N_VLLM" --enable-scale-out --weight-transfer-config '{"backend":"nccl"}' \
    --logprobs-mode processed_logprobs --max-logprobs -1 --max-model-len 8192 \
    --gpu-memory-utilization 0.6 > "$LOG-vllm.log" 2>&1 &
  VP=$!
  wait_http "http://localhost:$P/health" "$VP" 1200 || { say "vllm failed"; tail -40 "$LOG-vllm.log"; touch "$RDV/fail"; return 1; }
  echo "http://$IP:$P" > "$RDV/url.tmp" && mv "$RDV/url.tmp" "$RDV/url"
  say "vllm up at $(cat "$RDV/url")"
}

run_learner() {
  wait_file "$RDV/url" 1500 || { say "no vllm url"; return 1; }
  local gpus
  if [ "$ROLE" = both ]; then gpus=1; else gpus=0,1; fi
  export MODEL STEPS N_LEARN REPLICAS=$N_VLLM VLLM_URL=$(cat "$RDV/url") OUT=$LOCAL/out
  export PROMPTS=$REPO/runs/data/prompts.jsonl
  say "stage2 learner gpus=$gpus url=$VLLM_URL"
  curl -sf -m 20 "$VLLM_URL/health" && say "http to vllm ok" || { say "http to vllm FAILED"; return 1; }
  local multi=()
  [ "$N_LEARN" -gt 1 ] && multi=(--multi_gpu)
  CUDA_VISIBLE_DEVICES=$gpus timeout 1800 accelerate launch --num_processes "$N_LEARN" "${multi[@]}" \
    --mixed_precision bf16 --main_process_port "$(free_port)" \
    "$REPO/jobs/e2e/grpo_e2e.py" > "$LOG-learner.log" 2>&1
  local rc=$?
  grep -E "^E2E|Error|error:" "$LOG-learner.log" | cut -c1-400 | tail -40
  [ $rc = 0 ] || { say "learner rc=$rc"; tail -40 "$LOG-learner.log" | cut -c1-300; }
  return $rc
}

rc=0
if [ "$ROLE" = A ] || [ "$ROLE" = both ]; then start_vllm || rc=1; fi
if { [ "$ROLE" = B ] || [ "$ROLE" = both ]; } && [ $rc = 0 ]; then
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -l 5 > "$LOG-mem-$ROLE.csv" &
  SMI=$!
  run_learner || rc=1
  kill $SMI
  say "peak memory MiB: $(sort -t, -k1,1 -k2,2 -V "$LOG-mem-$ROLE.csv" | awk -F', ' '{m[$1]=$2+0>m[$1]?$2+0:m[$1]} END {for (g in m) printf "gpu%s=%d ", g, m[g]}')"
  if [ $rc != 0 ] && [ "$HOLD_MIN" -gt 0 ]; then
    say "holding ${HOLD_MIN} min; touch $RDV/release to free"
    touch "$RDV/holding"; wait_file "$RDV/release" $((HOLD_MIN * 60))
  fi
  touch "$RDV/done"
fi
if [ "$ROLE" = A ] && [ $rc = 0 ]; then
  wait_file "$RDV/done" 7000
fi
[ "$ROLE" != B ] && grep -E "ERROR|Error" "$LOG-vllm.log" | cut -c1-300 | head -10
[ -n "${VP:-}" ] && { kill "$VP" 2>/dev/null; wait "$VP" 2>/dev/null; }
rm -rf "$LOCAL"
say "end rc=$rc"
exit $rc
