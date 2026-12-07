#!/bin/bash
# Diagnostic GRPO. Node A = vLLM x2, node B = learner (FSDP2, 2 GPUs).
# Phases "name:lr:steps", most informative first; vLLM restarts per phase.
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
MODEL=${MODEL:-Qwen/Qwen3-4B-Instruct-2507}
PHASES=${PHASES:-"high:1e-4:6 ctrl:0:6 low:1e-6:6"}
LATEST_START_S=${LATEST_START_S:-2400}  # no new phase after this (1 h limit)
N_VLLM=2 N_LEARN=2
ROLE=$([ "${SLURM_NODEID}" = 0 ] && echo A || echo B)
RDV=$REPO/runs/rdv/diag-$SLURM_JOB_ID; mkdir -p "$RDV"
RES=$REPO/runs/diag/$SLURM_JOB_ID; mkdir -p "$RES"
LOG=$REPO/logs/diag-$SLURM_JOB_ID
IP=$(ip -4 -o addr show eno16905np1 | awk '{print $4}' | cut -d/ -f1)
export VLLM_HOST_IP=$IP
export NCCL_SOCKET_IFNAME=eno16905np1 GLOO_SOCKET_IFNAME=eno16905np1
export NCCL_SOCKET_FAMILY=AF_INET NCCL_IB_DISABLE=1 NCCL_DEBUG=WARN
say() { echo "[$(date +%T) $ROLE $(hostname)] $*"; }
T0=$SECONDS

put() { echo "$1" > "$2.tmp" && mv "$2.tmp" "$2"; }  # atomic

wait_file() {  # wait_file PATH SECONDS
  for _ in $(seq 1 $(($2 / 5))); do
    [ -e "$1" ] && return 0
    [ -e "$RDV/fail" ] && return 1
    sleep 5
  done
  return 1
}

say "install"
uv venv --python 3.12 "$LOCAL/v" >/dev/null && . "$LOCAL/v/bin/activate" || exit 1
uv pip install -q "$VLLM_SPEC" "$VLLM_EXTRA" trl==1.18.2 "transformers[kernels]" \
  accelerate datasets aiohttp jmespath || { touch "$RDV/fail"; exit 1; }
say "installed"

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used \
  --format=csv,noheader -l 5 > "$LOG-gpu-$ROLE.csv" &
SMI=$!
VP=

serve_phase() {  # node A
  local name=$1 p
  p=$(free_port)
  say "$name: vLLM serve"
  CUDA_VISIBLE_DEVICES=0,1 VLLM_SERVER_DEV_MODE=1 vllm serve "$MODEL" --host 0.0.0.0 \
    --port "$p" --data-parallel-size $N_VLLM --enable-scale-out \
    --weight-transfer-config '{"backend":"nccl"}' --logprobs-mode processed_logprobs \
    --max-logprobs -1 --max-model-len 8192 --gpu-memory-utilization 0.6 \
    > "$LOG-$name-vllm.log" 2>&1 &
  VP=$!
  wait_http "http://localhost:$p/health" "$VP" 900 \
    || { say "$name: vllm failed"; tail -30 "$LOG-$name-vllm.log"; touch "$RDV/fail"; return 1; }
  echo "http://$IP:$p" > "$RDV/$name/url.tmp" && mv "$RDV/$name/url.tmp" "$RDV/$name/url"
  say "$name: vllm up"
  wait_file "$RDV/$name/done" 2700
  kill "$VP" 2>/dev/null; wait "$VP" 2>/dev/null; VP=
  say "$name: vllm stopped"
}

compare() {  # compare NAME TAG REF
  CUDA_VISIBLE_DEVICES=0 URL=$URL SERVED=$MODEL REF=$3 TAG=$2 STATE=$RES/$1 \
    PROMPTS=$REPO/runs/data/prompts.jsonl REPLICAS=$N_VLLM \
    timeout 600 python "$REPO/jobs/diag/compare.py" > "$LOG-$1-cmp-$2.log" 2>&1 \
    || { say "$1: compare $2 FAILED"; tail -15 "$LOG-$1-cmp-$2.log" | cut -c1-300; }
  grep "^CMP" "$LOG-$1-cmp-$2.log"
}

train_phase() {  # node B
  local name=$1 lr=$2 steps=$3 rc
  wait_file "$RDV/$name/url" 1200 || { say "$name: no vllm url"; return 1; }
  URL=$(cat "$RDV/$name/url")
  say "$name: compare base weights (noise floor)"
  compare "$name" base "$MODEL"
  say "$name: train lr=$lr steps=$steps"
  CUDA_VISIBLE_DEVICES=0,1 MODEL=$MODEL VLLM_URL=$URL OUT=$LOCAL/out-$name \
    STATE=$RES/$name N_LEARN=$N_LEARN LR=$lr STEPS=$steps \
    PROMPTS=$REPO/runs/data/prompts.jsonl \
    timeout 1200 accelerate launch --num_processes $N_LEARN --multi_gpu \
    --mixed_precision bf16 --main_process_port "$(free_port)" \
    "$REPO/jobs/diag/grpo_diag.py" > "$LOG-$name-learner.log" 2>&1
  rc=$?
  grep -E "^E2E" "$LOG-$name-learner.log" | cut -c1-900
  if [ $rc = 0 ]; then
    say "$name: compare trained weights"
    compare "$name" final "$LOCAL/out-$name/final"
  else
    say "$name: learner rc=$rc"; grep -vi warning "$LOG-$name-learner.log" | tail -30 | cut -c1-300
  fi
  rm -rf "$LOCAL/out-$name"
  return $rc
}

rc=0
for phase in $PHASES; do
  IFS=: read -r name lr steps <<< "$phase"
  mkdir -p "$RDV/$name" "$RES/$name"
  if [ "$ROLE" = A ]; then
    # node B decides whether the phase runs; both must agree
    wait_file "$RDV/$name/go" 2000 || break
    [ "$(cat "$RDV/$name/go")" = yes ] || break
    serve_phase "$name" || { rc=1; break; }
  else
    if [ $((SECONDS - T0)) -gt "$LATEST_START_S" ]; then
      say "$name: skipped, not enough time"; put no "$RDV/$name/go"; break
    fi
    put yes "$RDV/$name/go"
    train_phase "$name" "$lr" "$steps" || rc=1
    touch "$RDV/$name/done"
    [ $rc = 0 ] || { touch "$RDV/fail"; break; }
  fi
done

kill $SMI 2>/dev/null
[ -n "$VP" ] && { kill "$VP" 2>/dev/null; wait "$VP" 2>/dev/null; }
say "gpu util mean / mem peak: $(awk -F', ' '{u[$2]+=$3+0; n[$2]++; if ($4+0>m[$2]) m[$2]=$4+0}
  END {for (g in n) printf "gpu%s=%d%%/%dMiB ", g, u[g]/n[g], m[g]}' "$LOG-gpu-$ROLE.csv")"
rm -rf "$LOCAL"
say "end rc=$rc"
exit $rc
