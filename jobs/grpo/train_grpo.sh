#!/bin/bash
# Production GRPO board task (Milestone 3.4).
# W4 = 2 nodes x 2 GPUs:
#   policy node : vLLM serving the policy (DP=2) + NCCL weight-sync endpoint
#   learner node: TRL AsyncGRPOTrainer on 2 GPUs (mas_deepr_eden.grpo.trl_train),
#                 MCP tool server (+ stall watchdog), the multi-agent rollouts
# W2 = 1 node x 2 GPUs (TASK_NNODES=1): vLLM (DP=1) on the first GPU, the learner
#   on the second (1 process; default GRPO_MEMORY_MODE=lora: an 8B full-weight
#   fp32 optimizer state does not fit one 96 GB GPU). Merged-weight sync.
# W4 runs on both nodes (queue/worker.py run_multi: TASK_NODE_RANK, TASK_NNODES).
# Roles are agreed at start: the node holding the newer local checkpoint
# trains (an 8B checkpoint with optimizer state is ~80 GB: never move it when
# not needed); on a tie rank 1 trains. Resumable across W4 jobs:
#   node-local $NODE_OUT/checkpoint-N (TRL: weights, optimizer, prompt position)
#   -> mirrored to $HOME_OUT/resume (GRPO_MIRROR_MODE=full|off) for a node change.
# Settings: GRPO_* env (task spec), see src/mas_deepr_eden/grpo/runner_core.py.
#   Required: GRPO_RUN, GRPO_PROMPTS (RL pool JSONL), GRPO_MAX_STEPS, and the
#             start weights: GRPO_MODEL (HF id or weights dir) or GRPO_MODEL_FILE
#             (file whose first line is one, e.g. runs/sft/qwen3-8b-think/FINAL_MODEL;
#             missing -> exit 75, not ready). runs/... paths are repo-relative.
#   Wrapper only: GRPO_MIRROR_S (600), GRPO_MIRROR_MODE (full|off),
#   GRPO_VLLM_GPU_UTIL (0.85), GRPO_MAX_MODEL_LEN (profile),
#   GRPO_TRL_SPEC (trl==1.20.0), GRPO_HF_HOME (node-local /tmp/$USER-hf).
#   Evals: the trainer writes bf16 snapshots (final_model; eval-export/step-N
#   every GRPO_EVAL_EVERY steps) -> copied to $HOME_OUT/evals/step-N.
# USR1 (worker: job ending) -> STOP file -> trainer saves at the next step end
# and exits 75; the next W4 job resumes. Exit: 0 = done ($HOME_OUT/DONE),
# 75 = not finished yet (no attempt used), other = failure.
set -uo pipefail
SRC=${SRC:-${CODE:-$HOME/mas-deepr-eden}}
. "$SRC/jobs/sft/_common.sh"
: "${GRPO_RUN:?GRPO_RUN required}" "${GRPO_PROMPTS:?GRPO_PROMPTS required}"
: "${GRPO_MAX_STEPS:?GRPO_MAX_STEPS required}"
export GRPO_PROFILE=${GRPO_PROFILE:-qwen3-8b-think}
# weights stay node-local (as the 8B eval/gen tasks): 16 GB per model, not home quota
export HF_HOME=${GRPO_HF_HOME:-/tmp/$USER-hf}
repo_path() { case "$1" in /*) echo "$1" ;; runs/*) echo "$REPO/$1" ;; *) echo "$1" ;; esac; }
# GRPO_HF_PUSH=0 (smokes): no weight/run push to the HF backup repos (.env sets
# HF_BACKUP_REPO; free plan = 100 GB private, one 8B snapshot = 16 GB)
if [ "${GRPO_HF_PUSH:-1}" = 0 ]; then HF_BACKUP_REPO=; HF_MODEL_REPO=; fi
RUN=$GRPO_RUN
. "$SRC/jobs/grpo/grpo_lib.sh"   # HOME_OUT=runs/grpo/$RUN, NODE_OUT=/tmp/$USER-grpo/$RUN
. "$SRC/jobs/sft/_profile.sh"

RANK=${TASK_NODE_RANK:-0}
NNODES=${TASK_NNODES:-1}
ATT=${TASK_ATTEMPT:-1}
RDV=$REPO/runs/rdv/grpo-$RUN-${SLURM_JOB_ID:-manual}-a$ATT
LOGD=$HOME_OUT/logs
LOGP=$LOGD/${SLURM_JOB_ID:-manual}-a$ATT
MIRROR_S=${GRPO_MIRROR_S:-600}
MIRROR_MODE=${GRPO_MIRROR_MODE:-full}
TRL_SPEC=${GRPO_TRL_SPEC:-trl==1.20.0}
mkdir -p "$RDV" "$LOGD" "$NODE_OUT"
NODE_IP=$(ip -4 -o addr show eno16905np1 2>/dev/null | awk '{print $4}' | cut -d/ -f1)
NODE_IP=${NODE_IP:-$(hostname -I 2>/dev/null | awk '{print $1}')}
export VLLM_HOST_IP=${NODE_IP:-127.0.0.1}
export NCCL_SOCKET_IFNAME=eno16905np1 GLOO_SOCKET_IFNAME=eno16905np1
export NCCL_SOCKET_FAMILY=AF_INET NCCL_IB_DISABLE=1 NCCL_DEBUG=${NCCL_DEBUG:-WARN}
say() { echo "[$(date +%T) grpo $RUN r$RANK $(hostname)] $*"; }
fail() { say "FAIL: $*"; grpo_event "rank $RANK: $*"; touch "$RDV/fail"; exit 1; }
wait_rdv() {  # wait_rdv FILE TIMEOUT_S -> 0 when FILE exists; 1 on fail/timeout
  local end=$(( $(date +%s) + $2 ))
  while [ "$(date +%s)" -lt "$end" ]; do
    [ -e "$1" ] && return 0
    [ -e "$RDV/fail" ] && return 1
    sleep 5
  done
  return 1
}
PIDS=()
STOP_REQ=0
on_usr1() { STOP_REQ=1; touch "$NODE_OUT/STOP" "$RDV/stop_req"; say "USR1: stop requested"; }
trap on_usr1 USR1
cleanup() {
  cleanup_pids "${PIDS[@]}"
  grpo_stop_mcp
  grpo_run_unlock
}
trap cleanup EXIT

# -- 0. finished already? inputs present? -------------------------------------------
if [ -f "$HOME_OUT/DONE" ]; then
  say "$HOME_OUT/DONE exists: nothing to do"
  exit 0
fi
case "$NNODES" in 1|2) ;; *) fail "needs TASK_NNODES 1 (W2) or 2 (W4), got $NNODES" ;; esac
if [ -n "${GRPO_MODEL_FILE:-}" ]; then
  MF=$(repo_path "$GRPO_MODEL_FILE")
  [ -s "$MF" ] || { say "GRPO_MODEL_FILE $MF missing: not ready"; touch "$RDV/fail"; exit 75; }
  GRPO_MODEL=$(head -1 "$MF" | tr -d '[:space:]')
fi
[ -n "${GRPO_MODEL:-}" ] || fail "GRPO_MODEL or GRPO_MODEL_FILE required"
GRPO_MODEL=$(repo_path "$GRPO_MODEL")
GRPO_PROMPTS=$(repo_path "$GRPO_PROMPTS")
export GRPO_MODEL GRPO_PROMPTS
case "$GRPO_MODEL" in
  /*) ls "$GRPO_MODEL"/*.safetensors >/dev/null 2>&1 || fail "no weights in $GRPO_MODEL" ;;
esac
[ -s "$GRPO_PROMPTS" ] || fail "missing RL pool $GRPO_PROMPTS"
rm -f "$NODE_OUT/STOP"

# -- 1. roles: newest local checkpoint trains -----------------------------------------
local_step() {
  local c best=0 s
  for c in "$NODE_OUT"/checkpoint-*; do
    [ -f "$c/trainer_state.json" ] && [ -f "$c/rollout_state.json" ] || continue
    s=${c##*-}
    [[ $s =~ ^[0-9]+$ ]] && [ "$s" -gt "$best" ] && best=$s
  done
  echo "$best"
}
MY_STEP=$(local_step)
GPU_LIST=${CUDA_VISIBLE_DEVICES:-0,1}
if [ "$NNODES" = 1 ]; then
  ROLE=single
  POLICY_GPUS=${GPU_LIST%%,*}; LEARNER_GPUS=${GPU_LIST#*,}
  [ "$POLICY_GPUS" != "$LEARNER_GPUS" ] || fail "W2 layout needs 2 GPUs, got '$GPU_LIST'"
  POLICY_DP=1; NPROC=1
  export GRPO_N_LEARNERS=1 GRPO_MEMORY_MODE=${GRPO_MEMORY_MODE:-lora}
  say "role=single (vLLM gpu $POLICY_GPUS, learner gpu $LEARNER_GPUS, local ckpt step $MY_STEP)"
else
  POLICY_GPUS=$GPU_LIST; LEARNER_GPUS=$GPU_LIST; POLICY_DP=2; NPROC=2
  echo "$MY_STEP $(hostname)" > "$RDV/ckpt.$RANK.tmp" && mv "$RDV/ckpt.$RANK.tmp" "$RDV/ckpt.$RANK"
  OTHER=$((1 - RANK))
  wait_rdv "$RDV/ckpt.$OTHER" 900 || fail "peer rank $OTHER never reported"
  OTHER_STEP=$(awk '{print $1}' "$RDV/ckpt.$OTHER")
  if [ "$MY_STEP" -gt "$OTHER_STEP" ] || { [ "$MY_STEP" = "$OTHER_STEP" ] && [ "$RANK" = 1 ]; }; then
    ROLE=learner
  else
    ROLE=policy
  fi
  say "role=$ROLE (local ckpt step $MY_STEP, peer $OTHER_STEP)"
fi
# -- 1b. every checkpoint lost (both nodes and the home copy): continue from the
# newest export evals/step-N (weights only, optimizer state fresh); the trainer
# keeps step N and the prompt position (trl_train.SegmentStartCallback). Both
# ranks decide alike from home files. GRPO_SEGMENT_RESTART=0: start over instead
# (to restart a stage from scratch, also move its evals/ away).
ANY_STEP=$MY_STEP
if [ "$NNODES" != 1 ] && [ "$OTHER_STEP" -gt "$ANY_STEP" ]; then ANY_STEP=$OTHER_STEP; fi
if [ "$ANY_STEP" = 0 ] && [ "${GRPO_SEGMENT_RESTART:-1}" = 1 ] && [ ! -f "$HOME_OUT/DONE" ] \
    && [ -z "$(grpo_latest_ckpt "$HOME_OUT/resume" COMPLETE)" ]; then
  SEG=$(grpo_newest_export "$HOME_OUT")
  if [ -n "$SEG" ]; then
    GRPO_MODEL=$SEG; GRPO_SEGMENT_FROM=$SEG; export GRPO_MODEL GRPO_SEGMENT_FROM
    say "segment restart from $SEG"
    [ "$ROLE" = policy ] || grpo_event "no checkpoint on either node or at home: continuing from export $(basename "$SEG") (weights only, optimizer state fresh)"
  fi
fi
if [ "$ROLE" != policy ]; then   # this node writes the checkpoints
  grpo_home_room
  grpo_node_room "${GRPO_MEMORY_MODE:-fsdp2}" \
    || fail "node disk too small for checkpoints (save_total_limit ${GRPO_SAVE_TOTAL_LIMIT:-2} + 1 x ${GRPO_CKPT_GB:-110} GiB)"
fi

# -- 2. environment (same on both nodes; proven in jobs/grpo/run.sh) -------------------
load_profile_vars "$GRPO_PROFILE" || fail "bad profile $GRPO_PROFILE"
MAX_MODEL_LEN=${GRPO_MAX_MODEL_LEN:-${PROFILE_MAX_MODEL_LEN:-32768}}
. "$SRC/jobs/sft/_mas_env.sh" || fail "project env"     # uv sync, mas-deepr clone
VENV=$UV_PROJECT_ENVIRONMENT
GRPO_TRL_SPEC=$TRL_SPEC grpo_install_trl "$VENV" || fail "pip install / import vllm+trl"
PY=$VENV/bin/python
GRPO_PY=$PY
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader \
  -l 30 > "$LOGP-gpu-$ROLE.csv" 2>/dev/null &
PIDS+=($!)

# -- 3a. policy server (W4: policy node, both GPUs; W2: first GPU) ---------------------
VP=""
start_policy() {  # -> VP (pid), $RDV/url
  local P host
  "$VENV/bin/vllm" serve --help=all 2>/dev/null | grep -q -- "--return-sampling-mask" \
    || fail "vLLM $VLLM_SPEC lacks --return-sampling-mask (TRL top_k/top_p replay)"
  P=$(free_port)
  CUDA_VISIBLE_DEVICES=$POLICY_GPUS VLLM_SERVER_DEV_MODE=1 "$VENV/bin/vllm" serve "$GRPO_MODEL" \
    --host 0.0.0.0 --port "$P" --data-parallel-size "$POLICY_DP" --enable-scale-out \
    --weight-transfer-config '{"backend":"nccl"}' \
    --logprobs-mode processed_logprobs --max-logprobs -1 --return-sampling-mask \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "${GRPO_VLLM_GPU_UTIL:-0.85}" > "$LOGP-vllm.log" 2>&1 &
  VP=$!
  PIDS+=("$VP")
  wait_http "http://127.0.0.1:$P/health" "$VP" 1800 \
    || { tail -30 "$LOGP-vllm.log"; fail "vLLM did not come up"; }
  host=$VLLM_HOST_IP; [ "$ROLE" = single ] && host=127.0.0.1
  echo "http://$host:$P" > "$RDV/url.tmp" && mv "$RDV/url.tmp" "$RDV/url"
  say "vLLM up at $(cat "$RDV/url") (gpus $POLICY_GPUS, dp $POLICY_DP)"
}
if [ "$ROLE" = policy ]; then
  start_policy
  say "waiting for the learner"
  while :; do
    [ -e "$RDV/done" ] && break
    [ -e "$RDV/fail" ] && { say "learner failed"; exit 1; }
    kill -0 "$VP" 2>/dev/null || { tail -30 "$LOGP-vllm.log"; fail "vLLM died"; }
    sleep 10 & wait $!
  done
  case "$(cat "$RDV/done")" in
    done) say "learner finished"; exit 0 ;;
    *) say "learner stopped: resume next job"; exit 75 ;;
  esac
fi

# -- 3b. learner node -----------------------------------------------------------------
grpo_run_lock || fail "run lock held by another job"
grpo_restore_state || fail "state restore"
# extra append-only files grpo_lib does not carry: never let a shorter node copy win
EXTRA_FILES=(groups.jsonl health.jsonl telemetry.jsonl lr_changes.jsonl)
for f in "${EXTRA_FILES[@]}"; do
  if [ -s "$HOME_OUT/$f" ] && [ "$(_grpo_line_count "$HOME_OUT/$f")" -gt "$(_grpo_line_count "$NODE_OUT/$f")" ]; then
    cp "$HOME_OUT/$f" "$NODE_OUT/$f"
  fi
done
mirror_all() {  # serialized: the periodic loop and the final call never overlap
  (
    flock -w 900 9 || { say "mirror lock busy: skipped"; exit 0; }
    local f c s
    for f in "${EXTRA_FILES[@]}"; do
      [ -s "$NODE_OUT/$f" ] || continue
      [ "$(_grpo_line_count "$NODE_OUT/$f")" -ge "$(_grpo_line_count "$HOME_OUT/$f")" ] || continue
      _grpo_timeout 180 cp "$NODE_OUT/$f" "$HOME_OUT/$f.tmp" && mv "$HOME_OUT/$f.tmp" "$HOME_OUT/$f"
    done
    [ -s "$NODE_OUT/run_config.json" ] && cp "$NODE_OUT/run_config.json" "$HOME_OUT/run_config.json"
    # exports first: they have priority over the resume copy for home quota
    for c in "$NODE_OUT"/eval-export/step-*; do   # trainer: bf16 snapshot + READY
      s=${c##*-}
      [[ $s =~ ^[0-9]+$ ]] && [ -f "$c/READY" ] || continue
      grpo_export_eval_ckpt "$c" "$s" "$PY" && rm -rf "$c"
    done
    if [ "$MIRROR_MODE" = full ]; then
      # --quiet: a checkpoint must be CKPT_QUIET_S old (the final call sets 0)
      grpo_mirror_state --quiet || true
    else  # telemetry/status/rubrics only: no checkpoint qualifies
      grpo_mirror_state "$NODE_OUT/.no-checkpoint" || true
    fi
  ) 9>"$NODE_OUT/.mirror.lock"
}
grpo_start_mcp_with_watchdog "$PY" "$MAS_DIR" "$LOGD" || fail "MCP"
[ "$ROLE" = single ] && start_policy
wait_rdv "$RDV/url" 2400 || fail "no vLLM url from the policy node"

export GRPO_VLLM_URL; GRPO_VLLM_URL=$(cat "$RDV/url")
export GRPO_OUT_DIR=$NODE_OUT GRPO_STOP_FILE=$NODE_OUT/STOP GRPO_PROFILE
export GRPO_COST_LEDGER=${GRPO_COST_LEDGER:-$HOME_OUT/judge_cost.json}  # judge spend across jobs (cap: GRPO_MAX_JUDGE_COST_USD)
export MAS_CONTEXT_WINDOW_TOKENS=$MAX_MODEL_LEN
MODE=${GRPO_MEMORY_MODE:-fsdp2}
grpo_accelerate_args "$MODE" "$NPROC" "$NODE_OUT" "$PY" || fail "accelerate config"
ACC=("${GRPO_ACC[@]}")
( while sleep "$MIRROR_S"; do mirror_all; done ) &
MIRROR_PID=$!
PIDS+=("$MIRROR_PID")
grpo_event "learner start ($ROLE): model=$GRPO_MODEL steps=$GRPO_MAX_STEPS mode=$MODE vllm=$GRPO_VLLM_URL resume_step=$MY_STEP"
# GRPO_ALLOC_CONF (learner only): PYTORCH_CUDA_ALLOC_CONF; unset = PyTorch default.
# expandable_segments:True tested 12-29 on 8B fsdp2: no gain (94.0 of 95 GiB
# reserved either way, same step times), so the proven default stays.
CUDA_VISIBLE_DEVICES=$LEARNER_GPUS env ${GRPO_ALLOC_CONF:+PYTORCH_CUDA_ALLOC_CONF=$GRPO_ALLOC_CONF} \
  "$VENV/bin/accelerate" launch "${ACC[@]}" \
  -m mas_deepr_eden.grpo.trl_train > "$LOGP-learner.log" 2>&1 &
LP=$!
PIDS+=("$LP")
rc=""
VLLM_DIED=0
( # W2: the policy server shares this script; a dead server stops the learner
  while [ -n "$VP" ] && sleep 15; do
    kill -0 "$VP" 2>/dev/null || { touch "$RDV/vllm_died" "$NODE_OUT/STOP"; exit 0; }
  done
) &
PIDS+=($!)
while [ -z "$rc" ]; do
  wait "$LP"; r=$?
  kill -0 "$LP" 2>/dev/null || rc=$r   # wait returns early when USR1 arrives
  if [ -z "$rc" ] && [ -e "$RDV/fail" ]; then
    say "policy node failed: stopping the learner"; touch "$NODE_OUT/STOP"
  fi
done
[ -e "$RDV/vllm_died" ] && { VLLM_DIED=1; tail -30 "$LOGP-vllm.log"; }
# accelerate launch (torchrun) reports a rank's exit 75 (stopped on request, saved)
# as ChildFailedError rc 1 (12-31: a requested stop at step 69 became "retry")
if [ "$rc" != 0 ] && [ "$rc" != 75 ] && learner_stop_75 "$LOGP-learner.log"; then
  say "learner rc=$rc: torchrun wrapped a requested stop (every failed rank exit 75): 75"
  rc=75
fi
grep -E "^GRPO " "$LOGP-learner.log" | cut -c1-400
[ "$rc" = 0 ] || [ "$rc" = 75 ] || { grep -v -i warn "$LOGP-learner.log" | tail -40 | cut -c1-300; }
kill "$MIRROR_PID" 2>/dev/null; wait "$MIRROR_PID" 2>/dev/null
# learner has exited: its newest checkpoint is final, no quiet period needed
CKPT_QUIET_S=0 mirror_all   # waits for a running periodic mirror (lock)
case "$rc" in
  0)
    [ -f "$NODE_OUT/TRAIN_DONE" ] || fail "learner rc 0 without TRAIN_DONE"
    STEP=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['step'])" "$NODE_OUT/TRAIN_DONE")
    [ -d "$NODE_OUT/final_model" ] && { grpo_export_eval_ckpt "$NODE_OUT/final_model" "$STEP" "$PY" || fail "final export"; }
    [ -d "$HOME_OUT/evals/step-$STEP" ] && echo "$HOME_OUT/evals/step-$STEP" > "$HOME_OUT/FINAL_MODEL"  # next stage / final evals (MODEL_FILE)
    echo "step=$STEP model=$HOME_OUT/evals/step-$STEP" > "$HOME_OUT/DONE"
    grpo_event "DONE at step $STEP"
    echo done > "$RDV/done"
    exit 0 ;;
  75)
    [ "$VLLM_DIED" = 1 ] && fail "vLLM died (step $(_grpo_status_step "$NODE_OUT/status.json") saved)"
    grpo_event "stopped at step $(_grpo_status_step "$NODE_OUT/status.json"): resume next job"
    echo stopped > "$RDV/done"
    exit 75 ;;
  *)
    fail "learner rc=$rc (log $LOGP-learner.log)" ;;
esac
