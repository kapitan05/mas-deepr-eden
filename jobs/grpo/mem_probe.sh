#!/bin/bash
# Board task (W2: one node, 2 GPUs = the W4 learner node): does the 8B
# full-weight GRPO learner fit, and at what speed? TRL's own training path,
# no vLLM (src/mas_deepr_eden/grpo/mem_probe.py). For each case MODE:BUDGET in
# PROBE_CASES (default: fsdp2, fsdp2_offload, bnb8bit at token budget 32768 =
# the profile's max_model_len, the longest sample GRPO can produce):
#   fresh : 4 optimizer steps (2 worst case: every micro-batch row one 32k
#           sample; 2 mixed role lengths), checkpoint at step 3
#   resume: from checkpoint-3, 2 steps; weight + optimizer fingerprints must
#           equal the ones taken at the save
# Same RunnerConfig defaults as production (fp32 master weights, grad accum 4,
# gradient checkpointing, lr 1e-6), same accelerate launch (grpo_accelerate_args).
# Results (home): runs/grpo/mem-probe/<case>/{fresh,resume}.log, probe.rank*.jsonl,
#   step_metrics.jsonl, gpu.csv, ckpt_du.txt; runs/grpo/mem-probe/RESULTS.tsv, DONE.
# A failing case (OOM, host-memory kill, timeout, resume MISMATCH) is a
# result, not a task failure. A crash (status fail(rc): a code/config bug,
# e.g. try 1 on 12-29) is not: that case stays not-done and the task exits 1
# without DONE (the worker retries once; the rerun redoes only those cases).
# 75 on USR1 (finished cases kept); 1 when the environment cannot be built.
# Env: PROBE_CASES, PROBE_MODEL (Qwen/Qwen3-8B), PROBE_PHASE_TIMEOUT_MIN (45),
#      PROBE_MIN_SAVE_GB (150: less free /tmp -> no save/resume for the case).
#      PROBE_RUN (mem-probe: output runs/grpo/<it>), PROBE_ALLOC_CONF
#      (PYTORCH_CUDA_ALLOC_CONF, default empty = PyTorch default; expandable_segments
#      tested 12-29: no gain).
set -uo pipefail
SRC=${SRC:-${CODE:-$HOME/mas-deepr-eden}}
. "$SRC/jobs/sft/_common.sh"
export GRPO_PROFILE=${GRPO_PROFILE:-qwen3-8b-think}
export HF_HOME=${GRPO_HF_HOME:-/tmp/$USER-hf}
GRPO_RUN=${PROBE_RUN:-mem-probe}
. "$SRC/jobs/grpo/grpo_lib.sh"   # HOME_OUT=runs/grpo/$GRPO_RUN, NODE_OUT=/tmp/$USER-grpo/$GRPO_RUN
. "$SRC/jobs/sft/_profile.sh"
CASES=${PROBE_CASES:-fsdp2:32768 fsdp2_offload:32768 bnb8bit:32768}
MODEL=${PROBE_MODEL:-Qwen/Qwen3-8B}
TO_MIN=${PROBE_PHASE_TIMEOUT_MIN:-45}
MIN_SAVE_GB=${PROBE_MIN_SAVE_GB:-150}
POOL=$REPO/runs/data/rl/rl_prompts_stage1.jsonl
GPUS=${CUDA_VISIBLE_DEVICES:-0,1}
say() { echo "[$(date +%T) mem-probe $(hostname)] $*"; }
mkdir -p "$HOME_OUT" "$NODE_OUT"
[ -s "$POOL" ] || { say "missing $POOL"; exit 1; }
case "$GPUS" in *,*) ;; *) say "needs 2 GPUs, got '$GPUS'"; exit 1 ;; esac

CP=""
STOP=0
CRASHED=""
on_usr1() { STOP=1; say "USR1: stopping"; [ -n "$CP" ] && kill -TERM "$CP" 2>/dev/null; }
trap on_usr1 USR1
SMI=""
trap '[ -n "$SMI" ] && kill "$SMI" 2>/dev/null; [ -n "$CP" ] && kill -TERM "$CP" 2>/dev/null' EXIT

load_profile_vars "$GRPO_PROFILE" || { say "bad profile $GRPO_PROFILE"; exit 1; }
. "$SRC/jobs/sft/_mas_env.sh" || { say "project env"; exit 1; }
VENV=$UV_PROJECT_ENVIRONMENT
grpo_install_trl "$VENV" || { say "pip install / import vllm+trl"; exit 1; }
PY=$VENV/bin/python
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.device_count(), 'gpus')"
say "weights $MODEL -> $HF_HOME"
"$PY" -c "from huggingface_hub import snapshot_download as s; \
print(s('$MODEL', allow_patterns=['*.json', '*.safetensors', '*.txt', 'tokenizer*', '*.model']))" \
  || { say "weights download failed"; exit 1; }

run_phase() {  # run_phase PHASE MAX_STEPS SAVE_STEPS WORST OUT LOG -> rc
  local env_args=(
    GRPO_RUN="$GRPO_RUN" GRPO_PROFILE="$GRPO_PROFILE" GRPO_MODEL="$MODEL"
    ${PROBE_ALLOC_CONF:+PYTORCH_CUDA_ALLOC_CONF=$PROBE_ALLOC_CONF}
    GRPO_PROMPTS="$POOL" GRPO_PROMPT_LIMIT=8 GRPO_OUT_DIR="$5"
    GRPO_VLLM_URL=http://127.0.0.1:9 GRPO_MAX_STEPS="$2" GRPO_SAVE_STEPS="$3"
    GRPO_SAVE_TOTAL_LIMIT=1 GRPO_MEMORY_MODE="$MODE" GRPO_TOKEN_BUDGET="$BUDGET"
    GRPO_N_LEARNERS=2 GRPO_REPORT_TO=none
  )
  CUDA_VISIBLE_DEVICES=$GPUS timeout -s TERM -k 120 "$((TO_MIN * 60))" \
    env "${env_args[@]}" "$VENV/bin/accelerate" launch "${GRPO_ACC[@]}" \
    -m mas_deepr_eden.grpo.mem_probe --phase "$1" --worst-steps "$4" > "$6" 2>&1 &
  CP=$!
  local r
  wait "$CP"; r=$?
  while kill -0 "$CP" 2>/dev/null; do wait "$CP"; r=$?; done   # USR1 interrupts wait
  CP=""
  return "$r"
}

for c in $CASES; do
  [ "$STOP" = 1 ] && break
  MODE=${c%%:*}; BUDGET=${c##*:}; NAME=$MODE-$BUDGET
  O=$NODE_OUT/$NAME; D=$HOME_OUT/$NAME
  if [ -f "$D/case.done" ]; then say "$NAME: done earlier, skipped"; continue; fi
  rm -rf "$O" "$D"; mkdir -p "$O" "$D"
  # unset any GRPO_* the task env may carry: RunnerConfig rejects unknown ones
  for v in $(compgen -e | grep '^GRPO_' | grep -vE '^GRPO_(PROFILE|HF_HOME|TRL_SPEC)$'); do unset "$v"; done
  grpo_accelerate_args "$MODE" 2 "$O" "$PY" || { say "$NAME: accelerate config failed"; continue; }
  FREE=$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)
  SAVE=3
  [ "${FREE:-0}" -ge "$MIN_SAVE_GB" ] || { SAVE=1000; say "$NAME: only ${FREE} GB free in /tmp: no save/resume"; }
  nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw --format=csv,noheader \
    -i "$GPUS" -l 2 > "$D/gpu.csv" 2>/dev/null &
  SMI=$!
  say "$NAME: fresh (4 steps, save at $SAVE, /tmp free ${FREE} GB) args: ${GRPO_ACC[*]}"
  run_phase fresh 4 "$SAVE" 2 "$O" "$D/fresh.log"; RF=$?
  RR=-
  if [ "$RF" = 0 ] && [ "$SAVE" = 3 ] && [ "$STOP" = 0 ]; then
    du -sh "$O"/checkpoint-* > "$D/ckpt_du.txt" 2>&1; ls -la "$O"/checkpoint-* >> "$D/ckpt_du.txt" 2>&1
    say "$NAME: resume (2 steps from checkpoint-3)"
    run_phase resume 5 "$SAVE" 1 "$O" "$D/resume.log"; RR=$?
  fi
  kill "$SMI" 2>/dev/null; wait "$SMI" 2>/dev/null; SMI=""
  cp "$O"/probe.rank*.jsonl "$O"/step_metrics.jsonl "$O"/accelerate_fsdp2.yaml "$D/" 2>/dev/null
  rm -rf "$O"   # one checkpoint is ~100 GB of node-local /tmp
  echo "fresh_rc=$RF resume_rc=$RR budget=$BUDGET" > "$D/rc.txt"
  say "$NAME: fresh rc=$RF resume rc=$RR"
  "$PY" -m mas_deepr_eden.grpo.mem_probe_report "$HOME_OUT" > "$HOME_OUT/RESULTS.tsv.tmp" \
    && mv "$HOME_OUT/RESULTS.tsv.tmp" "$HOME_OUT/RESULTS.tsv"
  if awk -F'\t' -v c="$NAME" '$1 == c && $3 ~ /^fail/ {f = 1} END {exit !f}' \
      "$HOME_OUT/RESULTS.tsv"; then
    CRASHED="$CRASHED $NAME"; say "$NAME: CRASHED (not a memory result), see $D/*.log"
    K="$D/crash-$(date +%m%d-%H%M%S)"; mkdir -p "$K"; cp "$D"/*.log "$D/rc.txt" "$K/" 2>/dev/null
  elif [ "$STOP" = 0 ]; then
    touch "$D/case.done"
  fi
done
[ "$STOP" = 1 ] && { say "stopped: rerun continues with the cases not done"; exit 75; }
if [ -n "$CRASHED" ]; then
  column -t -s $'\t' "$HOME_OUT/RESULTS.tsv" 2>/dev/null
  say "crashed cases:$CRASHED -> exit 1 (no DONE)"; exit 1
fi
column -t -s $'\t' "$HOME_OUT/RESULTS.tsv" 2>/dev/null || cat "$HOME_OUT/RESULTS.tsv"
{ date +%F' '%T; cat "$HOME_OUT/RESULTS.tsv"; } > "$HOME_OUT/DONE"
say "done: $HOME_OUT/RESULTS.tsv"
exit 0
