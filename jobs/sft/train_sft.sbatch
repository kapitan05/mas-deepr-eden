#!/bin/bash
# Full SFT with LLaMA-Factory (pinned, LF_REV) on 2 GPUs, DR-Tulu recipe
# (sft/configs/qwen3-4b-sft.yaml). Stops cleanly before the 1-day limit ->
# resubmit the same command (or pre-submit: sbatch --dependency=afterany:<id>);
# it resumes from the latest checkpoint.
#
# Storage (Lustre home is flaky and has a 200 GB quota; node disk ~450 GB):
#   node-local  /tmp/$USER-sft/<run>   LLaMA-Factory output_dir: full ZeRO-3
#               checkpoints (~56 GB each, save_total_limit 1 -> 2 coexist only
#               while saving). Survives between jobs on the same node.
#   home (SSD)  runs/sft/<run>/resume/checkpoint-N   ONLY the latest full
#               checkpoint (copy-then-delete -> peak 112 GB), so any node can
#               resume after the job limit or a node reboot.
#               runs/sft/<run>/evals/step-N   8 GB bf16 weights for evals:
#               the first checkpoint at/after each epoch in EXPORT_EPOCHS + the
#               final model; also pushed to the private HF model repo
#               HF_MODEL_REPO (if set; needs HF_TOKEN in .env).
#               W&B identity, trainer logs, TRAIN_DONE.
# Evals run after training (jobs/sft/eval_watch.sh, login node), DR-Tulu style:
# fixed test-benchmark subsets, progress only, final = last step.
#   CODE_REV=sft-train-eval sbatch jobs/sft/train_sft.sbatch   (code from GitHub)
# Pilot: RUN=pilot SAVE_STEPS=20 EXTRA_ARGS="num_train_epochs=1 max_samples=9000" sbatch ...
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:2
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 23:50:00
#SBATCH --signal=B:USR1@900
#SBATCH -J sft-train
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
RUN=${RUN:-qwen3-4b}
DATA_DIR=${DATA_DIR:-$REPO/runs/data/sft}
case "$DATA_DIR" in /*) ;; *) DATA_DIR=$REPO/$DATA_DIR ;; esac
HOME_OUT=$REPO/runs/sft/$RUN                # small + latest full checkpoint (SSD pool)
NODE_OUT=/tmp/$USER-sft/$RUN                # LF output_dir (node-local)
SAVE_STEPS=${SAVE_STEPS:-}        # = eval_steps; from the pilot's steps/epoch
EXTRA_ARGS=${EXTRA_ARGS:-}        # more key=value overrides for llamafactory-cli
EXPORT_EPOCHS=${EXPORT_EPOCHS:-1 3}  # + final -> 3 evaluated checkpoints (5 epochs)
HF_MODEL_REPO=${HF_MODEL_REPO:-${HF_BACKUP_REPO:+${HF_BACKUP_REPO%%/*}/sft-$RUN}}
# Code: CODE_REV=<branch|sha> clones this repo from GitHub to node-local disk.
SRC=$REPO
if [ -n "${CODE_REV:-}" ]; then
  SRC=$LOCAL/code
  git clone -q https://github.com/kapitan05/mas-deepr-eden.git "$SRC" && git -C "$SRC" checkout -q "$CODE_REV" \
    || { echo "cannot clone mas-deepr-eden $CODE_REV"; exit 1; }
  echo "code: mas-deepr-eden $(git -C "$SRC" rev-parse --short HEAD) (node-local clone)"
fi
CFG=${CFG:-$SRC/sft/configs/qwen3-4b-sft.yaml}
# Pinned: 885a4ca is the commit whose render + loss mask was verified (ledger P1).
LF_REV=${LF_REV:-885a4ca}
LF=$LOCAL/llama-factory
test -s "$DATA_DIR/dataset_info.json" || { echo "no dataset in $DATA_DIR (export first)"; exit 1; }
git clone -q https://github.com/hiyouga/LLaMA-Factory.git "$LF" && git -C "$LF" checkout -q "$LF_REV" \
  || { echo "cannot check out LLaMA-Factory $LF_REV"; exit 1; }
echo "LLaMA-Factory $(git -C "$LF" rev-parse --short HEAD); node $(hostname); node-local out $NODE_OUT"

uv venv --python 3.12 "$LOCAL/venv" >/dev/null
. "$LOCAL/venv/bin/activate"
# torch: default PyPI wheel (cu13x worked on this driver in the smoke job).
uv pip install -e "$LF[metrics]" "transformers==5.17.0" "deepspeed>=0.17" liger-kernel wandb tenacity || exit 1
python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())"
export PYTHONPATH=$SRC/src

cd "$SRC"
mkdir -p "$HOME_OUT/evals" "$HOME_OUT/resume" "$NODE_OUT"
df -h /tmp | tail -1
# -- resume: node-local checkpoint if this node has one, else the home copy
# sort -V: paths hold '-' (mrazantsau-sft), so sort -t- -k2 -n was lexicographic.
latest() { ls -d "$1"/checkpoint-* 2>/dev/null | grep -v '\.part$' | sort -V | tail -1; }
# A save cut by a kill leaves checkpoint-N without trainer_state.json (HF
# writes it last). HF get_last_checkpoint takes the highest N regardless ->
# resume would crash; drop it so the previous complete checkpoint is used.
for c in "$NODE_OUT"/checkpoint-*; do
  [ -d "$c" ] && [ ! -f "$c/trainer_state.json" ] || continue
  echo "$(date +%T) removing incomplete $(basename "$c") (save was cut)"; rm -rf "$c"
done
rm -rf "$NODE_OUT/.restore"
if [ -z "$(latest "$NODE_OUT")" ] && [ -n "$(latest "$HOME_OUT/resume")" ]; then
  C=$(latest "$HOME_OUT/resume")
  echo "$(date +%T) restoring $(basename "$C") from home -> node"
  # Via a hidden name: LF only resumes from a fully copied checkpoint-N.
  cp -r "$C" "$NODE_OUT/.restore" && mv "$NODE_OUT/.restore" "$NODE_OUT/$(basename "$C")" \
    || { echo "restore failed"; rm -rf "$NODE_OUT/.restore"; exit 1; }
fi
# -- W&B: one run per RUN across chained jobs (+ metadata on first job)
export WANDB_PROJECT=${WANDB_PROJECT:-mas-deepr-eden} WANDB_DIR=$LOCAL/wandb
STEP_ARGS=(); [ -n "$SAVE_STEPS" ] && STEP_ARGS=(save_steps="$SAVE_STEPS" eval_steps="$SAVE_STEPS")
python -m mas_deepr_eden.sft.wandb_meta --output-dir "$HOME_OUT" \
  --data-dir "$DATA_DIR" --config "$CFG" --repo "$SRC" --lf-rev "$LF_REV" \
  --prefix "sft-$RUN" --cli-args "${STEP_ARGS[*]} $EXTRA_ARGS nproc=${NPROC:-2}" \
  > "$HOME_OUT/wandb.env" || { echo "wandb_meta failed"; exit 1; }
set -a; . "$HOME_OUT/wandb.env"; set +a
echo "W&B run $WANDB_RUN_ID (evals: $SFT_EVAL_RUN_ID)"

# -- eval weights: consolidated bf16 (ZeRO-3 stage3_gather_16bit_weights_on_
# model_save) + config/tokenizer -> home evals/step-N (+ HF model repo).
export_ckpt() {  # export_ckpt SRC STEP
  local d=$HOME_OUT/evals/step-$2
  [ -f "$d/READY" ] && return 0
  mkdir -p "$d"
  timeout -s KILL 1800 cp "$1"/*.safetensors "$d"/ || return 1
  cp "$1"/*.json "$1"/*.txt "$1"/*.jinja "$d"/ 2>/dev/null
  touch "$d/KEEP" "$d/READY"; echo "$(date +%T) exported $(basename "$1") -> evals/step-$2"
  if [ -n "$HF_MODEL_REPO" ] && [ -n "${HF_TOKEN:-}" ]; then
    timeout -s KILL 3600 python -m mas_deepr_eden.sft.hf_backup --dir "$d" --repo "$HF_MODEL_REPO" \
      --repo-type model --path-in-repo "step-$2" --allow '*.safetensors' '*.json' '*.txt' '*.jinja' \
      && touch "$d/ON_HF" || echo "$(date +%T) HF push of step-$2 FAILED"
  fi
}
# -- latest full checkpoint -> home/resume. Copy-then-delete: the old copy is
# removed only once the new one is COMPLETE, so home always holds a resumable
# checkpoint (peak 2 x 56 GB; fits since the judge weights left home).
mirror_ckpt() {  # mirror_ckpt CKPT_DIR
  local n; n=$(basename "$1")
  [ -f "$HOME_OUT/resume/$n/COMPLETE" ] && return 0
  rm -rf "$HOME_OUT/resume/$n.part"
  if timeout -s KILL 3600 cp -r "$1" "$HOME_OUT/resume/$n.part" \
      && touch "$HOME_OUT/resume/$n.part/COMPLETE" && mv "$HOME_OUT/resume/$n.part" "$HOME_OUT/resume/$n"; then
    for o in "$HOME_OUT"/resume/checkpoint-*; do [ "$o" = "$HOME_OUT/resume/$n" ] || rm -rf "$o"; done
    echo "$(date +%T) resume copy $n -> home"
  else
    rm -rf "$HOME_OUT/resume/$n.part"; echo "$(date +%T) resume copy $n FAILED (older home copy kept)"
  fi
}
ckpt_epoch() { python -c "import json,sys;print(int(json.load(open(sys.argv[1]))['epoch']+1e-6))" "$1/trainer_state.json" 2>/dev/null; }
( while sleep 60; do
    c=$(latest "$NODE_OUT"); [ -n "$c" ] && [ -f "$c/trainer_state.json" ] || continue
    age=$(( $(date +%s) - $(stat -c %Y "$c/trainer_state.json") ))
    [ "$age" -ge 60 ] || continue          # written after the weights
    ep=$(ckpt_epoch "$c"); [ -n "$ep" ] || continue
    for E in $EXPORT_EPOCHS; do            # first checkpoint at/after epoch E
      [ "$ep" -ge "$E" ] && [ ! -f "$HOME_OUT/evals/epoch-$E" ] || continue
      export_ckpt "$c" "${c##*-}" && echo "${c##*-}" > "$HOME_OUT/evals/epoch-$E"
    done
    mirror_ckpt "$c"
    rsync -a "$NODE_OUT"/*.jsonl "$NODE_OUT"/*.json "$HOME_OUT"/ 2>/dev/null   # trainer logs
  done ) &
WATCH_PID=$!

export FORCE_TORCHRUN=1 NPROC_PER_NODE=${NPROC:-2} NNODES=1   # NPROC=1 + --gres=gpu:rtx6000:1 for smokes
# If NCCL hangs on PCIe P2P: export NCCL_P2P_DISABLE=1 (smoke: P2P was fine).
# Own process group (setsid; no fork: a background job of a non-interactive
# shell is no group leader, so $! is the group id): llamafactory-cli runs
# torchrun via subprocess.run and does not pass SIGTERM on, so killing only its
# pid left torchrun + workers training (and saving) until Slurm's SIGKILL.
# shellcheck disable=SC2086
setsid llamafactory-cli train "$CFG" dataset_dir="$DATA_DIR" output_dir="$NODE_OUT" \
  deepspeed="$SRC/sft/configs/ds_z3.json" run_name="$SFT_RUN_NAME" \
  "${STEP_ARGS[@]}" $EXTRA_ARGS &
TPID=$!
saving() {  # a checkpoint-N without trainer_state.json is being written
  local c; for c in "$NODE_OUT"/checkpoint-*; do
    [ -d "$c" ] && [ ! -f "$c/trainer_state.json" ] && return 0
  done; return 1
}
# Pre-timeout signal (15 min left): let a running save finish (<=10 min), then
# stop the whole group and exit -> resubmit. A cut save is dropped at the next
# start; a cut home copy leaves the older one. Resubmitting with -w <this node>
# resumes from the node-local checkpoint (fastest, always newest).
stop_training() {
  local t=0
  while saving && [ $t -lt 600 ]; do sleep 10; t=$((t + 10)); done
  [ $t -gt 0 ] && echo "$(date +%T) waited ${t}s for a checkpoint save"
  kill -TERM -- -"$TPID" 2>/dev/null
  for _ in $(seq 24); do kill -0 -- -"$TPID" 2>/dev/null || break; sleep 5; done
  kill -KILL -- -"$TPID" 2>/dev/null; kill "$WATCH_PID" 2>/dev/null
  echo "stopped on $(hostname); resubmit (no sbatch on compute nodes): sbatch -w $(hostname) --dependency=afterany:$SLURM_JOB_ID jobs/sft/train_sft.sbatch"
  exit 0
}
trap stop_training USR1
wait $TPID; RC=$?
while [ $RC -gt 128 ] && kill -0 $TPID 2>/dev/null; do wait $TPID; RC=$?; done
sleep 70; kill $WATCH_PID 2>/dev/null   # let the watcher handle the last checkpoint
if [ $RC -eq 0 ]; then
  # Final model (NODE_OUT root) -> evals/step-<last> (+ HF), never pruned.
  LAST=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['global_step'])" \
    "$NODE_OUT/trainer_state.json" 2>/dev/null)
  [ -n "$LAST" ] && export_ckpt "$NODE_OUT" "$LAST"
  rsync -a "$NODE_OUT"/*.jsonl "$NODE_OUT"/*.json "$HOME_OUT"/ 2>/dev/null
  touch "$HOME_OUT/TRAIN_DONE"; echo "training finished -> $HOME_OUT (final step $LAST)"
  # Full checkpoints are no longer needed once the final weights are exported.
  [ -f "$HOME_OUT/evals/step-$LAST/READY" ] && rm -rf "$HOME_OUT"/resume/checkpoint-* "$NODE_OUT"/checkpoint-*
else
  echo "train rc=$RC"
fi
exit $RC
