#!/bin/bash
# Full SFT with LLaMA-Factory (pinned, LF_REV) on 2 GPUs, DR-Tulu recipe
# (sft/configs/qwen3-4b-sft.yaml). Auto-resumes from the last checkpoint in
# OUTPUT_DIR (overwrite_output_dir=false); stops cleanly before the 1-day
# limit -> resubmit (or pre-submit: sbatch --dependency=afterany:<id> ...).
# Eval weights (OUTPUT_DIR/evals/step-N/READY, KEEP): the first checkpoint
# at or past each epoch in EXPORT_EPOCHS, plus the final model. They are
# evaluated after training (jobs/sft/eval_watch.sh, login node), DR-Tulu
# style: fixed test-benchmark subsets, progress only, final = last step.
#   python -m mas_deepr_eden.sft.export_llamafactory ... --out-dir $DATA_DIR
#   sbatch jobs/sft/train_sft.sbatch
# Pilot: OUTPUT_DIR=runs/sft/pilot SAVE_STEPS=20 \
#   EXTRA_ARGS="num_train_epochs=1 max_samples=9000" sbatch jobs/sft/train_sft.sbatch
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:2
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 23:50:00
#SBATCH --signal=B:USR1@600
#SBATCH -J sft-train
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
DATA_DIR=${DATA_DIR:-$REPO/runs/data/sft}
OUTPUT_DIR=${OUTPUT_DIR:-$REPO/runs/sft/qwen3-4b}
CFG=${CFG:-$REPO/sft/configs/qwen3-4b-sft.yaml}
case "$DATA_DIR" in /*) ;; *) DATA_DIR=$REPO/$DATA_DIR ;; esac
case "$OUTPUT_DIR" in /*) ;; *) OUTPUT_DIR=$REPO/$OUTPUT_DIR ;; esac
SAVE_STEPS=${SAVE_STEPS:-}        # = eval_steps; from the pilot's steps/epoch
EXTRA_ARGS=${EXTRA_ARGS:-}        # more key=value overrides for llamafactory-cli
EXPORT_EPOCHS=${EXPORT_EPOCHS:-1 3}  # + final -> 3 evaluated checkpoints (5 epochs)
LF=$REPO/sft/llama-factory
# Pinned: 885a4ca is the commit whose render + loss mask was verified (ledger P1).
LF_REV=${LF_REV:-885a4ca}
test -s "$DATA_DIR/dataset_info.json" || { echo "no dataset in $DATA_DIR (export first)"; exit 1; }
[ -d "$LF/.git" ] || git clone -q https://github.com/hiyouga/LLaMA-Factory.git "$LF" || exit 1
if ! git -C "$LF" cat-file -e "$LF_REV^{commit}" 2>/dev/null; then
  git -C "$LF" fetch -q --unshallow origin 2>/dev/null || git -C "$LF" fetch -q origin
fi
git -C "$LF" checkout -q "$LF_REV" || { echo "cannot check out LLaMA-Factory $LF_REV"; exit 1; }
echo "LLaMA-Factory $(git -C "$LF" rev-parse --short HEAD)"

uv venv --python 3.12 "$LOCAL/venv" >/dev/null
. "$LOCAL/venv/bin/activate"
# torch: default PyPI wheel (cu13x worked on this driver in the smoke job).
uv pip install -e "$LF[metrics]" "transformers==5.17.0" "deepspeed>=0.17" liger-kernel wandb || exit 1
python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())"

cd "$REPO"
mkdir -p "$OUTPUT_DIR/evals"
# -- W&B: one run per OUTPUT_DIR across chained jobs (+ metadata on first job)
export WANDB_PROJECT=${WANDB_PROJECT:-mas-deepr-eden}
PYTHONPATH=$REPO/src python -m mas_deepr_eden.sft.wandb_meta --output-dir "$OUTPUT_DIR" \
  --data-dir "$DATA_DIR" --config "$CFG" --repo "$REPO" --lf-rev "$LF_REV" \
  > "$OUTPUT_DIR/wandb.env" || { echo "wandb_meta failed"; exit 1; }
set -a; . "$OUTPUT_DIR/wandb.env"; set +a
echo "W&B run $WANDB_RUN_ID (evals: $SFT_EVAL_RUN_ID)"

# -- checkpoint export for evals: consolidated bf16 weights (ZeRO-3
# stage3_gather_16bit_weights_on_model_save) + config/tokenizer, copied once
# trainer_state.json has been still for 60 s (written after the weights).
export_ckpt() {  # export_ckpt SRC STEP
  local d=$OUTPUT_DIR/evals/step-$2
  [ -f "$d/READY" ] && return 0
  mkdir -p "$d"
  cp "$1"/*.safetensors "$d"/ 2>/dev/null || return 1
  cp "$1"/*.json "$1"/*.txt "$1"/*.jinja "$d"/ 2>/dev/null
  touch "$d/KEEP" "$d/READY"; echo "$(date +%T) exported $(basename "$1") -> evals/step-$2"
}
ckpt_epoch() { python -c "import json,sys;print(int(json.load(open(sys.argv[1]))['epoch']+1e-6))" "$1/trainer_state.json" 2>/dev/null; }
( while sleep 60; do
    for c in "$OUTPUT_DIR"/checkpoint-*; do
      [ -f "$c/trainer_state.json" ] || continue
      age=$(( $(date +%s) - $(stat -c %Y "$c/trainer_state.json") ))
      [ "$age" -ge 60 ] || continue
      ep=$(ckpt_epoch "$c"); [ -n "$ep" ] || continue
      for E in $EXPORT_EPOCHS; do   # first checkpoint at/after epoch E
        [ "$ep" -ge "$E" ] && [ ! -f "$OUTPUT_DIR/evals/epoch-$E" ] || continue
        export_ckpt "$c" "${c##*-}" && echo "${c##*-}" > "$OUTPUT_DIR/evals/epoch-$E"
      done
    done
  done ) &
WATCH_PID=$!

export FORCE_TORCHRUN=1 NPROC_PER_NODE=${NPROC:-2} NNODES=1   # NPROC=1 + --gres=gpu:rtx6000:1 for smokes
# If NCCL hangs on PCIe P2P: export NCCL_P2P_DISABLE=1 (smoke: P2P was fine).
STEP_ARGS=(); [ -n "$SAVE_STEPS" ] && STEP_ARGS=(save_steps="$SAVE_STEPS" eval_steps="$SAVE_STEPS")
# shellcheck disable=SC2086
llamafactory-cli train "$CFG" dataset_dir="$DATA_DIR" output_dir="$OUTPUT_DIR" \
  deepspeed="$REPO/sft/configs/ds_z3.json" run_name="$SFT_RUN_NAME" \
  "${STEP_ARGS[@]}" $EXTRA_ARGS &
TPID=$!
# On the pre-timeout signal: stop training (last save_steps ckpt is kept) and chain.
trap 'kill $TPID 2>/dev/null; sleep 30; kill $WATCH_PID 2>/dev/null; echo "stopped; resubmit (no sbatch on compute nodes): sbatch --dependency=afterany:$SLURM_JOB_ID $0"; exit 0' USR1
wait $TPID; RC=$?
while [ $RC -gt 128 ] && kill -0 $TPID 2>/dev/null; do wait $TPID; RC=$?; done
sleep 70; kill $WATCH_PID 2>/dev/null   # let the watcher export the last checkpoint
if [ $RC -eq 0 ]; then
  # Final model (OUTPUT_DIR root) -> evals/step-<last>, never pruned.
  LAST=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['global_step'])" \
    "$OUTPUT_DIR/trainer_state.json" 2>/dev/null)
  if [ -n "$LAST" ]; then
    export_ckpt "$OUTPUT_DIR" "$LAST"
  fi
  touch "$OUTPUT_DIR/TRAIN_DONE"; echo "training finished -> $OUTPUT_DIR (final step $LAST)"
else
  echo "train rc=$RC"
fi
exit $RC
