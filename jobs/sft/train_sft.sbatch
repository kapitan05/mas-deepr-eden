#!/bin/bash
# Full SFT with LLaMA-Factory HEAD on 2 GPUs. Auto-resumes from the last
# checkpoint in OUTPUT_DIR (overwrite_output_dir=false); chains itself when
# the 1-day limit approaches. Export first:
#   python -m mas_deepr_eden.sft.export_llamafactory --records ... --out-dir $DATA_DIR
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
LF=$REPO/sft/llama-factory
[ -d "$LF" ] || git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git "$LF"

uv venv --python 3.12 "$LOCAL/venv" >/dev/null
. "$LOCAL/venv/bin/activate"
# torch: default PyPI wheel (cu13x worked on this driver in the smoke job).
uv pip install -e "$LF[metrics]" "transformers==5.17.0" "deepspeed>=0.17" liger-kernel wandb || exit 1
python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())"

cd "$REPO"
export FORCE_TORCHRUN=1 NPROC_PER_NODE=2 NNODES=1
# If NCCL hangs on PCIe P2P: export NCCL_P2P_DISABLE=1 (smoke: P2P was fine).
llamafactory-cli train "$CFG" dataset_dir="$DATA_DIR" output_dir="$OUTPUT_DIR" \
  deepspeed="$REPO/sft/configs/ds_z3.json" &
TPID=$!
# On the pre-timeout signal: stop training (last save_steps ckpt is kept) and chain.
trap 'kill $TPID 2>/dev/null; sleep 30; echo "stopped; resubmit (no sbatch on compute nodes): sbatch --dependency=afterany:$SLURM_JOB_ID $0"; exit 0' USR1
wait $TPID; RC=$?
[ $RC -eq 0 ] && echo "training finished -> $OUTPUT_DIR" || echo "train rc=$RC"
exit $RC
