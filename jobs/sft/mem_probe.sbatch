#!/bin/bash
# Learner memory probe via LLaMA-Factory SFT on synthetic max-length sequences:
# {4B,8B} x {full ZeRO-3, LoRA} x {8k,16k,24k}; 3 steps each; peak GPU memory.
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:2
#SBATCH -c 16
#SBATCH --mem=200G
#SBATCH -t 03:00:00
#SBATCH -J mem-probe
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
LF=$REPO/sft/llama-factory
uv venv --python 3.12 "$LOCAL/venv" >/dev/null; . "$LOCAL/venv/bin/activate"
uv pip install -e "$LF[metrics]" "transformers==5.17.0" "deepspeed>=0.17" liger-kernel || exit 1
D=$LOCAL/data; mkdir -p $D
python - "$D" <<'PY'
import json, random, sys
d = sys.argv[1]; random.seed(0)
words = ["".join(random.choices("abcdefghijklmnopqrstuvwxyz", k=random.randint(3, 9))) for _ in range(8000)]
rows = [{"conversations": [{"from": "human", "value": "Continue."},
         {"from": "gpt", "value": " ".join(random.choices(words, k=40000))}]} for _ in range(12)]
open(f"{d}/long.jsonl", "w").write("\n".join(json.dumps(r) for r in rows))
json.dump({"long": {"file_name": "long.jsonl", "formatting": "sharegpt",
  "columns": {"messages": "conversations"},
  "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt"}}},
  open(f"{d}/dataset_info.json", "w"))
PY
cd "$REPO"; SUM=$LOCAL/summary.txt
echo "model mode seq peakMiB_gpu0 peakMiB_gpu1 sec/step rc" > $SUM
for M in Qwen/Qwen3-4B-Instruct-2507 Qwen/Qwen3-8B; do
 for MODE in full lora; do
  for L in 8192 16384 24576; do
    OUT=$LOCAL/out; rm -rf $OUT; PK=$LOCAL/peak; : > $PK
    ( while sleep 2; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd' ' >> $PK; done ) & MON=$!
    if [ $MODE = full ]; then X="finetuning_type=full deepspeed=$REPO/sft/configs/ds_z3.json"
    else X="finetuning_type=lora lora_rank=64 lora_target=all"; fi
    FORCE_TORCHRUN=1 NPROC_PER_NODE=2 llamafactory-cli train sft/configs/qwen3-4b-sft.yaml \
      model_name_or_path=$M dataset=long dataset_dir=$D output_dir=$OUT $X cutoff_len=$L \
      max_steps=3 num_train_epochs=1 gradient_accumulation_steps=1 save_steps=100000 \
      report_to=none overwrite_output_dir=true logging_steps=1 plot_loss=false \
      eval_dataset=null eval_strategy='"no"' \
      > $LOCAL/run.log 2>&1
    RC=$?; kill $MON 2>/dev/null
    P0=$(awk '{print $1}' $PK | sort -n | tail -1); P1=$(awk '{print $2}' $PK | sort -n | tail -1)
    ST=$(grep -o "train_runtime[^,]*" $LOCAL/run.log | tail -1 | grep -o "[0-9.]*")
    echo "$M $MODE $L ${P0:-?} ${P1:-?} $(python3 -c "print(round(float('${ST:-0}')/3,1))") $RC" | tee -a $SUM
    [ $RC -ne 0 ] && tail -3 $LOCAL/run.log
  done
 done
done
echo "== SUMMARY"; column -t $SUM
