#!/bin/bash
# LLaMA-Factory smoke: install, toy tool-call dataset, Qwen3-0.6B, 8 steps,
# 2 GPUs ZeRO-3 + liger + sdpa + qwen3_nothink. Output on node-local disk.
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:2
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 00:45:00
#SBATCH -J sft-smoke
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
LF=$REPO/sft/llama-factory
[ -d "$LF" ] || git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git "$LF"
uv venv --python 3.12 "$LOCAL/venv" >/dev/null
. "$LOCAL/venv/bin/activate"
uv pip install -e "$LF[metrics]" "transformers==5.17.0" "deepspeed>=0.17" liger-kernel || exit 1
python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())"
D=$LOCAL/data; mkdir -p $D
python - "$D" <<'PY'
import json, sys
d = sys.argv[1]
tools = json.dumps([{"name": "wikipedia_search", "description": "Search Wikipedia.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}])
rows = []
for i in range(64):
    rows.append({"conversations": [
        {"from": "system", "value": "You are a browser agent."},
        {"from": "human", "value": f"Who wrote book number {i}?"},
        {"from": "function_call", "value": json.dumps({"name": "wikipedia_search", "arguments": {"query": f"book {i}"}})},
        {"from": "observation", "value": f"Book {i} was written by Author {i}."},
        {"from": "gpt", "value": f"FINAL ANSWER: Author {i}"}], "tools": tools})
open(f"{d}/toy.jsonl", "w").write("\n".join(json.dumps(r) for r in rows))
info = {"toy": {"file_name": "toy.jsonl", "formatting": "sharegpt",
  "columns": {"messages": "conversations", "tools": "tools"},
  "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt",
           "observation_tag": "observation", "function_tag": "function_call", "system_tag": "system"}}}
json.dump(info, open(f"{d}/dataset_info.json", "w"))
PY
cd "$REPO"
FORCE_TORCHRUN=1 NPROC_PER_NODE=2 NNODES=1 llamafactory-cli train sft/configs/qwen3-4b-sft.yaml \
  model_name_or_path=Qwen/Qwen3-0.6B dataset=toy dataset_dir=$D output_dir=$LOCAL/out \
  deepspeed=$REPO/sft/configs/ds_z3.json max_steps=8 num_train_epochs=1 cutoff_len=2048 \
  gradient_accumulation_steps=2 save_steps=1000 report_to=none overwrite_output_dir=true \
  eval_dataset=null eval_strategy='"no"'   # toy data has no val sets; quoted: bare no = YAML false
RC=$?; echo "llamafactory rc=$RC"; ls $LOCAL/out 2>/dev/null | head
exit $RC
