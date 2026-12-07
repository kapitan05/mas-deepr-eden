#!/bin/bash
# CPU-only prep (no GPU slot used): pre-download model weights to ~/hf, clone
# LLaMA-Factory, and build the decontaminated prompt pool.
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -J sft-prep
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
cd "$REPO" && uv sync --frozen || exit 1

echo "== weights -> $HF_HOME"
uv run python - <<'PY'
from huggingface_hub import snapshot_download

for repo, skip in [
    ("Qwen/Qwen3-0.6B", []),
    ("Qwen/Qwen3-4B-Instruct-2507", []),
    ("openai/gpt-oss-120b", ["original/*", "metal/*"]),
]:
    p = snapshot_download(repo, ignore_patterns=skip)
    print("ok", repo, p, flush=True)
PY

echo "== LLaMA-Factory"
LF=$REPO/sft/llama-factory
[ -d "$LF" ] || git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git "$LF"
[ -d "$HOME/mas-deepr" ] || git clone https://github.com/kapitan05/mas-deepr.git "$HOME/mas-deepr"

echo "== prompt pool"
mkdir -p "$REPO/runs/data"
uv run python -m mas_deepr_eden.data.prompt_pool --out "$REPO/runs/data/prompts.jsonl" \
  --n-drtulu 5000 --n-multihop 3000 --seed 0
wc -l "$REPO/runs/data/prompts.jsonl"; du -sh "$HF_HOME"; df -h "$HOME" | tail -1
