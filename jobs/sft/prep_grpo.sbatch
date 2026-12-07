#!/bin/bash
# CPU-only: download Qwen3-8B; check TRL + vLLM 0.34 + torch install together.
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -J grpo-prep
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
echo "== (Qwen3-8B already downloaded)"
echo "== TRL + vLLM $VLLM_SPEC resolve/import"
uv venv --python 3.12 "$LOCAL/trl" >/dev/null; . "$LOCAL/trl/bin/activate"
uv pip install "$VLLM_SPEC" "$VLLM_EXTRA" trl peft deepspeed liger-kernel mergekit 2>&1 | tail -15
echo "rc_install=${PIPESTATUS[0]}"
uv pip list 2>/dev/null | grep -iE "^(torch|vllm|trl|transformers|peft|deepspeed|accelerate|liger|ray) "
python - <<'PY'
import importlib
for m in ["torch", "vllm", "trl", "peft", "deepspeed", "transformers"]:
    try:
        mod = importlib.import_module(m); print("ok", m, getattr(mod, "__version__", ""))
    except Exception as e:
        print("FAIL", m, type(e).__name__, str(e)[:200])
try:
    from trl import GRPOConfig, GRPOTrainer
    c = GRPOConfig(output_dir="/tmp/x", use_vllm=True, vllm_mode="server")
    print("ok GRPOConfig server mode")
except Exception as e:
    print("FAIL GRPO", type(e).__name__, str(e)[:300])
PY
echo "== TRL vllm-serve entrypoint"; trl vllm-serve --help 2>&1 | head -25
