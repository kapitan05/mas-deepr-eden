#!/bin/bash
# CPU only: check W&B + Weave work from Eden (summary upload + one trace).
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -J obs-check
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
export UV_PROJECT_ENVIRONMENT=$LOCAL/venv WANDB_PROJECT=mas-deepr-eden
cd "$REPO" && uv sync --frozen -q
uv run --frozen python -m mas_deepr_eden.obs.summarize runs/gen/ctx-test \
  --wandb-project "$WANDB_PROJECT" --name "ctx-test-2053286" --job-type generate \
  2>&1 | grep -viE "^\{|warn" | tail -8
uv run --frozen python - <<'PY' 2>&1 | grep -vi warn | tail -6
import asyncio
from mas_deepr.telemetry.tracing import init_tracing, traced
print("tracing on:", init_tracing("mas-deepr-eden-traces", sample_rate=1.0))
@traced("question", kind="agent", root=True)
async def run(question: str, question_id: str) -> str:
    return "ok"
print("traced:", asyncio.run(run("ping", question_id="obs-check")))
PY
rm -rf "$LOCAL"
