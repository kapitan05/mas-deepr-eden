#!/bin/bash
# Trace-health probe with a HOSTED teacher (no GPU): Gemini via its
# OpenAI-compatible endpoint. Same prompts, tools, filter and W&B tables as
# probe.sbatch, so arms compare 1:1.
#   sbatch jobs/verify/probe_api.sbatch [MODEL] [PROMPTS] [TAG]   (default gemini-2.5-flash)
# Needs GEMINI_API_KEY in ~/mas-deepr-eden/.env (chmod 600; never in logs).
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -J probe-api
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
REPO=$HOME/mas-deepr-eden
MODEL=${1:-gemini-2.5-flash}
grep -q '^GEMINI_API_KEY=.' "$REPO/.env" || { echo "GEMINI_API_KEY missing in .env"; exit 1; }
ARM=$(echo "$MODEL" | tr -c 'a-zA-Z0-9.\n' '-')
export PROMPTS=${2:-$REPO/runs/data/probe50.jsonl}
NAME=$ARM${3:+-$3}
export OUT=$REPO/runs/gen/probe-$NAME
export EXCHANGES=$OUT/exchanges.jsonl
export CFG=$REPO/jobs/verify/probe.yaml
export SFT_OUT=$REPO/runs/verify/probe-sft-$NAME
export RUN_NAME=probe-$NAME
export CONC=${CONC:-8} OBS_TRACE_SAMPLE=1.0 FILTER=${FILTER:-1}
export TEACHER=$MODEL TEACHER_FAMILY=frontier
export TEACHER_URL=https://generativelanguage.googleapis.com/v1beta/openai/
export TEACHER_KEY_ENV=GEMINI_API_KEY
# No GPU here, so a hosted judge (never the teacher). Default: another Gemini.
export JUDGE_URL=${JUDGE_URL:-https://generativelanguage.googleapis.com/v1beta/openai/}
export JUDGE_MODEL=${JUDGE_MODEL:-gemini-2.5-flash} JUDGE_KEY_ENV=${JUDGE_KEY_ENV:-GEMINI_API_KEY}
export JUDGE_PRICES=${JUDGE_PRICES:-0.30 2.50}
test -s "$PROMPTS" || { echo "missing $PROMPTS"; exit 1; }
bash "$REPO/jobs/sft/generate.sbatch"; RC=$?
# Context report on this arm (student tokenizer), next to the run.
. "$REPO/jobs/sft/_common.sh"; export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
cd "$REPO" && uv run python -m mas_deepr_eden.obs.context_report "$OUT" \
  --prompts "$PROMPTS" --out "$OUT/context_report.json" > /dev/null || echo "context report failed"
exit $RC
