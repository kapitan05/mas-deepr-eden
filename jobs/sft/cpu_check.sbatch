#!/bin/bash
# CPU-only verification of the job environment (stud-1: no GPU slot used),
# before GPU jobs start: node-local venv, tests (Python + bash job harnesses),
# real MCP tool server + preflight (tools, Chromium page fetch), data status.
#   sbatch -w stud-1 jobs/sft/cpu_check.sbatch
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -J sft-cpu-check
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
. "$REPO/jobs/sft/_mas_env.sh"
PIDS=(); trap 'cleanup_pids "${PIDS[@]}"' EXIT
cd "$REPO"
PY=$UV_PROJECT_ENVIRONMENT/bin/python
RC=0
step() { echo; echo "== $* ($(date +%T))"; }

step "python tests"
"$PY" -m pytest tests/sft tests/jobs -q -p no:cacheprovider 2>&1 | tail -5
[ "${PIPESTATUS[0]}" -eq 0 ] || RC=1

step "MCP server + preflight (real tools)"
start_mcp "$LOCAL/mcp.log" || { tail -30 "$LOCAL/mcp.log"; exit 1; }
"$PY" -m mas_deepr_eden.sft.preflight --out "$REPO/logs/preflight-cpu-$SLURM_JOB_ID.jsonl" \
  mcp --url "$MCP_URL" || RC=1

step "eval set + config files"
"$PY" -m mas_deepr_eden.sft.preflight files runs/data/eval/indomain.jsonl \
  runs/data/eval/frames.jsonl runs/data/eval/research_qa.jsonl \
  sft/configs/eval_ckpt.yaml sft/configs/eval_gen.yaml || RC=1
wc -l runs/data/eval/*.jsonl

step "training data status"
"$PY" -m mas_deepr_eden.sft.data_ready --prompts runs/data/prompts_v2.jsonl \
  --gen-dir runs/gen/v2 --filtered runs/gen/v2/filtered.jsonl \
  --data-dir runs/data/sft --exclude runs/data/eval/indomain.jsonl
echo "data_ready rc=$? (0 ready, 12 generation incomplete)"

echo; echo "cpu_check rc=$RC"
exit $RC
