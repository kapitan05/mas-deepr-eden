#!/bin/bash
# CPU only, ~10 min: real traces fast. Real mas-deepr pipeline + real MCP tools
# (wiki, fetch, pubmed) on 3 questions; LLM = gpt-oss-20b on W&B Inference
# (billed on WANDB_API_KEY, ~$0.01). All questions traced to Weave.
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -J trace-check
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
(cd "$REPO" && uv sync --frozen -q) || exit 1
REV=$(grep -m1 -o 'kapitan05/mas-deepr.git[^"]*#[0-9a-f]\{40\}' "$REPO/uv.lock" | sed 's/.*#//')
(cd "$HOME/mas-deepr" && git fetch -q && git checkout -q "$REV") || exit 1
echo "mas-deepr rev $REV"

MCP_PORT=$(free_port)
(cd "$HOME/mas-deepr" && uv run --project "$REPO" python scripts/run_mcp_server.py \
   --transport http --host 127.0.0.1 --port "$MCP_PORT") > "$LOCAL/mcp.log" 2>&1 &
MCP=$!; trap 'kill $MCP 2>/dev/null; rm -rf "$LOCAL"' EXIT
sleep 20; kill -0 $MCP || { echo "MCP died"; tail -20 "$LOCAL/mcp.log"; exit 1; }
export MAS_MCP_SERVER_URL="http://127.0.0.1:$MCP_PORT/mcp" MAS_MCP_TRANSPORT=http
export MAS_MCP_ENABLED_TOOLS=wikipedia_search,fetch_page,pubmed_search
export MAS_MAX_SUB_QUERIES=2 MAS_MAX_TOOL_CALLS_PER_QUERY=4

OUT=$REPO/runs/verify/trace-check-$SLURM_JOB_ID; mkdir -p "$OUT"
cd "$REPO" && uv run python - "$OUT" <<'PY' 2>&1 | grep -viE "warn|deprecat"
import asyncio, sys, time
from pathlib import Path
from mas_deepr.agents.topology import build_pipeline, run_pipeline
from mas_deepr.config import Settings
from mas_deepr.config.models import get_model
from mas_deepr.telemetry import TelemetryTracker
from mas_deepr.telemetry.tracing import init_tracing

out = Path(sys.argv[1])
print("tracing on:", init_tracing("mas-deepr-eden-traces", sample_rate=1.0))
settings = Settings()
tracker = TelemetryTracker(out / "llm_calls.jsonl", run_id="trace-check", phase="verify")
pipeline = build_pipeline(spec=get_model("gpt-oss-20b-wandb"), settings=settings, tracker=tracker)
questions = [
    # multi-hop + recent: the Manager can't answer from memory, so Browsers run
    "What is the population of the hometown of the 2023 Nobel laureate in Physics Ferenc Krausz, according to Wikipedia?",
    "Find a 2022-2024 PubMed study on GLP-1 agonists and alcohol use disorder; name its first author and journal.",
    "Which university does the first author of the 2017 paper 'Attention Is All You Need' work at or found a company with, per Wikipedia?",
]

async def main() -> None:
    for i, q in enumerate(questions):
        t = time.monotonic()
        r = await run_pipeline(pipeline, q, question_id=f"trace-check-{i}",
                               max_sub_queries=settings.max_sub_queries,
                               max_tool_calls_per_query=settings.max_tool_calls_per_query)
        print(f"q{i}: {time.monotonic()-t:.0f}s subq={len(r.sub_questions)} "
              f"answer_chars={len(r.final_answer)}")

asyncio.run(main())
import weave
weave.finish()  # flush traces before exit
print("TRACE_CHECK_DONE")
PY
echo "tool calls:"; grep -o '"tool_name": *"[a-z_]*"' "$OUT"/tool_calls.jsonl 2>/dev/null | sort | uniq -c || true
