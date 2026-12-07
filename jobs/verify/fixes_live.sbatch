#!/bin/bash
# CPU only, ~10 min: live check of mas-deepr PR #44 on the real pipeline.
#  - guard final turn (tools kept, nudge in tool result): budget 2 calls per
#    sub-question forces it; counts final_turns / leaks / no-tools retries
#  - semantic_scholar_search -> OpenAlex fallback in the real MCP server
#  - run_python off: Synthesizer prompt has no run_python hint
# LLM = gpt-oss-20b on W&B Inference (WANDB_API_KEY, ~$0.02). Traced to Weave.
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:40:00
#SBATCH -J fixes-live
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
MCP=$!; trap 'kill $MCP 2>/dev/null; cp "$LOCAL/mcp.log" "$OUT/mcp.log" 2>/dev/null; rm -rf "$LOCAL"' EXIT
sleep 20; kill -0 $MCP || { echo "MCP died"; tail -20 "$LOCAL/mcp.log"; exit 1; }
export MAS_MCP_SERVER_URL="http://127.0.0.1:$MCP_PORT/mcp" MAS_MCP_TRANSPORT=http
export MAS_MCP_ENABLED_TOOLS=wikipedia_search,fetch_page,semantic_scholar_search,pubmed_search
export MAS_MAX_SUB_QUERIES=2 MAS_MAX_TOOL_CALLS_PER_QUERY=2

OUT=$REPO/runs/verify/fixes-live-$SLURM_JOB_ID; mkdir -p "$OUT"
cd "$REPO" && uv run python - "$OUT" <<'PY' 2>&1 | grep -viE "warn|deprecat|getattr"
import asyncio, json, sys, time
from pathlib import Path
from mas_deepr.agents.topology import build_pipeline, run_pipeline
from mas_deepr.config import Settings
from mas_deepr.config.models import get_model
from mas_deepr.telemetry import TelemetryTracker
from mas_deepr.telemetry.tracing import init_tracing

out = Path(sys.argv[1])
init_tracing("mas-deepr-eden-traces", sample_rate=1.0)
settings = Settings()
spec = get_model("gpt-oss-20b-wandb").model_copy(update={"supports_code_exec": False})
tracker = TelemetryTracker(out / "llm_calls.jsonl", run_id="fixes-live", phase="verify")
pipeline = build_pipeline(spec=spec, settings=settings, tracker=tracker)
synth = pipeline.synthesizer.default_options
print("synth run_python tool:", any(t.name == "run_python" for t in synth.get("tools") or []),
      "| prompt mentions run_python:", "run_python" in (synth.get("instructions") or ""))
questions = [
    "Find two 2020-2024 papers on retrieval-augmented generation for question answering; give titles and venues.",
    "What did recent papers (2021-2024) find about the effect of chain-of-thought prompting on small language models?",
    "Find a 2022-2024 PubMed study on GLP-1 agonists and alcohol use disorder; name its first author and journal.",
    "What is the population of the hometown of the 2023 Nobel laureate in Physics Ferenc Krausz, according to Wikipedia?",
    "Which papers introduced the Mamba state-space model and FlashAttention, and in which years?",
    "Name a 2023 paper that evaluates LLM agents on web browsing tasks and its main benchmark.",
]
totals = {}

async def main() -> None:
    for i, q in enumerate(questions):
        t = time.monotonic()
        r = await run_pipeline(pipeline, q, question_id=f"fixes-live-{i}",
                               max_sub_queries=settings.max_sub_queries,
                               max_tool_calls_per_query=settings.max_tool_calls_per_query)
        g = r.tool_guard_stats.as_dict() if r.tool_guard_stats else {}
        for k, v in g.items():
            totals[k] = totals.get(k, 0) + v
        print(f"q{i}: {time.monotonic()-t:.0f}s subq={len(r.sub_questions)} guard={g} "
              f"answer_chars={len(r.final_answer)} tool_text_in_answer={'<tool_call>' in r.final_answer}")

asyncio.run(main())
print("GUARD_TOTALS", json.dumps(totals))
import weave
weave.finish()
PY
echo "== tools (calls / errors)"
python3 - "$OUT/tool_calls.jsonl" <<'PY'
import json, sys, collections
calls, errs = collections.Counter(), collections.Counter()
for line in open(sys.argv[1]):
    r = json.loads(line); calls[r["tool_name"]] += 1; errs[r["tool_name"]] += bool(r.get("error"))
for k in calls: print(f"{k}: {calls[k]} calls, {errs[k]} errors")
PY
echo "== paper search on 20 logged queries (S2 x2 attempts -> OpenAlex)"
uv run python - <<'PY' 2>&1 | grep -viE "warn|deprecat"
import asyncio, json, logging, sys
sys.path.insert(0, "jobs/verify")
from s2_replay import load_queries
import glob
from mas_deepr.config import Settings
from mas_deepr.mcp_backend.providers import semantic_scholar

served = {"s2": 0, "openalex": 0, "failed": 0}
class Count(logging.Handler):
    def emit(self, record):
        if "served by openalex" in record.getMessage():
            served["openalex"] += 1
logging.getLogger("mas_deepr.mcp_backend.providers.semantic_scholar").addHandler(Count())
s = Settings()
queries = load_queries(sorted(glob.glob("runs/gen/v1/records-0000*.jsonl")), 20)

async def main() -> None:
    hits = 0
    for q in queries:
        before = served["openalex"]
        try:
            r = await semantic_scholar.search_with_fallback(
                q, max_results=5, api_key=s.semantic_scholar_api_key or None,
                rate_per_sec=s.semantic_scholar_rate_per_sec,
                attempts=s.semantic_scholar_attempts, fallback=s.semantic_scholar_fallback)
            hits += len(r)
            if served["openalex"] == before:
                served["s2"] += 1
        except Exception:
            served["failed"] += 1
    print("PAPER_SEARCH", json.dumps({**served, "queries": len(queries), "hits": hits}))

asyncio.run(main())
PY
echo "== S2 served by OpenAlex: $(grep -c 'served by openalex' "$LOCAL/mcp.log")," \
  "S2 ok: $(grep -c 'semantic_scholar_search query=' "$LOCAL/mcp.log"), openalex hits logs: $(grep -c 'openalex_search query=' "$LOCAL/mcp.log")"
echo FIXES_LIVE_DONE
