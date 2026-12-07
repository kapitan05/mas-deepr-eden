"""Live A/B of the Semantic Scholar fix on real logged queries.

old = mas-deepr b81fc5a behaviour: AsyncLimiter(rate*10, 10 s) bucket, one
      attempt (429 surfaces as a failure).
new = mas-deepr PR #40: burst-free limiter taken by EVERY attempt (retries
      included) + 429/5xx retry, i.e. ``semantic_scholar.search(...,
      rate_per_sec=RATE)`` exactly as the MCP server calls it.
Both use the same key, the same queries and 8 concurrent callers (the MCP
client's semaphore). Queries come from tool calls in generated records.
Usage: s2_replay.py N RECORDS.jsonl... Prints counts and timings only.
"""

import asyncio
import json
import os
import sys
import time

import httpx
from aiolimiter import AsyncLimiter
from mas_deepr.mcp_backend.providers import semantic_scholar

RATE = 0.9
CONCURRENCY = 8


def load_queries(paths: list[str], n: int) -> list[str]:
    seen: dict[str, None] = {}
    for path in paths:
        with open(path) as handle:
            for line in handle:
                for message in json.loads(line)["messages"]:
                    for call in message.get("tool_calls") or []:
                        if call["function"]["name"] != "semantic_scholar_search":
                            continue
                        try:
                            query = json.loads(call["function"]["arguments"])["query"]
                        except (json.JSONDecodeError, KeyError, TypeError):
                            continue
                        seen.setdefault(str(query), None)
                        if len(seen) >= n:
                            return list(seen)
    return list(seen)


async def old_call(query: str, key: str) -> None:
    async with httpx.AsyncClient(timeout=15.0) as client:
        response = await client.get(
            semantic_scholar._API_URL,
            params={"query": query, "limit": 5, "fields": "title,abstract,url"},
            headers={"x-api-key": key},
        )
        response.raise_for_status()


async def arm(name: str, queries: list[str], key: str) -> dict[str, object]:
    limiter = AsyncLimiter(RATE * 10, 10.0)  # old arm only
    gate = asyncio.Semaphore(CONCURRENCY)
    errors: dict[str, int] = {}
    latencies: list[float] = []

    async def one(query: str) -> None:
        async with gate:
            start = time.monotonic()
            try:
                if name == "old":
                    async with limiter:
                        await old_call(query, key)
                else:
                    await semantic_scholar.search(
                        query, max_results=5, api_key=key, rate_per_sec=RATE
                    )
            except httpx.HTTPStatusError as exc:
                code = str(exc.response.status_code)
                errors[code] = errors.get(code, 0) + 1
            except Exception as exc:
                errors[type(exc).__name__] = errors.get(type(exc).__name__, 0) + 1
            latencies.append(time.monotonic() - start)

    start = time.monotonic()
    await asyncio.gather(*(one(q) for q in queries))
    latencies.sort()
    return {
        "arm": name,
        "n": len(queries),
        "failed": sum(errors.values()),
        "fail_pct": round(100 * sum(errors.values()) / len(queries), 1),
        "errors": errors,
        "wall_s": round(time.monotonic() - start, 1),
        "p50_s": round(latencies[len(latencies) // 2], 2),
        "p90_s": round(latencies[int(len(latencies) * 0.9)], 2),
    }


async def main() -> None:
    key = os.environ["SEMANTIC_SCHOLAR_API_KEY"]
    queries = load_queries(sys.argv[2:], int(sys.argv[1]))
    print(json.dumps({"queries": len(queries)}))
    half = len(queries) // 2
    # old, new, old, new on disjoint halves: order effects show up as a
    # difference between the two rounds of the same arm.
    for round_ in range(2):
        for name in ("old", "new"):
            subset = (
                queries[:half] if (round_ == 0) == (name == "old") else queries[half:]
            )
            print(json.dumps(await arm(name, subset, key)), flush=True)
            await asyncio.sleep(30)


if __name__ == "__main__":
    asyncio.run(main())
