"""What request rate does the S2 key actually sustain?

One caller, one attempt per query (no retry), fixed spacing; rates tried
slowest first with an idle gap before each, so arms don't poison each other.
Usage: s2_rate_probe.py N_PER_RATE GAP_S RATES... -- RECORDS.jsonl...
Prints status-code counts per rate (never the key).
"""

import asyncio
import json
import os
import sys
import time

import httpx

sys.path.insert(0, os.path.dirname(__file__))
from s2_replay import load_queries

URL = "https://api.semanticscholar.org/graph/v1/paper/search"


async def probe(queries: list[str], rate: float, key: str) -> dict[str, object]:
    codes: dict[str, int] = {}
    headers_seen: set[str] = set()
    async with httpx.AsyncClient(timeout=20.0) as client:
        start = time.monotonic()
        for i, query in enumerate(queries):
            await asyncio.sleep(max(0.0, start + i / rate - time.monotonic()))
            try:
                response = await client.get(
                    URL,
                    params={"query": query, "limit": 5, "fields": "title"},
                    headers={"x-api-key": key},
                )
                code = str(response.status_code)
                headers_seen |= {
                    h for h in response.headers if "rate" in h or "retry" in h
                }
            except httpx.HTTPError as exc:
                code = type(exc).__name__
            codes[code] = codes.get(code, 0) + 1
    n = len(queries)
    return {
        "rate": rate,
        "n": n,
        "codes": codes,
        "fail_pct": round(100 * (n - codes.get("200", 0)) / n, 1),
        "rate_headers": sorted(headers_seen),
    }


async def main() -> None:
    split = sys.argv.index("--")
    n, gap = int(sys.argv[1]), float(sys.argv[2])
    rates = [float(r) for r in sys.argv[3:split]]
    key = os.environ["SEMANTIC_SCHOLAR_API_KEY"]
    queries = load_queries(sys.argv[split + 1 :], n * len(rates))
    for i, rate in enumerate(rates):
        await asyncio.sleep(gap)
        chunk = queries[i * n : (i + 1) * n]
        print(json.dumps(await probe(chunk, rate, key)), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
