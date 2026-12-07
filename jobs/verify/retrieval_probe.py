"""S2 (keyed) vs OpenAlex on the same logged queries: status, hits, abstracts.

python retrieval_probe.py N RECORDS... -> JSON lines (no key printed)
"""

import asyncio
import json
import os
import sys
import time

import httpx

sys.path.insert(0, os.path.dirname(__file__))
from s2_replay import load_queries

S2 = "https://api.semanticscholar.org/graph/v1/paper/search"
OA = "https://api.openalex.org/works"


async def s2(client: httpx.AsyncClient, query: str, key: str) -> dict[str, object]:
    r = await client.get(
        S2,
        params={"query": query, "limit": 5, "fields": "title,abstract,year"},
        headers={"x-api-key": key} if key else {},
    )
    hits = r.json().get("data", []) if r.status_code == 200 else []
    return {
        "status": r.status_code,
        "hits": len(hits),
        "abstracts": sum(bool(h.get("abstract")) for h in hits),
    }


async def openalex(client: httpx.AsyncClient, query: str) -> dict[str, object]:
    r = await client.get(
        OA,
        params={
            "search": query,
            "per_page": 5,
            "select": "title,abstract_inverted_index,publication_year",
        },
    )
    hits = r.json().get("results", []) if r.status_code == 200 else []
    return {
        "status": r.status_code,
        "hits": len(hits),
        "abstracts": sum(bool(h.get("abstract_inverted_index")) for h in hits),
        "body": r.text[:160] if r.status_code != 200 else "",
    }


async def main() -> None:
    key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "")
    print(json.dumps({"key_set": bool(key)}))
    queries = load_queries(sys.argv[2:], int(sys.argv[1]))
    totals: dict[str, dict[str, int]] = {"s2": {}, "openalex": {}}
    hits = {"s2": [0, 0], "openalex": [0, 0]}  # hits, abstracts
    async with httpx.AsyncClient(timeout=20.0) as client:
        start = time.monotonic()
        for i, query in enumerate(queries):
            await asyncio.sleep(max(0.0, start + i * 3.0 - time.monotonic()))
            for name, call in (
                ("s2", s2(client, query, key)),
                ("openalex", openalex(client, query)),
            ):
                try:
                    res = await call
                except httpx.HTTPError as exc:
                    res = {"status": type(exc).__name__, "hits": 0, "abstracts": 0}
                code = str(res["status"])
                totals[name][code] = totals[name].get(code, 0) + 1
                hits[name][0] += int(res["hits"])  # type: ignore[call-overload]
                hits[name][1] += int(res["abstracts"])  # type: ignore[call-overload]
                if name == "openalex" and res.get("body"):
                    print(json.dumps({"openalex_error": res["body"]}))
    print(
        json.dumps({"status": totals, "hits_abstracts": hits, "queries": len(queries)})
    )


if __name__ == "__main__":
    asyncio.run(main())
