"""Is the S2 key honoured? Alternate keyed / unkeyed requests at 0.25 req/s.

Prints status counts per arm, distinct 429/403 bodies (truncated) and
key shape facts (length, whitespace) -- never the key itself.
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


async def main() -> None:
    key = os.environ["SEMANTIC_SCHOLAR_API_KEY"]
    print(
        json.dumps(
            {
                "key_len": len(key),
                "key_has_whitespace": key != key.strip(),
                "key_has_quotes": any(q in key for q in "\"'"),
            }
        )
    )
    queries = load_queries(sys.argv[2:], int(sys.argv[1]))
    stats: dict[str, dict[str, int]] = {"keyed": {}, "unkeyed": {}}
    bodies: dict[str, str] = {}
    async with httpx.AsyncClient(timeout=20.0) as client:
        start = time.monotonic()
        for i, query in enumerate(queries):
            await asyncio.sleep(max(0.0, start + i * 4.0 - time.monotonic()))
            arm = "keyed" if i % 2 == 0 else "unkeyed"
            headers = {"x-api-key": key} if arm == "keyed" else {}
            response = await client.get(
                URL,
                params={"query": query, "limit": 5, "fields": "title"},
                headers=headers,
            )
            code = str(response.status_code)
            stats[arm][code] = stats[arm].get(code, 0) + 1
            if code != "200":
                bodies.setdefault(f"{arm}:{code}", response.text[:160])
    print(json.dumps(stats))
    print(json.dumps(bodies))
    single = await httpx.AsyncClient(timeout=20.0).get(
        "https://api.semanticscholar.org/graph/v1/paper/CorpusId:215416146",
        params={"fields": "title"},
        headers={"x-api-key": key},
    )
    print(json.dumps({"paper_lookup_keyed": single.status_code}))


if __name__ == "__main__":
    asyncio.run(main())
