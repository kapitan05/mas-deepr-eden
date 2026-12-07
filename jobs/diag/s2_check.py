"""Is the Semantic Scholar key accepted? Prints status codes and latency only."""

import os
import time
import urllib.error
import urllib.parse
import urllib.request

URL = "https://api.semanticscholar.org/graph/v1/paper/search?"


def call(key: str | None) -> tuple[int, float]:
    query = urllib.parse.urlencode({"query": "language models", "limit": 1})
    headers = {"x-api-key": key} if key else {}
    start = time.time()
    try:
        request = urllib.request.Request(URL + query, headers=headers)
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, time.time() - start
    except urllib.error.HTTPError as error:
        return error.code, time.time() - start


def main() -> None:
    key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "").strip()
    print(f"key set: {bool(key)}")
    for label, value in (("with key", key), ("without key", "")):
        if label == "with key" and not key:
            continue
        for i in range(5):
            status, seconds = call(value or None)
            print(f"{label} #{i + 1}: HTTP {status} {seconds:.1f}s")
            time.sleep(1.5)  # provider limit with a key is 1 request/s


if __name__ == "__main__":
    main()
