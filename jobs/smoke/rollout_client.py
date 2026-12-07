"""Node A -> vLLM on node B: concurrent chat requests, tok/s + latency + payload."""
import json
import sys
import threading
import time
import urllib.request

url, model, conc, max_tok = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
lat: list[float] = []
toks = [0]
lock = threading.Lock()


def one(i: int) -> None:
    body = json.dumps({"model": model, "max_tokens": max_tok, "temperature": 0.7,
                       "messages": [{"role": "user", "content":
                                     f"Write a long essay about topic #{i}."}]}).encode()
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(
        url + "/v1/chat/completions", body, {"Content-Type": "application/json"}),
        timeout=600))
    with lock:
        lat.append(time.time() - t)
        toks[0] += r["usage"]["completion_tokens"]


t0 = time.time()
th = [threading.Thread(target=one, args=(i,)) for i in range(conc)]
[x.start() for x in th]
[x.join() for x in th]
dt = time.time() - t0
lat.sort()
print(f"[rollout] {conc} req, {toks[0]} tok in {dt:.1f}s = {toks[0]/dt:.0f} tok/s; "
      f"p50 {lat[len(lat)//2]:.1f}s max {lat[-1]:.1f}s")
