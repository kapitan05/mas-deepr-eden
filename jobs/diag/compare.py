"""Does every vLLM replica hold the same weights as the trainer?

Scores the same token sequences on each replica (routed by header) and on a
reference model loaded with transformers, then compares per-token logprobs.

Env: URL, SERVED (model name on the server), REF (reference model dir or name),
TAG (base|final), STATE (dir for results), PROMPTS, REPLICAS.
Prints numbers only, no text.
"""

import json
import math
import os
import re
import urllib.request
import uuid
from itertools import islice
from pathlib import Path

N_TEXTS = 8
MAX_TOKENS = 128


def mean_max(a: list[list[float]], b: list[list[float]]) -> tuple[float, float]:
    diffs = [
        abs(x - y) for p, q in zip(a, b, strict=True) for x, y in zip(p, q, strict=True)
    ]
    if not diffs or any(math.isnan(d) for d in diffs):
        return float("nan"), float("nan")
    return sum(diffs) / len(diffs), max(diffs)


def verdict(
    server: list[list[list[float]]],
    reference: list[list[float]],
    base_noise: float,
) -> bool:
    """Every replica is as close to the reference as it was with base weights."""
    limit = max(3 * base_noise, 0.005)
    return all(mean_max(replica, reference)[0] <= limit for replica in server)


def engine_tokens(url: str) -> dict[str, float]:
    """Prompt tokens processed per engine, to prove the routing worked."""
    with urllib.request.urlopen(f"{url}/metrics", timeout=60) as response:
        text = response.read().decode()
    totals: dict[str, float] = {}
    pattern = r'^vllm:prompt_tokens_total\{[^}]*engine="(\d+)"[^}]*\} (\S+)'
    for engine, value in re.findall(pattern, text, re.M):
        totals[engine] = totals.get(engine, 0.0) + float(value)
    return totals


def server_logprobs(url: str, model: str, ids: list[int], rank: int) -> list[float]:
    body = {
        "model": model,
        "prompt": ids,
        "max_tokens": 1,
        "temperature": 0,
        "echo": True,
        "logprobs": 1,
        "cache_salt": uuid.uuid4().hex,  # never reuse cached KV
    }
    request = urllib.request.Request(
        f"{url}/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "X-data-parallel-rank": str(rank)},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        values = json.load(response)["choices"][0]["logprobs"]["token_logprobs"]
    return values[1 : len(ids)]  # first prompt token has no logprob


def reference_logprobs(ref: str, texts: list[list[int]]) -> list[list[float]]:
    import torch
    from transformers import AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(ref, dtype=torch.bfloat16)
    model = model.to(device).eval()
    out = []
    with torch.no_grad():
        for ids in texts:
            logits = model(torch.tensor([ids], device=device)).logits[0, :-1].float()
            target = torch.tensor(ids[1:], device=device).unsqueeze(1)
            out.append(logits.log_softmax(-1).gather(1, target)[:, 0].tolist())
    return out


def load_texts(ref: str, path: str) -> list[list[int]]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ref)
    with Path(path).open() as handle:
        prompts = [json.loads(line)["prompt"] for line in islice(handle, 400)]
    encoded = (tokenizer(p)["input_ids"][:MAX_TOKENS] for p in prompts)
    return list(islice((ids for ids in encoded if len(ids) >= 16), N_TEXTS))


def main() -> None:
    url, served, ref = os.environ["URL"], os.environ["SERVED"], os.environ["REF"]
    tag, state = os.environ["TAG"], Path(os.environ["STATE"])
    replicas = int(os.environ["REPLICAS"])
    texts = load_texts(ref, os.environ["PROMPTS"])
    server = []
    for rank in range(replicas):
        before = engine_tokens(url)
        server.append([server_logprobs(url, served, ids, rank) for ids in texts])
        after = engine_tokens(url)
        delta = {e: int(v - before.get(e, 0)) for e, v in after.items()}
        print(f"CMP {tag} header_rank={rank} prompt_tokens_per_engine={delta}")
    reference = reference_logprobs(ref, texts)
    for rank, values in enumerate(server):
        mean, worst = mean_max(values, reference)
        print(f"CMP {tag} replica{rank}-vs-trainer mean={mean:.5f} max={worst:.4f}")
    for rank in range(1, replicas):
        mean, worst = mean_max(server[0], server[rank])
        print(f"CMP {tag} replica0-vs-replica{rank} mean={mean:.5f} max={worst:.4f}")
    result = {"server": server, "reference": reference}
    state.mkdir(parents=True, exist_ok=True)
    (state / f"cmp-{tag}.json").write_text(json.dumps(result))
    if tag == "base":
        return
    base = json.loads((state / "cmp-base.json").read_text())
    noise = max(mean_max(r, base["reference"])[0] for r in base["server"])
    change = mean_max(reference, base["reference"])[0]
    stale = max(mean_max(r, base["reference"])[0] for r in server)
    print(
        f"CMP {tag} base_noise={noise:.5f} training_change={change:.5f} "
        f"server_distance_from_base={stale:.5f}"
    )
    ok = verdict(server, reference, noise)
    print(f"CMP {tag} {'REPLICAS_MATCH' if ok else 'REPLICAS_MISMATCH'}")


if __name__ == "__main__":
    main()
