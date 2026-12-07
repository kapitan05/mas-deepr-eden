"""Infra end-to-end test: TRL AsyncGRPO learner against a remote vLLM server.

Real: policy generation, tool-call loop, weight sync, GRPO steps, model save.
Stubbed: the search tool and the judge (API-like latency).
Env: MODEL, VLLM_URL, PROMPTS, OUT, STEPS, N_LEARN, REPLICAS.
"""

import asyncio
import json
import os
import random
import time
import urllib.request
from itertools import islice
from pathlib import Path
from typing import Any

from accelerate.utils import ParallelismConfig
from datasets import Dataset
from trl import AsyncGRPOConfig, AsyncGRPOTrainer

SYSTEM = "Call web_search once, then answer the question in a few sentences."


def web_search(query: str) -> str:
    """
    Search the web and return a short result snippet.

    Args:
        query: The search query.
    """
    time.sleep(0.5)
    return f"1. {query[:80]}: stub snippet for infrastructure testing."


async def stub_judge(completions: list[Any], **_: Any) -> list[float]:
    """Stand-in for an API judge: 1-2 s latency, score in [0, 1]."""

    async def score(completion: Any) -> float:
        await asyncio.sleep(random.uniform(1.0, 2.0))
        text = json.dumps(completion)
        return min(len(text), 1500) / 1500 + 0.5 * ("web_search" in text)

    # counts only, no content: proves the tool loop ran
    used = sum(
        any(isinstance(m, dict) and m.get("role") == "tool" for m in c)
        for c in completions
        if isinstance(c, list)
    )
    print(f"E2E_JUDGE n={len(completions)} with_tool_result={used}", flush=True)
    return list(await asyncio.gather(*(score(c) for c in completions)))


def probe(url: str, model: str) -> list[float]:
    """Top-token logprob of a fixed prompt, asked several times (all replicas)."""
    body = json.dumps(
        {
            "model": model,
            "prompt": "The capital of France is",
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": 1,
        }
    ).encode()
    values = []
    for _ in range(4 * int(os.environ["REPLICAS"])):
        request = urllib.request.Request(
            f"{url}/v1/completions", body, {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            choice = json.load(response)["choices"][0]
        values.append(choice["logprobs"]["token_logprobs"][0])
    return values


def load_prompts(path: str, n: int) -> Dataset:
    with Path(path).open() as handle:
        questions = [json.loads(line)["prompt"] for line in islice(handle, n)]
    return Dataset.from_list(
        [
            {
                "prompt": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": q},
                ]
            }
            for q in questions
        ]
    )


def main() -> None:
    model, url = os.environ["MODEL"], os.environ["VLLM_URL"]
    out, n_learn = os.environ["OUT"], int(os.environ["N_LEARN"])
    rank = int(os.environ.get("RANK", "0"))
    parallel = (
        ParallelismConfig(
            dp_replicate_size=1, dp_shard_size=n_learn, tp_size=1, cp_size=1
        )
        if n_learn > 1
        else None
    )
    config = AsyncGRPOConfig(
        output_dir=out,
        max_steps=int(os.environ["STEPS"]),
        per_device_train_batch_size=8,
        num_generations=4,
        max_completion_length=256,
        max_tool_calling_iterations=2,
        vllm_server_base_url=url,
        weight_sync_steps=1,
        max_staleness=4,
        max_concurrent_rollouts=32,
        learning_rate=1e-4,  # large on purpose: weight sync must be visible
        bf16=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        parallelism_config=parallel,
    )
    before = probe(url, model) if rank == 0 else []
    start = time.time()
    trainer = AsyncGRPOTrainer(
        model=model,
        reward_funcs=stub_judge,
        args=config,
        train_dataset=load_prompts(os.environ["PROMPTS"], 256),
        tools=[web_search],
    )
    print(f"E2E rank{rank} trainer ready {time.time() - start:.0f}s", flush=True)
    start = time.time()
    trainer.train()
    train_s = time.time() - start
    trainer.save_model(f"{out}/final")
    if rank != 0:
        return
    for entry in trainer.state.log_history:
        print("E2E_LOG", json.dumps(entry), flush=True)
    after = probe(url, model)
    changed = all(abs(a - before[0]) > 1e-6 for a in after)
    print(f"E2E probe before={before[:4]} after={after}", flush=True)
    print(
        f"E2E steps={trainer.state.global_step} train_s={train_s:.0f} "
        f"weights_changed_on_server={changed}",
        flush=True,
    )
    if trainer.state.global_step < config.max_steps or not changed:
        raise SystemExit("E2E_FAIL")
    print("E2E_OK", flush=True)


if __name__ == "__main__":
    main()
