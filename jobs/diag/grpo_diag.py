"""AsyncGRPO diagnostic learner: same setup as jobs/e2e, plus full tracing.

Env: MODEL, VLLM_URL, PROMPTS, OUT, STEPS, N_LEARN, LR, STATE.
Writes STATE/rollouts.jsonl (full sequences, raw tool-call text) and
STATE/metrics.json. Stdout gets numbers only. Judge is fake.
"""

import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "e2e"))

from accelerate.utils import ParallelismConfig
from grpo_e2e import load_prompts, web_search
from transformers import AutoTokenizer, TrainerCallback
from trl import AsyncGRPOConfig, AsyncGRPOTrainer

_TOKENIZER: Any = None
SHOWN = ("perf/", "tools/", "completions/", "rollout/", "reward", "sample/stal")


def fake_score(completion: list[dict[str, Any]]) -> float:
    """Same formula as jobs/e2e, so only the learning rate differs."""
    text = json.dumps(completion)
    return min(len(text), 1500) / 1500 + 0.5 * ("web_search" in text)


def trace_row(
    prompt: list[dict[str, Any]],
    completion: list[dict[str, Any]],
    raw: str,
    n_tokens: int,
    score: float,
) -> dict[str, Any]:
    return {
        "t": round(time.time(), 1),
        "prompt": prompt,
        "completion": completion,
        "raw": raw,  # sampled tokens with special tokens kept
        "sampled_tokens": n_tokens,
        "tool_calls": sum(len(m.get("tool_calls") or []) for m in completion),
        "tool_results": sum(m.get("role") == "tool" for m in completion),
        "has_tool_tag": "<tool_call>" in raw,
        "score": round(score, 3),
    }


async def traced_judge(
    completions: list[Any],
    prompts: list[Any],
    completion_ids: list[list[int]],
    **_: Any,
) -> list[float]:
    """Fake API judge (1-2 s latency) that also records every rollout."""
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    await asyncio.sleep(random.uniform(1.0, 2.0))
    scores = [fake_score(c) for c in completions]
    with (Path(os.environ["STATE"]) / "rollouts.jsonl").open("a") as handle:
        for prompt, completion, ids, score in zip(
            prompts, completions, completion_ids, scores, strict=True
        ):
            raw = _TOKENIZER.decode(ids, skip_special_tokens=False)
            row = trace_row(prompt, completion, raw, len(ids), score)
            handle.write(json.dumps(row) + "\n")
    return scores


class Timing(TrainerCallback):
    """Per-step wall time and real GPU memory (without allocator cache)."""

    def __init__(self) -> None:
        self.last = time.time()

    def on_step_end(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        import torch

        now = time.time()
        gib = 1024**3
        print(
            f"E2E_STEP rank={os.environ.get('RANK', '0')} step={state.global_step} "
            f"wall_s={now - self.last:.1f} "
            f"alloc_peak_gib={torch.cuda.max_memory_allocated() / gib:.1f} "
            f"reserved_peak_gib={torch.cuda.max_memory_reserved() / gib:.1f}",
            flush=True,
        )
        self.last = now


def main() -> None:
    n_learn, steps = int(os.environ["N_LEARN"]), int(os.environ["STEPS"])
    out, state = os.environ["OUT"], Path(os.environ["STATE"])
    state.mkdir(parents=True, exist_ok=True)
    parallel = (
        ParallelismConfig(
            dp_replicate_size=1, dp_shard_size=n_learn, tp_size=1, cp_size=1
        )
        if n_learn > 1
        else None
    )
    config = AsyncGRPOConfig(
        output_dir=out,
        max_steps=steps,
        per_device_train_batch_size=8,
        num_generations=4,
        max_completion_length=256,
        max_tool_calling_iterations=2,
        vllm_server_base_url=os.environ["VLLM_URL"],
        weight_sync_steps=1,
        max_staleness=4,
        max_concurrent_rollouts=32,
        learning_rate=float(os.environ["LR"]),
        weight_decay=0.0,  # lr=0 must leave weights untouched
        bf16=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        parallelism_config=parallel,
    )
    start = time.time()
    trainer = AsyncGRPOTrainer(
        model=os.environ["MODEL"],
        reward_funcs=traced_judge,
        args=config,
        train_dataset=load_prompts(os.environ["PROMPTS"], 256),
        tools=[web_search],
        callbacks=[Timing()],
    )
    print(f"E2E_PHASE trainer_ready_s={time.time() - start:.0f}", flush=True)
    start = time.time()
    trainer.train()
    train_s = time.time() - start
    start = time.time()
    trainer.save_model(f"{out}/final")
    if int(os.environ.get("RANK", "0")) != 0:
        return
    trainer.processing_class.save_pretrained(f"{out}/final")
    print(f"E2E_PHASE train_s={train_s:.0f} save_s={time.time() - start:.0f}")
    (state / "metrics.json").write_text(json.dumps(trainer.state.log_history))
    for entry in trainer.state.log_history:
        shown = {
            k: round(v, 3)
            for k, v in entry.items()
            if k.startswith(SHOWN) and isinstance(v, int | float)
        }
        print("E2E_LOG", json.dumps(shown), flush=True)
    if trainer.state.global_step < steps:
        raise SystemExit("E2E_FAIL")
    print("E2E_OK", flush=True)


if __name__ == "__main__":
    main()
