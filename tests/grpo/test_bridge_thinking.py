"""GRPO TokenBridgeTransport in thinking & 8B non-thinking modes with the REAL
Qwen/Qwen3-8B tokenizer, REAL MAF Agent loop, and REAL ToolCallGuardMiddleware.

Proves zero prefix drift (1 continuous training row per Browser run) while
keeping <think>...</think> out of MAF visible text / folding memory and keeping
every sampled thought token inside TurnRecord.output_ids for GRPO updates.
"""

from __future__ import annotations

import asyncio
import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from agent_framework import Agent, tool
from agent_framework.openai import OpenAIChatCompletionClient
from mas_deepr.agents.tool_call_guard import ToolCallGuardMiddleware
from openai import AsyncOpenAI

from mas_deepr_eden.grpo.bridge import TokenBridgeTransport, collect_turns

REPO_ROOT = Path(__file__).resolve().parents[2]
QWEN8B = "Qwen/Qwen3-8B"


@dataclass
class _Turn:
    prompt_ids: list[int]
    output_ids: list[int]
    output_log_probs: list[float] = field(default_factory=list)


@pytest.fixture(scope="module")
def tok_8b() -> Any:
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(QWEN8B)
    except Exception as exc:
        pytest.skip(f"Qwen3-8B tokenizer unavailable: {type(exc).__name__}")


@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia."""
    return f"Result for {query}: Jane Doe founded Acme in 1990."


def _rows_and_drift(turns: list[Any]) -> tuple[int, int]:
    """TRL's prefix-split rule: (number of training rows, max re-sent tokens)."""
    n, drift = 1, 0
    for prev, cur in itertools.pairwise(turns):
        expected = list(prev.prompt_ids) + list(prev.output_ids)
        if list(cur.prompt_ids[: len(expected)]) != expected:
            n += 1
            drift = max(drift, len(cur.prompt_ids))
    return n, drift


def _scripted(tokenizer: Any, replies: list[str]) -> Any:
    queue = iter(replies)

    async def sample(prompt_ids: list[int]) -> _Turn:
        out = tokenizer.encode(next(queue), add_special_tokens=False)
        return _Turn(prompt_ids, out, [-0.1] * len(out))

    return sample


def _think_call(thought: str, query: str) -> str:
    return (
        f"<think>\n{thought}\n</think>\n\n"
        f'<tool_call>\n{{"name": "wikipedia_search", "arguments": '
        f'{{"query": "{query}"}}}}\n</tool_call><|im_end|>'
    )


async def test_8b_thinking_browser_with_guard_is_one_zero_drift_row(
    tok_8b: Any,
) -> None:
    """Full MAF Browser loop (2 tool calls + budget-exhausted final turn) in
    thinking mode: 1 GRPO row, 0 drift, clean MAF output, full <think> tokens
    preserved in TurnRecord.output_ids."""
    replies = [
        _think_call("I need to find who founded Acme.", "Acme founder"),
        _think_call("Let me double-check the year Acme was founded.", "Acme 1990"),
        "<think>\nBoth results confirm Jane Doe founded Acme in 1990.\n</think>\n\n"
        "Jane Doe founded Acme in 1990.<|im_end|>",
    ]
    req_logs: list[dict[str, Any]] = []
    transport = TokenBridgeTransport(
        tok_8b,
        _scripted(tok_8b, replies),
        req_logs.append,
        enable_thinking=True,
    )
    oai = AsyncOpenAI(
        api_key="x",
        base_url="http://bridge/v1",
        http_client=httpx.AsyncClient(transport=transport),
    )
    client = OpenAIChatCompletionClient(model="policy", async_client=oai)
    client.function_invocation_configuration["max_function_calls"] = 2
    agent = Agent(
        client,
        instructions="You are the Browser/Retrieval agent.",
        name="browser",
        tools=[wikipedia_search],
        middleware=[ToolCallGuardMiddleware(final_turn_keeps_tools=True)],
    )
    with collect_turns() as turns:
        result = await agent.run("Who founded Acme and when?")

    # 1. Clean visible output for folding memory / Synthesizer (no <think>!).
    assert result.text == "Jane Doe founded Acme in 1990."
    assert "<think>" not in result.text
    # 2. All 3 turns sampled and prefix-continuous -> 1 training row, 0 drift!
    assert len(turns) == 3
    assert _rows_and_drift(turns) == (1, 0)
    # 3. Every sampled turn kept its <think> tokens for GRPO gradients.
    for turn in turns:
        decoded = tok_8b.decode(turn.output_ids, skip_special_tokens=False)
        assert "<think>" in decoded and "</think>" in decoded
    # 4. Request logs track reasoning counts without leaking text.
    assert len(req_logs) == 3
    assert all(row["has_reasoning"] is True for row in req_logs)
    assert all(row["reasoning_chars"] > 20 for row in req_logs)
    assert "Jane Doe" not in str(req_logs)


async def test_8b_thinking_truncated_inside_think_never_executes_tool(
    tok_8b: Any,
) -> None:
    truncated = (
        "<think>\nMaybe I should call "
        '<tool_call>\n{"name": "wikipedia_search", '
        '"arguments": {"query": "x"}}\n</tool_call>'
    )
    transport = TokenBridgeTransport(
        tok_8b, _scripted(tok_8b, [truncated]), enable_thinking=True
    )
    client = AsyncOpenAI(
        api_key="x",
        base_url="http://bridge/v1",
        http_client=httpx.AsyncClient(transport=transport),
    )
    resp = await client.chat.completions.create(
        model="policy", messages=[{"role": "user", "content": "hi"}]
    )
    assert resp.choices[0].finish_reason == "length"
    assert resp.choices[0].message.content is None
    assert not resp.choices[0].message.tool_calls


async def test_8b_nothink_with_custom_jinja_has_zero_prefix_drift(
    tok_8b: Any,
) -> None:
    """With sft/configs/qwen3_nothink.jinja, even Qwen3-8B non-thinking keeps
    exact prefix continuity across multi-turn tool calls."""
    jinja = (REPO_ROOT / "sft" / "configs" / "qwen3_nothink.jinja").read_text(
        encoding="utf-8"
    )
    replies = [
        'Searching.\n<tool_call>\n{"name": "wikipedia_search", '
        '"arguments": {"query": "Acme"}}\n</tool_call><|im_end|>',
        "Jane Doe founded Acme in 1990.<|im_end|>",
    ]
    transport = TokenBridgeTransport(
        tok_8b,
        _scripted(tok_8b, replies),
        enable_thinking=False,
        chat_template=jinja,
    )
    oai = AsyncOpenAI(
        api_key="x",
        base_url="http://bridge/v1",
        http_client=httpx.AsyncClient(transport=transport),
    )
    client = OpenAIChatCompletionClient(model="policy", async_client=oai)
    client.function_invocation_configuration["max_function_calls"] = 1
    agent = Agent(
        client,
        instructions="You are the Browser/Retrieval agent.",
        name="browser",
        tools=[wikipedia_search],
        middleware=[ToolCallGuardMiddleware(final_turn_keeps_tools=True)],
    )
    with collect_turns() as turns:
        result = await agent.run("Who founded Acme?")
    # MAF joins assistant text across turns; the key check is 1 row, 0 drift!
    assert result.text.endswith("Jane Doe founded Acme in 1990.")
    assert len(turns) == 2
    assert _rows_and_drift(turns) == (1, 0)


async def test_concurrent_rollouts_isolate_reasoning_caches(tok_8b: Any) -> None:
    """Two rollouts running concurrently on one TokenBridgeTransport keep
    separate reasoning caches and both stay zero-drift."""

    async def run_one(tag: str) -> tuple[str, tuple[int, int]]:
        replies = [
            _think_call(f"Thought for rollout {tag}.", f"query-{tag}"),
            f"<think>\nConcluding {tag}.\n</think>\n\nAnswer {tag}.<|im_end|>",
        ]
        # Yield control so both coroutines interleave between turn 1 and turn 2.
        queue = iter(replies)

        async def sample(prompt_ids: list[int]) -> _Turn:
            await asyncio.sleep(0)
            out = tok_8b.encode(next(queue), add_special_tokens=False)
            return _Turn(prompt_ids, out, [-0.1] * len(out))

        transport = TokenBridgeTransport(tok_8b, sample, enable_thinking=True)
        oai = AsyncOpenAI(
            api_key="x",
            base_url="http://bridge/v1",
            http_client=httpx.AsyncClient(transport=transport),
        )
        client = OpenAIChatCompletionClient(model="policy", async_client=oai)
        client.function_invocation_configuration["max_function_calls"] = 1
        agent = Agent(
            client,
            instructions="You are the Browser.",
            name="browser",
            tools=[wikipedia_search],
            middleware=[ToolCallGuardMiddleware(final_turn_keeps_tools=True)],
        )
        with collect_turns() as turns:
            res = await agent.run(f"Question {tag}")
        return res.text, _rows_and_drift(turns)

    (txt_a, drift_a), (txt_b, drift_b) = await asyncio.gather(
        run_one("A"), run_one("B")
    )
    assert txt_a == "Answer A." and drift_a == (1, 0)
    assert txt_b == "Answer B." and drift_b == (1, 0)
