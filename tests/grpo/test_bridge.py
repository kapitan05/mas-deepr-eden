"""Token bridge: OpenAI client -> render -> fake sampler -> parsed response."""

import json
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageFunctionToolCall

from mas_deepr_eden.grpo.bridge import (
    TokenBridgeTransport,
    collect_turns,
    parse_hermes,
)

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "wikipedia_search",
            "description": "Search Wikipedia.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }
]


@dataclass
class _Turn:
    prompt_ids: list[int]
    output_ids: list[int]
    output_log_probs: list[float] = field(default_factory=list)


@pytest.fixture(scope="module")
def tokenizer() -> Any:
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(MODEL)
    except Exception as exc:
        pytest.skip(f"tokenizer unavailable: {type(exc).__name__}")


def _scripted(tokenizer: Any, replies: list[str]) -> Any:
    """Sampler that 'generates' fixed texts, as the policy would tokenize them."""
    queue = iter(replies)

    async def sample(prompt_ids: list[int]) -> _Turn:
        out = tokenizer.encode(next(queue), add_special_tokens=False)
        return _Turn(prompt_ids, out, [-0.1] * len(out))

    return sample


def _client(tokenizer: Any, replies: list[str]) -> AsyncOpenAI:
    transport = TokenBridgeTransport(tokenizer, _scripted(tokenizer, replies))
    return AsyncOpenAI(
        api_key="x",
        base_url="http://bridge/v1",
        http_client=httpx.AsyncClient(transport=transport),
    )


def test_parse_hermes_calls_and_text() -> None:
    content, calls = parse_hermes(
        'Let me look.\n<tool_call>\n{"name": "f", "arguments": {"q": "x"}}\n'
        "</tool_call>"
    )
    assert content == "Let me look."
    assert [c["function"]["name"] for c in calls] == ["f"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"q": "x"}
    bad, none = parse_hermes("<tool_call>\nnot json\n</tool_call>")
    assert none == [] and "not json" in bad


async def test_tool_round_trip_keeps_one_training_sequence(tokenizer: Any) -> None:
    call = (
        '<tool_call>\n{"name": "wikipedia_search", "arguments": {"query": "X"}}'
        "\n</tool_call><|im_end|>"
    )
    client = _client(tokenizer, [call, "Jane Doe.<|im_end|>"])
    messages: list[Any] = [
        {"role": "system", "content": "You are the Browser."},
        {"role": "user", "content": "Who wrote X?"},
    ]
    with collect_turns() as turns:
        first = await client.chat.completions.create(
            model="policy",
            messages=messages,
            tools=TOOLS,  # type: ignore[arg-type]
        )
        message = first.choices[0].message
        assert first.choices[0].finish_reason == "tool_calls"
        assert message.tool_calls
        tool_call = message.tool_calls[0]
        assert isinstance(tool_call, ChatCompletionMessageFunctionToolCall)
        assert tool_call.function.name == "wikipedia_search"
        messages += [
            message.model_dump(exclude_none=True),
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": "[hits]",
            },
        ]
        second = await client.chat.completions.create(
            model="policy",
            messages=messages,
            tools=TOOLS,  # type: ignore[arg-type]
        )
    assert second.choices[0].message.content == "Jane Doe."
    assert second.choices[0].finish_reason == "stop"
    assert len(turns) == 2
    expected = tokenizer.apply_chat_template(
        messages[:2], tools=TOOLS, add_generation_prompt=True, return_dict=False
    )
    assert turns[0].prompt_ids == expected
    # The re-rendered history equals what was sampled, so TRL's builder keeps
    # both turns in ONE training row (no drift fork).
    held = turns[0].prompt_ids + turns[0].output_ids
    assert turns[1].prompt_ids[: len(held)] == held


async def test_no_end_token_is_length(tokenizer: Any) -> None:
    client = _client(tokenizer, ["cut off mid"])
    response = await client.chat.completions.create(
        model="policy", messages=[{"role": "user", "content": "hi"}]
    )
    assert response.choices[0].finish_reason == "length"


async def test_request_log_counts_roles_and_invalid_calls(tokenizer: Any) -> None:
    from mas_deepr.prompts.registry import (  # type: ignore[import-untyped, unused-ignore]
        load_prompt,
    )

    rows: list[dict[str, Any]] = []
    call = (
        '<tool_call>\n{"name": "web_search", "arguments": {"q": "x"}}'
        "\n</tool_call><|im_end|>"
    )
    transport = TokenBridgeTransport(
        tokenizer, _scripted(tokenizer, [call]), rows.append
    )
    client = AsyncOpenAI(
        api_key="x",
        base_url="http://bridge/v1",
        http_client=httpx.AsyncClient(transport=transport),
    )
    await client.chat.completions.create(
        model="policy",
        messages=[
            {"role": "system", "content": load_prompt("browser").instructions},
            {"role": "user", "content": "Who wrote X?"},
        ],
        tools=TOOLS,  # type: ignore[arg-type]
    )
    [row] = rows
    assert row["role"] == "browser"
    assert row["tools_offered"] == 1
    assert row["tool_calls"] == ["web_search"]
    assert row["invalid_tool_calls"] == ["web_search"]
    assert row["prompt_tokens"] > 50
    assert "Who wrote" not in json.dumps(row)  # counts and names only
