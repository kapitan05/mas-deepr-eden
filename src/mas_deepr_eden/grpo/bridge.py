"""Token bridge: mas-deepr's OpenAI chat calls -> a token-in/token-out sampler.

GRPO needs, for every LLM request of a rollout, the exact prompt token ids,
the sampled token ids and their log-probs (TRL ``TurnRecord``). mas-deepr
talks OpenAI chat JSON through MAF. This module sits in between as an
``httpx`` transport for the ``AsyncOpenAI`` client mas-deepr builds:

    MAF request JSON --render (student chat template, tools)--> prompt_ids
    prompt_ids --sampler (TRL generate_one_turn: versioned vLLM)--> turn
    turn.output_ids --decode + Hermes parse--> OpenAI response JSON for MAF

So every role (Manager, Browser, Synthesizer) samples from the policy being
trained, tokens are rendered exactly as the student sees them, and tool calls
round-trip through the same ``<tool_call>`` format SFT trained on. Each turn
is appended to ``current_turns`` (a context-local list set per rollout).
No TRL import here; the TRL loop lives in ``jobs/grpo``.
"""

import json
import re
import uuid
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Protocol

import httpx


class Turn(Protocol):
    """What the sampler returns (TRL ``TurnRecord`` satisfies it)."""

    prompt_ids: list[int]
    output_ids: list[int]
    output_log_probs: list[float]


class ChatTokenizer(Protocol):
    eos_token_id: int | None

    def apply_chat_template(
        self,
        conversation: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = ...,
        add_generation_prompt: bool = ...,
        tokenize: bool = ...,
        return_dict: bool = ...,
    ) -> Any: ...

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = ...) -> str: ...


Sampler = Callable[[list[int]], Awaitable[Turn]]
RequestLog = Callable[[dict[str, Any]], None]

current_turns: ContextVar[list[Turn] | None] = ContextVar("current_turns", default=None)

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_END_TOKENS = ("<|im_end|>", "<|endoftext|>")


@contextmanager
def collect_turns() -> Iterator[list[Turn]]:
    """Collect every turn sampled inside the block (tasks spawned inside
    inherit the same list)."""
    turns: list[Turn] = []
    token = current_turns.set(turns)
    try:
        yield turns
    finally:
        current_turns.reset(token)


def _text(content: object) -> str:
    """OpenAI content may be a string or a list of ``{"type": "text"}`` parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    return str(content)


def to_template_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI request messages -> what the HF chat template expects."""
    out: list[dict[str, Any]] = []
    for message in messages:
        item: dict[str, Any] = {
            "role": message["role"],
            "content": _text(message.get("content")),
        }
        if message.get("tool_calls"):
            item["tool_calls"] = [
                {
                    "id": call.get("id", ""),
                    "type": "function",
                    "function": {
                        "name": call["function"]["name"],
                        "arguments": call["function"].get("arguments") or "{}",
                    },
                }
                for call in message["tool_calls"]
            ]
        if message.get("tool_call_id"):
            item["tool_call_id"] = message["tool_call_id"]
        out.append(item)
    return out


def render_prompt(tokenizer: ChatTokenizer, body: dict[str, Any]) -> list[int]:
    """Prompt token ids for one chat request, with its tools (if any).

    Tools are rendered even with ``tool_choice="none"`` (vLLM's default,
    unless ``--exclude-tools-when-tool-choice-none``): mas-deepr's guard
    keeps them on the budget-exhausted final turn so the system prompt, and
    with it the token prefix, stays the same.
    """
    tools = body.get("tools") or None
    ids = tokenizer.apply_chat_template(
        to_template_messages(body["messages"]),
        tools=tools,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
    )
    return list(ids)


def parse_hermes(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Split sampled text into (content, OpenAI tool_calls).

    A ``<tool_call>`` block whose body is not a JSON object with a ``name``
    stays in the content: mas-deepr's leak guard handles text-form calls, and
    the policy keeps the gradient for having produced it.
    """
    calls: list[dict[str, Any]] = []
    kept: list[str] = []
    last = 0
    for match in _TOOL_CALL_RE.finditer(text):
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("name"), str):
            continue
        arguments = payload.get("arguments", {})
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": payload["name"],
                    "arguments": arguments
                    if isinstance(arguments, str)
                    else json.dumps(arguments, ensure_ascii=False),
                },
            }
        )
        kept.append(text[last : match.start()])
        last = match.end()
    kept.append(text[last:])
    return "".join(kept).strip(), calls


def _strip_end(text: str) -> tuple[str, bool]:
    ended = False
    for token in _END_TOKENS:
        if token in text:
            text = text.split(token, 1)[0]
            ended = True
    return text, ended


def build_response(tokenizer: ChatTokenizer, model: str, turn: Turn) -> dict[str, Any]:
    """OpenAI chat.completion JSON for one sampled turn."""
    raw = tokenizer.decode(turn.output_ids, skip_special_tokens=False)
    text, ended = _strip_end(raw)
    content, calls = parse_hermes(text)
    if calls:
        finish = "tool_calls"
    elif ended:
        finish = "stop"
    else:
        finish = "length"
    message: dict[str, Any] = {"role": "assistant", "content": content or None}
    if calls:
        message["tool_calls"] = calls
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": len(turn.prompt_ids),
            "completion_tokens": len(turn.output_ids),
            "total_tokens": len(turn.prompt_ids) + len(turn.output_ids),
        },
    }


def request_record(
    body: dict[str, Any], turn: Turn, response: dict[str, Any]
) -> dict[str, Any]:
    """One per-request observability row (counts and names, no text)."""
    messages = body.get("messages") or []
    system = _text(messages[0].get("content")) if messages else ""
    offered = {
        str(t.get("function", {}).get("name", "")) for t in body.get("tools") or []
    }
    choice = response["choices"][0]
    called = [c["function"]["name"] for c in choice["message"].get("tool_calls") or []]
    from mas_deepr_eden.sft.assemble import identify_role

    identified = identify_role(system, sorted(offered))
    return {
        "role": identified[0] if identified else "unknown",
        "n_messages": len(messages),
        "tools_offered": len(offered),
        "prompt_tokens": len(turn.prompt_ids),
        "output_tokens": len(turn.output_ids),
        "finish_reason": choice["finish_reason"],
        "tool_calls": called,
        "invalid_tool_calls": [n for n in called if n not in offered],
    }


class TokenBridgeTransport(httpx.AsyncBaseTransport):
    """``httpx`` transport answering ``POST .../chat/completions`` locally."""

    def __init__(
        self,
        tokenizer: ChatTokenizer,
        sampler: Sampler,
        request_log: RequestLog | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.sampler = sampler
        self.request_log = request_log

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method != "POST" or not request.url.path.endswith(
            "/chat/completions"
        ):
            return httpx.Response(404, json={"error": "token bridge: chat only"})
        body = json.loads(await request.aread())
        if body.get("stream"):
            return httpx.Response(400, json={"error": "token bridge: no streaming"})
        prompt_ids = render_prompt(self.tokenizer, body)
        turn = await self.sampler(prompt_ids)
        turns = current_turns.get()
        if turns is not None:
            turns.append(turn)
        payload = build_response(self.tokenizer, str(body.get("model", "")), turn)
        if self.request_log is not None:
            self.request_log(request_record(body, turn, payload))
        return httpx.Response(200, json=payload)
