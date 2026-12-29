"""Token bridge: mas-deepr's OpenAI chat calls -> a token-in/token-out sampler.

GRPO needs, for every LLM request of a rollout, the exact prompt token ids,
the sampled token ids and their log-probs (TRL ``TurnRecord``). mas-deepr
talks OpenAI chat JSON through MAF. This module sits in between as an
``httpx`` transport for the ``AsyncOpenAI`` client mas-deepr builds:

    MAF request JSON --render (student chat template, tools)--> prompt_ids
    prompt_ids --sampler (TRL generate_one_turn: versioned vLLM)--> turn
    turn.output_ids --decode + Hermes parse--> OpenAI response JSON for MAF

So every role (Manager, Browser, Synthesizer) samples from the policy being
trained, tokens are rendered with the student chat template, and tool calls
round-trip through the same ``<tool_call>`` format SFT trained on. Each turn
is appended to ``current_turns`` (a context-local list set per rollout).
Exact token prefix continuity holds for canonical Qwen3 template formatting
(spaced JSON keys/separators, non-empty ``<think>`` blocks, single newline
before ``<tool_call>``); deviations such as compact JSON arguments, empty
``<think></think>``, or blank lines before a tool call may break prefix
merging across turns, which is harmless when training per turn (each
``Turn`` carries its own exact ``prompt_ids``, ``output_ids``, and
``output_log_probs``). No TRL import here; the TRL loop lives in ``jobs/grpo``.
"""

import json
import re
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from mas_deepr_eden.sft.grounding import canonical_url, urls_in
from mas_deepr_eden.thinking import split_thinking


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
        **kwargs: Any,
    ) -> Any: ...

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = ...) -> str: ...


Sampler = Callable[[list[int]], Awaitable[Turn]]
RequestLog = Callable[[dict[str, Any]], None]

current_turns: ContextVar[list[Turn] | None] = ContextVar("current_turns", default=None)
# Per-rollout tool_call_id -> reasoning_content map: MAF strips
# reasoning_content when echoing assistant turns back on subsequent tool rounds,
# so re-attaching it keeps multi-turn thinking prompts prefix-extending.
current_reasoning: ContextVar[dict[str, str] | None] = ContextVar(
    "current_reasoning", default=None
)
current_records: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "current_records", default=None
)
current_shown_urls: ContextVar[set[str] | None] = ContextVar(
    "current_shown_urls", default=None
)

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_RAW_LEAK_RE = re.compile(r"<tool_call>|<\|call\|>|to=functions\.", re.IGNORECASE)
_END_TOKENS = ("<|im_end|>", "<|endoftext|>")


@dataclass
class CollectedTrace:
    """All turns, per-request metadata, and shown URLs from one rollout."""

    turns: list[Turn] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)
    shown_urls: set[str] = field(default_factory=set)


@contextmanager
def collect_turns() -> Iterator[list[Turn]]:
    """Collect every turn sampled inside the block (tasks spawned inside
    inherit the same list and per-rollout reasoning cache)."""
    turns: list[Turn] = []
    reasoning: dict[str, str] = {}
    turns_token = current_turns.set(turns)
    reasoning_token = current_reasoning.set(reasoning)
    try:
        yield turns
    finally:
        current_turns.reset(turns_token)
        current_reasoning.reset(reasoning_token)


@contextmanager
def collect_rollout_trace() -> Iterator[CollectedTrace]:
    """Collect turns + per-turn role/leak records + shown URLs for one rollout."""
    trace = CollectedTrace()
    reasoning: dict[str, str] = {}
    t_turns = current_turns.set(trace.turns)
    t_reason = current_reasoning.set(reasoning)
    t_recs = current_records.set(trace.records)
    t_urls = current_shown_urls.set(trace.shown_urls)
    try:
        yield trace
    finally:
        current_turns.reset(t_turns)
        current_reasoning.reset(t_reason)
        current_records.reset(t_recs)
        current_shown_urls.reset(t_urls)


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


def to_template_messages(
    messages: Sequence[dict[str, Any]],
    *,
    reasoning_cache: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """OpenAI request messages -> what the HF chat template expects.

    If ``reasoning_cache`` is supplied, re-attaches cached ``reasoning_content``
    to historical assistant tool-call turns whose client (MAF) omitted it.
    """
    out: list[dict[str, Any]] = []
    for message in messages:
        item: dict[str, Any] = {
            "role": message["role"],
            "content": _text(message.get("content")),
        }
        rc = message.get("reasoning_content")
        if isinstance(rc, str) and rc:
            item["reasoning_content"] = rc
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
            if (
                "reasoning_content" not in item
                and message["role"] == "assistant"
                and reasoning_cache is not None
            ):
                for call in message["tool_calls"]:
                    cached = reasoning_cache.get(str(call.get("id", "")))
                    if cached:
                        item["reasoning_content"] = cached
                        break
        if message.get("tool_call_id"):
            item["tool_call_id"] = message["tool_call_id"]
        out.append(item)
    return out


def render_prompt(
    tokenizer: ChatTokenizer,
    body: dict[str, Any],
    *,
    enable_thinking: bool = False,
    chat_template: str | None = None,
    reasoning_cache: Mapping[str, str] | None = None,
) -> list[int]:
    """Prompt token ids for one chat request, with its tools (if any).

    Tools are rendered even with ``tool_choice="none"`` (vLLM's default,
    unless ``--exclude-tools-when-tool-choice-none``): mas-deepr's guard
    keeps them on the budget-exhausted final turn so the system prompt, and
    with it the token prefix, stays the same.
    """
    tools = body.get("tools") or None
    tpl_kwargs: dict[str, Any] = {}
    if chat_template is not None:
        tpl_kwargs["chat_template"] = chat_template
    else:
        tpl_kwargs["enable_thinking"] = enable_thinking
    ids = tokenizer.apply_chat_template(
        to_template_messages(body["messages"], reasoning_cache=reasoning_cache),
        tools=tools,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        **tpl_kwargs,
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


def build_response(
    tokenizer: ChatTokenizer,
    model: str,
    turn: Turn,
    *,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """OpenAI chat.completion JSON for one sampled turn.

    When ``enable_thinking=True``, leading ``<think>...</think>`` is extracted
    into ``message.reasoning_content`` and stripped from ``message.content`` so
    MAF parsers, folding memory, and ``FINAL ANSWER:`` extraction see clean
    visible text while ``turn.output_ids`` keeps every sampled thought token
    for GRPO training.
    """
    raw = tokenizer.decode(turn.output_ids, skip_special_tokens=False)
    text, ended = _strip_end(raw)
    reasoning: str | None = None
    visible = text
    if enable_thinking:
        reasoning, visible = split_thinking(text)
    content, calls = parse_hermes(visible)
    if calls:
        finish = "tool_calls"
    elif ended:
        finish = "stop"
    else:
        finish = "length"
    message: dict[str, Any] = {"role": "assistant", "content": content or None}
    if reasoning:
        message["reasoning_content"] = reasoning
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
    msg = choice["message"]
    called = [c["function"]["name"] for c in msg.get("tool_calls") or []]
    rc = msg.get("reasoning_content") or ""
    visible = str(msg.get("content") or "")
    raw_leak = bool(_RAW_LEAK_RE.search(visible))
    tool_choice = body.get("tool_choice")
    no_tools_allowed = (not offered) or tool_choice == "none"
    from mas_deepr_eden.sft.assemble import identify_role

    identified = identify_role(system, sorted(offered))
    role = identified[0] if identified else "unknown"
    final_turn_leak = bool(
        role == "browser" and no_tools_allowed and (called or raw_leak)
    )
    return {
        "role": role,
        "n_messages": len(messages),
        "tools_offered": len(offered),
        "prompt_tokens": len(turn.prompt_ids),
        "output_tokens": len(turn.output_ids),
        "finish_reason": choice["finish_reason"],
        "tool_calls": called,
        "invalid_tool_calls": [n for n in called if n not in offered],
        "has_reasoning": bool(rc),
        "reasoning_chars": len(rc),
        "raw_tool_call_leak": raw_leak,
        "final_turn_leak": final_turn_leak,
    }


_TOOL_FAILURE_PREFIXES = ("[fetch_failed:", "[mcp_call_failed:")


def _is_failed_tool_result(text: str) -> bool:
    stripped = text.strip()
    return not stripped or stripped.startswith(_TOOL_FAILURE_PREFIXES)


def _collect_shown_urls(body: dict[str, Any], target: set[str]) -> None:
    """Record URLs present in successful tool results and successful fetches.

    Never scans ``user`` messages (which carry folded Browser summaries to
    Synthesizer, where an invented URL would otherwise appear grounded) or
    unverified ``fetch_page`` call arguments before a successful tool reply.
    """
    fetch_urls_by_call_id: dict[str, str] = {}
    messages = body.get("messages") or []
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            call_id = call.get("id")
            fn = call.get("function") or {}
            if not call_id or fn.get("name") != "fetch_page":
                continue
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                except json.JSONDecodeError:
                    continue
            elif isinstance(raw_args, dict):
                parsed = raw_args
            else:
                continue
            if isinstance(parsed, dict) and parsed.get("url"):
                u = canonical_url(str(parsed["url"]))
                if u:
                    fetch_urls_by_call_id[str(call_id)] = u

    for message in messages:
        if message.get("role") != "tool":
            continue
        content = _text(message.get("content"))
        if _is_failed_tool_result(content):
            continue
        target.update(urls_in(content))
        call_id = message.get("tool_call_id")
        if call_id and str(call_id) in fetch_urls_by_call_id:
            target.add(fetch_urls_by_call_id[str(call_id)])


class TokenBridgeTransport(httpx.AsyncBaseTransport):
    """``httpx`` transport answering ``POST .../chat/completions`` locally."""

    def __init__(
        self,
        tokenizer: ChatTokenizer,
        sampler: Sampler,
        request_log: RequestLog | None = None,
        *,
        enable_thinking: bool = False,
        chat_template: str | None = None,
        max_fallback_reasoning: int = 10_000,
    ) -> None:
        self.tokenizer = tokenizer
        self.sampler = sampler
        self.request_log = request_log
        self.enable_thinking = enable_thinking
        self.chat_template = chat_template
        self._fallback_reasoning: OrderedDict[str, str] = OrderedDict()
        self._max_fallback_reasoning = max_fallback_reasoning

    def _reasoning_cache(self) -> dict[str, str] | OrderedDict[str, str] | None:
        if not self.enable_thinking:
            return None
        scoped = current_reasoning.get()
        return scoped if scoped is not None else self._fallback_reasoning

    def _remember_reasoning(self, payload: dict[str, Any]) -> None:
        cache = self._reasoning_cache()
        if cache is None:
            return
        message = payload["choices"][0]["message"]
        rc = message.get("reasoning_content")
        if not isinstance(rc, str) or not rc:
            return
        for call in message.get("tool_calls") or []:
            call_id = call.get("id")
            if isinstance(call_id, str) and call_id:
                cache[call_id] = rc
                if isinstance(cache, OrderedDict):
                    cache.move_to_end(call_id)
                    while len(cache) > self._max_fallback_reasoning:
                        cache.popitem(last=False)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method != "POST" or not request.url.path.endswith(
            "/chat/completions"
        ):
            return httpx.Response(404, json={"error": "token bridge: chat only"})
        body = json.loads(await request.aread())
        if body.get("stream"):
            return httpx.Response(400, json={"error": "token bridge: no streaming"})
        prompt_ids = render_prompt(
            self.tokenizer,
            body,
            enable_thinking=self.enable_thinking,
            chat_template=self.chat_template,
            reasoning_cache=self._reasoning_cache(),
        )
        turn = await self.sampler(prompt_ids)
        turns = current_turns.get()
        if turns is not None:
            turns.append(turn)
        shown = current_shown_urls.get()
        if shown is not None:
            _collect_shown_urls(body, shown)
        payload = build_response(
            self.tokenizer,
            str(body.get("model", "")),
            turn,
            enable_thinking=self.enable_thinking,
        )
        self._remember_reasoning(payload)
        recs = current_records.get()
        if self.request_log is not None or recs is not None:
            rec = request_record(body, turn, payload)
            if recs is not None:
                recs.append(rec)
            if self.request_log is not None:
                self.request_log(rec)
        return httpx.Response(200, json=payload)
