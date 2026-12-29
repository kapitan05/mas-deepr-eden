"""Wire-level capture of mas-deepr's chat/completions calls.

mas-deepr only keeps question + answer (``TrajectoryLogger``); for SFT we
need every request exactly as the teacher saw it. Rather than patching
mas-deepr, ``ExchangeRecorder`` swaps the ``httpx`` client underneath the
``AsyncOpenAI`` that ``mas_deepr.llm.factory._build_async_client`` builds:

    MAF ``OpenAIChatCompletionClient(async_client=...)`` keeps that exact
    object as ``self.client`` and calls
    ``client.chat.completions.create(stream=False, ...)`` on it, so httpx
    event hooks on its transport client see every call.

The request hook stamps time, ``seq`` and the ``current_question_id``
ContextVar (hooks run in the calling task, so concurrent questions don't
collide); the response hook reads the JSON body and writes one
``schema.Exchange``. Streaming calls are skipped (mas-deepr doesn't stream).

Message contents are never logged -- only counts and latency.

Gemini 3.x (OpenAI-compatible endpoint) returns a ``thought_signature`` per
function call in ``tool_calls[i].extra_content.google`` and rejects the next
request (400 "Function call is missing a thought_signature") unless it is
sent back. MAF drops unknown fields, so the transport keeps them in a
``ThoughtSignatureCache`` keyed by tool-call id and re-attaches them on
requests to Google hosts only. A call with no cached signature gets Google's
documented bypass value on the first call of that turn. Signatures never
reach SFT records (the wire models ignore ``extra_content``).
"""

import contextlib
import copy
import functools
import itertools
import json
import logging
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import TracebackType
from typing import Any, NamedTuple, Protocol, Self

import httpx
import yaml
from mas_deepr.config import (  # type: ignore[import-untyped, unused-ignore]
    Settings,
)
from mas_deepr.llm import (  # type: ignore[import-untyped, unused-ignore]
    factory,
)
from mas_deepr.tools.tool_telemetry import (  # type: ignore[import-untyped, unused-ignore]
    current_question_id,
)
from openai import AsyncOpenAI, DefaultAsyncHttpxClient
from pydantic import BaseModel, Field, ValidationError

from mas_deepr_eden.sft.schema import ChatMessage, Exchange, ToolCall, ToolSpec
from mas_deepr_eden.thinking import normalize_reasoning, split_thinking

logger = logging.getLogger(__name__)

_CHAT_PATH_SUFFIX = "/chat/completions"
REASON_PROMPTS_PATH = (
    Path(__file__).resolve().parents[1] / "prompts" / "call_reason.yaml"
)
_EXT_T0 = "sft_recorder_t0"
_EXT_QID = "sft_recorder_question_id"
_EXT_SEQ = "sft_recorder_seq"
_EXT_CLEAN_BODY = "sft_recorder_clean_body"
_UNTRUSTED_ROLES = frozenset({"tool", "user"})
_GOOGLE_HOST_SUFFIX = "googleapis.com"
# Documented by Google for histories whose signatures are unavailable.
SKIP_SIGNATURE = "skip_thought_signature_validator"
_QWEN_TAG_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("<tool_call>", "< tool_call >"),
    ("</tool_call>", "< /tool_call >"),
    ("<tool_response>", "< tool_response >"),
    ("</tool_response>", "< /tool_response >"),
    ("<think>", "< think >"),
    ("</think>", "< /think >"),
)


class WireMessage(BaseModel):
    """A chat message as it appears on the wire (request or response)."""

    role: str
    content: str | list[dict[str, object]] | None = None
    reasoning_content: str | None = None
    reasoning: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None


class _WireRequest(BaseModel):
    model: str = ""
    messages: list[WireMessage]
    tools: list[ToolSpec] = Field(default_factory=list)
    stream: bool = False


class _WireChoice(BaseModel):
    message: WireMessage
    finish_reason: str | None = None


class _WireUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0


class _WireResponse(BaseModel):
    model: str = ""
    choices: list[_WireChoice]
    usage: _WireUsage | None = None


def normalize_message(
    message: WireMessage, *, keep_reasoning: bool = False
) -> ChatMessage:
    """Wire message -> ``ChatMessage``.

    Flattens text content parts to one string, maps ``developer`` to
    ``system``, and drops empty ``tool_calls`` lists. With
    ``keep_reasoning=False`` (default), drops ``reasoning_content`` /
    ``reasoning``. With ``keep_reasoning=True``, preserves ``reasoning_content``
    (or ``reasoning``, or leading ``<think>...</think>`` in ``content``) while
    keeping ``content`` clean of ``<think>`` markup.
    """
    role = "system" if message.role == "developer" else message.role
    content: str | None
    if isinstance(message.content, list):
        parts: list[str] = []
        for part in message.content:
            text = part.get("text")
            if part.get("type") != "text" or not isinstance(text, str):
                raise ValueError(f"unsupported content part type {part.get('type')!r}")
            parts.append(text)
        content = "".join(parts)
    else:
        content = message.content
    reasoning_content: str | None = None
    if keep_reasoning and role == "assistant":
        raw_rc = (
            message.reasoning_content
            if message.reasoning_content is not None
            else message.reasoning
        )
        if raw_rc is None and isinstance(content, str):
            raw_rc, content = split_thinking(content)
        reasoning_content = normalize_reasoning(raw_rc)
    if content and message.tool_calls:
        # The server keeps the newline before <tool_call>; the chat template
        # adds its own.
        content = content.rstrip()
    if message.tool_calls and content == "":
        content = None
    return ChatMessage.model_validate(
        {
            "role": role,
            "content": content,
            "reasoning_content": reasoning_content,
            "tool_calls": message.tool_calls or None,
            "tool_call_id": message.tool_call_id,
        }
    )


def neutralize_special_tokens(text: str) -> str:
    """Escape chat/tool template tags inside untrusted message text.

    Rewrites ``<|...>`` Harmony tokens (which crash gpt-oss's renderer) and
    Qwen structural tags (``<tool_call>``, ``</tool_call>``,
    ``<tool_response>``, ``</tool_response>``, ``<think>``, ``</think>``)
    so scraped pages cannot inject fake template structure into SFT/GRPO.
    """
    out = text.replace("<|", "< |").replace("|>", "| >")
    for raw_tag, safe_tag in _QWEN_TAG_REPLACEMENTS:
        out = out.replace(raw_tag, safe_tag)
    return out


def _sanitize_content(content: object) -> tuple[object, bool]:
    if isinstance(content, str):
        new = neutralize_special_tokens(content)
        return new, new != content
    if isinstance(content, list):
        changed = False
        out: list[object] = []
        for part in content:
            if (
                isinstance(part, dict)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
            ):
                clean_text = neutralize_special_tokens(part["text"])
                if clean_text != part["text"]:
                    changed = True
                    part = {**part, "text": clean_text}
            out.append(part)
        return out, changed
    return content, False


def sanitize_chat_body(raw: bytes) -> bytes:
    """Neutralize template tags only inside untrusted ``tool``/``user`` contents.

    Never mutates ``system``, ``assistant``, ``tools``, or top-level request
    fields so prompt matching and JSON schemas stay byte-identical.
    """
    try:
        data = json.loads(raw)
    except ValueError:
        return raw
    if not isinstance(data, dict):
        return raw
    messages = data.get("messages")
    if not isinstance(messages, list):
        return raw
    changed = False
    new_messages: list[object] = []
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") in _UNTRUSTED_ROLES:
            new_content, msg_changed = _sanitize_content(msg.get("content"))
            if msg_changed:
                changed = True
                msg = {**msg, "content": new_content}
        new_messages.append(msg)
    if not changed:
        return raw
    clean_data = {**data, "messages": new_messages}
    return json.dumps(clean_data, ensure_ascii=False).encode()


def _browser_request(raw: bytes) -> dict[str, Any] | None:
    """Parsed body if this is a Browser request that may still call tools."""
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("tool_choice") == "none":
        return None
    names = [
        str((t.get("function") or {}).get("name", ""))
        for t in data.get("tools") or []
        if isinstance(t, dict)
    ]
    if not any(n == "fetch_page" or n.endswith("_search") for n in names):
        return None
    return data


def _is_first_turn(data: Mapping[str, Any]) -> bool:
    return not any(
        isinstance(m, dict) and (m.get("role") == "tool" or m.get("tool_calls"))
        for m in data.get("messages") or []
    )


def require_first_search(raw: bytes) -> bytes:
    """``tool_choice="required"`` on a Browser's first request, else unchanged.

    Last resort of ``_SanitizingTransport._with_reason``: forced decoding writes
    only the call, without the reason the prompt asks for.
    """
    data = _browser_request(raw)
    if data is None or not _is_first_turn(data):
        return raw
    return _encode({**data, "tool_choice": "required"})


def _encode(data: Mapping[str, Any]) -> bytes:
    return json.dumps(data, ensure_ascii=False).encode()


_RAW_CALL = "<tool_call>"
# A longer "reason" is an answer from memory, not a reason.
_MAX_REASON_CHARS = 800


class TurnShape(NamedTuple):
    """What a chat/completions reply holds: a tool call, visible text before it,
    and whether reasoning_content / ``<think>`` reasoning was present."""

    has_call: bool
    text: str
    has_reasoning: bool = False


def turn_shape(raw: bytes) -> TurnShape | None:
    """None if the reply can't be judged (leave it alone). A call written as
    raw text counts: mas-deepr's guard turns it into a real one."""
    try:
        message = json.loads(raw)["choices"][0]["message"]
        content = str(message.get("content") or "")
        calls = message.get("tool_calls")
    except (ValueError, LookupError, TypeError, AttributeError):
        return None
    raw_rc = message.get("reasoning_content")
    if raw_rc is None:
        raw_rc = message.get("reasoning")
    rc_from_content, visible = split_thinking(content)
    rc = normalize_reasoning(raw_rc) if isinstance(raw_rc, str) else rc_from_content
    text, marker, _ = visible.partition(_RAW_CALL)
    return TurnShape(
        has_call=bool(calls or marker), text=text.strip(), has_reasoning=bool(rc)
    )


@functools.cache
def _reason_prompts() -> dict[str, str]:
    return dict(yaml.safe_load(REASON_PROMPTS_PATH.read_text(encoding="utf-8")))


class ThoughtSignatureCache:
    """Bounded tool-call-id -> Gemini thought signature map (thread-safe)."""

    def __init__(self, max_entries: int = 200_000) -> None:
        self._data: OrderedDict[str, str] = OrderedDict()
        self._max = max_entries
        self._lock = threading.Lock()

    def put(self, call_id: str, signature: str) -> None:
        with self._lock:
            self._data[call_id] = signature
            self._data.move_to_end(call_id)
            while len(self._data) > self._max:
                self._data.popitem(last=False)

    def get(self, call_id: str) -> str | None:
        with self._lock:
            return self._data.get(call_id)

    def __len__(self) -> int:
        return len(self._data)


def _signature_of(call: object) -> str | None:
    if not isinstance(call, dict):
        return None
    google = (call.get("extra_content") or {}).get("google") or {}
    signature = google.get("thought_signature") if isinstance(google, dict) else None
    return signature if isinstance(signature, str) and signature else None


def remember_signatures(raw: bytes, cache: ThoughtSignatureCache) -> int:
    """Store signatures from a chat/completions response; returns how many."""
    try:
        data = json.loads(raw)
    except ValueError:
        return 0
    stored = 0
    for choice in data.get("choices") or [] if isinstance(data, dict) else []:
        message = choice.get("message") if isinstance(choice, dict) else None
        for call in (message or {}).get("tool_calls") or []:
            signature = _signature_of(call)
            if signature and isinstance(call.get("id"), str):
                cache.put(call["id"], signature)
                stored += 1
    return stored


def attach_signatures(raw: bytes, cache: ThoughtSignatureCache) -> bytes:
    """Re-attach signatures to assistant tool calls in a request body.

    Per assistant turn: cached signatures go on their calls; a turn with no
    cached signature at all gets ``SKIP_SIGNATURE`` on its first call (Gemini
    only signs the first of parallel calls). Unchanged body -> same object.
    """
    try:
        data = json.loads(raw)
    except ValueError:
        return raw
    messages = data.get("messages") if isinstance(data, dict) else None
    if not isinstance(messages, list):
        return raw
    changed = False
    new_messages = copy.deepcopy(messages)
    for msg in new_messages:
        calls = msg.get("tool_calls") if isinstance(msg, dict) else None
        if msg.get("role") != "assistant" or not isinstance(calls, list) or not calls:
            continue
        if any(_signature_of(c) for c in calls):
            continue  # already carries its signatures
        found = False
        for call in calls:
            signature = cache.get(str(call.get("id")))
            if signature:
                call["extra_content"] = {"google": {"thought_signature": signature}}
                found = changed = True
        if not found:
            calls[0]["extra_content"] = {
                "google": {"thought_signature": SKIP_SIGNATURE}
            }
            changed = True
    if not changed:
        return raw
    return json.dumps({**data, "messages": new_messages}, ensure_ascii=False).encode()


class ReasoningContentCache:
    """Bounded tool-call-id -> ``reasoning_content`` map (thread-safe).

    MAF drops ``reasoning_content`` when echoing assistant turns into subsequent
    tool-loop requests. Re-attaching it on the wire preserves Qwen3's multi-step
    thinking history and vLLM KV-cache prefix hits across Browser rounds.
    """

    def __init__(self, max_entries: int = 200_000) -> None:
        self._data: OrderedDict[str, str] = OrderedDict()
        self._max = max_entries
        self._lock = threading.Lock()

    def put(self, call_id: str, reasoning: str) -> None:
        with self._lock:
            self._data[call_id] = reasoning
            self._data.move_to_end(call_id)
            while len(self._data) > self._max:
                self._data.popitem(last=False)

    def get(self, call_id: str) -> str | None:
        with self._lock:
            return self._data.get(call_id)

    def __len__(self) -> int:
        return len(self._data)


def _reasoning_of(message: object) -> str | None:
    if not isinstance(message, dict):
        return None
    raw = message.get("reasoning_content")
    if raw is None:
        raw = message.get("reasoning")
    if isinstance(raw, str):
        return normalize_reasoning(raw)
    content = message.get("content")
    if isinstance(content, str):
        rc, _ = split_thinking(content)
        return rc
    return None


def remember_reasoning(raw: bytes, cache: ReasoningContentCache) -> int:
    """Store ``reasoning_content`` for every tool call in a response."""
    try:
        data = json.loads(raw)
    except ValueError:
        return 0
    stored = 0
    for choice in data.get("choices") or [] if isinstance(data, dict) else []:
        message = choice.get("message") if isinstance(choice, dict) else None
        reasoning = _reasoning_of(message)
        if not reasoning or not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            if isinstance(call, dict) and isinstance(call.get("id"), str):
                cache.put(call["id"], reasoning)
                stored += 1
    return stored


def attach_reasoning(raw: bytes, cache: ReasoningContentCache) -> bytes:
    """Re-attach cached ``reasoning_content`` to assistant tool-call turns."""
    try:
        data = json.loads(raw)
    except ValueError:
        return raw
    messages = data.get("messages") if isinstance(data, dict) else None
    if not isinstance(messages, list):
        return raw
    changed = False
    new_messages = copy.deepcopy(messages)
    for msg in new_messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        if isinstance(msg.get("reasoning_content"), str) and msg["reasoning_content"]:
            continue
        calls = msg.get("tool_calls")
        if not isinstance(calls, list) or not calls:
            continue
        for call in calls:
            if not isinstance(call, dict):
                continue
            cached = cache.get(str(call.get("id")))
            if cached:
                msg["reasoning_content"] = cached
                changed = True
                break
    if not changed:
        return raw
    return json.dumps({**data, "messages": new_messages}, ensure_ascii=False).encode()


def split_inline_response_thinking(raw: bytes) -> tuple[bytes, bool]:
    """If a chat response carries inline ``<think>...</think>`` in ``content``
    without ``reasoning_content``, split it into ``reasoning_content`` + clean
    ``content`` so MAF parsers and folding memory never see raw ``<think>``.
    """
    try:
        data = json.loads(raw)
    except ValueError:
        return raw, False
    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list):
        return raw, False
    changed = False
    for choice in choices:
        message = choice.get("message") if isinstance(choice, dict) else None
        if not isinstance(message, dict):
            continue
        if isinstance(message.get("reasoning_content"), str) and (
            message["reasoning_content"].strip()
        ):
            continue
        content = message.get("content")
        if not isinstance(content, str) or (
            "<think>" not in content and "</think>" not in content
        ):
            continue
        rc, visible = split_thinking(content)
        if rc is None and visible == content:
            continue
        if rc is not None:
            message["reasoning_content"] = rc
        message["content"] = visible or (None if message.get("tool_calls") else "")
        changed = True
    if not changed:
        return raw, False
    return json.dumps(data, ensure_ascii=False).encode(), True


def inject_disable_thinking(raw: bytes) -> bytes:
    """Add ``chat_template_kwargs={"enable_thinking": False}`` to a request."""
    try:
        data = json.loads(raw)
    except ValueError:
        return raw
    if not isinstance(data, dict):
        return raw
    existing = data.get("chat_template_kwargs")
    kwargs = dict(existing) if isinstance(existing, dict) else {}
    if kwargs.get("enable_thinking") is False:
        return raw
    kwargs["enable_thinking"] = False
    return json.dumps(
        {**data, "chat_template_kwargs": kwargs}, ensure_ascii=False
    ).encode()


def inject_sampling(raw: bytes, params: Mapping[str, float | int]) -> bytes:
    """Add vLLM sampling extras (top_k, min_p, presence_penalty) to a chat
    request; a key the request already sets is left as it is."""
    if not params:
        return raw
    try:
        data = json.loads(raw)
    except ValueError:
        return raw
    if not isinstance(data, dict):
        return raw
    missing = {k: v for k, v in params.items() if k not in data}
    if not missing:
        return raw
    return json.dumps({**data, **missing}, ensure_ascii=False).encode()


def _with_body(request: httpx.Request, body: bytes) -> httpx.Request:
    headers = request.headers.copy()
    headers["Content-Length"] = str(len(body))
    return httpx.Request(
        method=request.method,
        url=request.url,
        headers=headers,
        content=body,
        extensions=dict(request.extensions),
    )


class _SanitizingTransport(httpx.AsyncBaseTransport):
    """Sanitizes chat request bodies via public ``httpx.Request`` rebuilding;
    on Google hosts round-trips Gemini thought signatures; in thinking mode
    round-trips ``reasoning_content`` and splits inline ``<think>`` blocks."""

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport,
        signatures: ThoughtSignatureCache | None = None,
        *,
        force_first_search: bool = False,
        turns: Counter[str] | None = None,
        reasoning: ReasoningContentCache | None = None,
        keep_reasoning: bool = False,
        disable_thinking_in_request: bool = False,
        sampling: Mapping[str, float | int] | None = None,
    ) -> None:
        self._inner = inner
        self._signatures = signatures
        self._force_first_search = force_first_search
        self._turns = turns if turns is not None else Counter()
        self._reasoning = reasoning
        self._keep_reasoning = keep_reasoning
        self._disable_thinking_in_request = disable_thinking_in_request
        self._sampling = dict(sampling or {})

    async def _send(
        self, request: httpx.Request, data: Mapping[str, Any]
    ) -> httpx.Response:
        response = await self._inner.handle_async_request(
            _with_body(request, _encode(data))
        )
        await response.aread()
        return response

    async def _with_reason(
        self, request: httpx.Request, data: dict[str, Any], *, continue_text: bool
    ) -> httpx.Response:
        """A Browser reply whose tool call comes with a written reason.

        Qwen copies its own first turn (301 of 303 later calls had a reason if
        the first had one, 6 of 1128 if not), and often writes no call at all
        first. Order: the plain reply; the same request plus a reminder; a
        reason on its own, then the call that continues it; a bare forced call.
        Only the clean request is recorded. A later turn without a call is the
        Browser's answer and passes unchanged.

        In thinking mode (``keep_reasoning=True``), ``reasoning_content`` /
        ``<think>`` counts as the reason and ``_reason_then_call`` is skipped
        (``continue_final_message`` without ``<think>`` breaks thinking format).
        """
        response = await self._inner.handle_async_request(request)
        if response.status_code != 200:
            return response
        first = _is_first_turn(data)
        shape = turn_shape(await response.aread())
        if shape is None or (not shape.has_call and not first):
            self._turns["answer"] += 1
            return response
        has_reason = bool(shape.text or (self._keep_reasoning and shape.has_reasoning))
        if shape.has_call and has_reason:
            self._turns["plain"] += 1
            return response
        self._turns["plain_no_call" if not shape.has_call else "plain_no_reason"] += 1

        sent = json.loads(request.content)  # Google hosts: with signatures
        messages = sent["messages"]

        def nudged(key: str) -> list[dict[str, Any]]:
            return [*messages, {"role": "user", "content": _reason_prompts()[key]}]

        retry = await self._send(request, {**sent, "messages": nudged("reminder")})
        got = turn_shape(retry.content) if retry.status_code == 200 else None
        if (
            got
            and got.has_call
            and (
                (self._keep_reasoning and got.has_reasoning)
                or 0 < len(got.text) <= _MAX_REASON_CHARS
            )
        ):
            self._turns["reminded"] += 1
            return retry

        if continue_text and not self._keep_reasoning:
            fixed = await self._reason_then_call(request, sent, nudged("reason_only"))
            if fixed is not None:
                self._turns["reason_then_call"] += 1
                return fixed

        self._turns["no_reason"] += 1
        if shape.has_call:
            return response
        return await self._send(request, {**sent, "tool_choice": "required"})

    async def _reason_then_call(
        self,
        request: httpx.Request,
        sent: Mapping[str, Any],
        asked: list[dict[str, Any]],
    ) -> httpx.Response | None:
        """vLLM only: get the reason as text, then let the model continue that
        very turn with a call, so the call follows from the reason."""
        reply = await self._send(
            request, {**sent, "messages": asked, "tool_choice": "none"}
        )
        shape = turn_shape(reply.content) if reply.status_code == 200 else None
        if shape is None or not 0 < len(shape.text) <= _MAX_REASON_CHARS:
            return None
        turn = {"role": "assistant", "content": shape.text}
        call = await self._send(
            request,
            {
                **sent,
                "messages": [*sent["messages"], turn],
                "tool_choice": "required",
                "add_generation_prompt": False,
                "continue_final_message": True,
            },
        )
        if call.status_code != 200:
            self._turns[f"continue_status_{call.status_code}"] += 1
            return None
        got = turn_shape(call.content)
        if got is None or not got.has_call:
            return None
        body = json.loads(call.content)
        body["choices"][0]["message"]["content"] = shape.text
        return httpx.Response(200, json=body, request=request)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        is_chat = request.method == "POST" and request.url.path.endswith(
            _CHAT_PATH_SUFFIX
        )
        google = (
            is_chat
            and self._signatures is not None
            and request.url.host.endswith(_GOOGLE_HOST_SUFFIX)
        )
        if is_chat:
            raw = await request.aread()
            clean = sanitize_chat_body(raw)
            if self._keep_reasoning and self._reasoning is not None:
                clean = attach_reasoning(clean, self._reasoning)
            request.extensions[_EXT_CLEAN_BODY] = clean
            wire = attach_signatures(clean, self._signatures) if google else clean  # type: ignore[arg-type]
            if self._disable_thinking_in_request and not google:
                wire = inject_disable_thinking(wire)
            if self._sampling and not google:  # retries reuse this body
                wire = inject_sampling(wire, self._sampling)
            if wire is not raw:
                request = _with_body(request, wire)
            browser = _browser_request(clean) if self._force_first_search else None
            if browser is not None:
                response = await self._with_reason(
                    request, browser, continue_text=not google
                )
            else:
                response = await self._inner.handle_async_request(request)
        else:
            response = await self._inner.handle_async_request(request)
        if not is_chat or response.status_code != 200:
            return response
        need_rewrite = google or self._keep_reasoning
        if not need_rewrite:
            return response
        body = await response.aread()  # decoded; rebuild without encoding hdrs
        if google:
            remember_signatures(body, self._signatures)  # type: ignore[arg-type]
        if self._keep_reasoning:
            body, _ = split_inline_response_thinking(body)
            if self._reasoning is not None:
                remember_reasoning(body, self._reasoning)
        kept_headers = [
            (k, v)
            for k, v in response.headers.items()
            if k.lower()
            not in ("content-encoding", "content-length", "transfer-encoding")
        ]
        return httpx.Response(
            status_code=response.status_code,
            headers=kept_headers,
            content=body,
            request=request,
            extensions=dict(response.extensions),
        )

    async def aclose(self) -> None:
        await self._inner.aclose()


class ExchangeSink(Protocol):
    def write(self, exchange: Exchange) -> None: ...


class JsonlSink:
    """Append-only JSONL writer, one model per line.

    ``write`` is synchronous and holds a lock for the whole line, so it is
    safe from concurrent coroutines and threads alike; each line is flushed
    so a killed job loses at most the in-flight call.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, exchange: BaseModel) -> None:
        line = exchange.model_dump_json() + "\n"
        with self._lock:
            self._file.write(line)
            self._file.flush()

    def close(self) -> None:
        with self._lock:
            if not self._file.closed:
                self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class ListSink:
    """In-memory sink (tests, small smoke runs)."""

    def __init__(self) -> None:
        self.exchanges: list[Exchange] = []

    def write(self, exchange: Exchange) -> None:
        self.exchanges.append(exchange)


class ExchangeRecorder:
    """Records every non-streaming chat/completions call as an ``Exchange``.

    Usage::

        with JsonlSink("exchanges.jsonl") as sink:
            recorder = ExchangeRecorder(sink)
            with recorder.install():          # patches mas-deepr's factory
                pipeline = build_pipeline(...)  # must be built inside
            await run_pipeline(pipeline, ...)   # recorded; may run outside

    Clients built inside ``install()`` keep recording after it exits; only
    the factory patch is undone.
    """

    def __init__(
        self,
        sink: ExchangeSink,
        *,
        force_first_search: bool = False,
        keep_reasoning: bool = False,
        disable_thinking_in_request: bool = False,
        sampling: Mapping[str, float | int] | None = None,
    ) -> None:
        self._sink = sink
        self._force_first_search = force_first_search
        self._keep_reasoning = keep_reasoning
        self._disable_thinking_in_request = disable_thinking_in_request
        self._sampling = dict(sampling or {})
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self.n_recorded = 0
        self.n_skipped = 0  # streaming / non-200 / unparsable
        self.signatures = ThoughtSignatureCache()  # Gemini 3.x only
        self.reasoning = ReasoningContentCache()  # thinking mode round-trip
        self.browser_turns: Counter[str] = Counter()  # how each got its reason

    # -- wiring ---------------------------------------------------------

    def http_client(
        self, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> httpx.AsyncClient:
        """An httpx client with the SDK's defaults plus the recording hooks."""
        inner = (
            transport
            if transport is not None
            else httpx.AsyncHTTPTransport(
                limits=httpx.Limits(max_connections=1000, max_keepalive_connections=100)
            )
        )
        return DefaultAsyncHttpxClient(
            transport=_SanitizingTransport(
                inner,
                self.signatures,
                force_first_search=self._force_first_search,
                turns=self.browser_turns,
                reasoning=self.reasoning,
                keep_reasoning=self._keep_reasoning,
                disable_thinking_in_request=self._disable_thinking_in_request,
                sampling=self._sampling,
            ),
            event_hooks={
                "request": [self._on_request],
                "response": [self._on_response],
            },
        )

    def wrap(
        self, client: AsyncOpenAI, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> AsyncOpenAI:
        """Copy of ``client`` (same key/base_url/timeout/retries) that records."""
        return client.copy(http_client=self.http_client(transport=transport))

    @contextlib.contextmanager
    def install(
        self, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> Iterator[Self]:
        """Patch ``mas_deepr.llm.factory._build_async_client``; restore on exit.

        ``transport`` is for tests (``httpx.MockTransport``).
        """
        original = factory._build_async_client

        def _recording_build(
            *, api_key: str, base_url: str | None, settings: Settings
        ) -> AsyncOpenAI:
            client = original(api_key=api_key, base_url=base_url, settings=settings)
            return self.wrap(client, transport=transport)

        factory._build_async_client = _recording_build
        try:
            yield self
        finally:
            factory._build_async_client = original

    # -- hooks ----------------------------------------------------------

    async def _on_request(self, request: httpx.Request) -> None:
        if request.method != "POST" or not request.url.path.endswith(_CHAT_PATH_SUFFIX):
            return
        with self._lock:
            seq = next(self._seq)
        request.extensions[_EXT_SEQ] = seq
        request.extensions[_EXT_QID] = current_question_id.get()
        request.extensions[_EXT_T0] = time.perf_counter()

    async def _on_response(self, response: httpx.Response) -> None:
        request = response.request
        t0 = request.extensions.get(_EXT_T0)
        if not isinstance(t0, float):
            return
        try:
            exchange = await self._build_exchange(request, response, t0)
        except (ValidationError, ValueError, httpx.HTTPError) as exc:
            # Never let capture break generation; never log the payload.
            self._skip(f"unparsable ({type(exc).__name__})")
            return
        if exchange is None:
            return
        self._sink.write(exchange)
        with self._lock:
            self.n_recorded += 1
        logger.debug(
            "recorded exchange seq=%d qid=%s messages=%d tools=%d "
            "prompt_tokens=%d completion_tokens=%d latency=%.2fs",
            exchange.seq,
            exchange.question_id,
            len(exchange.request_messages),
            len(exchange.tools),
            exchange.prompt_tokens,
            exchange.completion_tokens,
            exchange.latency_s,
        )

    async def _build_exchange(
        self, request: httpx.Request, response: httpx.Response, t0: float
    ) -> Exchange | None:
        if response.status_code != 200:
            self._skip(f"status {response.status_code}")
            return None
        raw_body = request.extensions.get(_EXT_CLEAN_BODY)
        req_bytes = raw_body if isinstance(raw_body, bytes) else request.content
        body = _WireRequest.model_validate_json(req_bytes)
        if body.stream:
            # aread() here would defeat streaming; mas-deepr never streams.
            self._skip("streaming")
            return None
        raw = await response.aread()
        latency_s = time.perf_counter() - t0
        parsed = _WireResponse.model_validate(json.loads(raw))
        if not parsed.choices:
            raise ValueError("response has no choices")
        choice = parsed.choices[0]
        usage = parsed.usage or _WireUsage()
        seq = request.extensions[_EXT_SEQ]
        qid = request.extensions.get(_EXT_QID)
        return Exchange(
            question_id=qid if isinstance(qid, str) else None,
            seq=int(seq),
            request_messages=[
                normalize_message(m, keep_reasoning=self._keep_reasoning)
                for m in body.messages
            ],
            tools=body.tools,
            response=normalize_message(
                choice.message, keep_reasoning=self._keep_reasoning
            ),
            finish_reason=choice.finish_reason,
            model=parsed.model or body.model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            latency_s=latency_s,
        )

    def _skip(self, reason: str) -> None:
        with self._lock:
            self.n_skipped += 1
        logger.warning("chat/completions call not recorded: %s", reason)
