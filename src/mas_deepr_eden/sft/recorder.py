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
import itertools
import json
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from types import TracebackType
from typing import Protocol, Self

import httpx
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

logger = logging.getLogger(__name__)

_CHAT_PATH_SUFFIX = "/chat/completions"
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


def normalize_message(message: WireMessage) -> ChatMessage:
    """Wire message -> ``ChatMessage``.

    Flattens text content parts to one string, maps ``developer`` to
    ``system``, drops empty ``tool_calls`` lists and every extra field
    (``reasoning_content`` / ``reasoning`` included -- we train non-thinking).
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
    if content and message.tool_calls:
        # The server keeps the newline before <tool_call>; the chat template
        # adds its own.
        content = content.rstrip()
    return ChatMessage.model_validate(
        {
            "role": role,
            "content": content,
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


def require_first_search(raw: bytes) -> bytes:
    """``tool_choice="required"`` on a Browser's first request.

    Teachers sometimes answer a sub-question from memory. Only requests that
    offer retrieval tools and hold no tool call yet are changed, so a Browser
    must search once and is free afterwards. Generation only; the recorded
    conversation has the same shape as an unforced one. Used as a second try
    (see ``_SanitizingTransport``): forced decoding writes only the call,
    without the reason the prompt asks for.
    """
    try:
        data = json.loads(raw)
    except ValueError:
        return raw
    if not isinstance(data, dict) or data.get("tool_choice") == "none":
        return raw
    names = [
        str((t.get("function") or {}).get("name", ""))
        for t in data.get("tools") or []
        if isinstance(t, dict)
    ]
    if not any(n == "fetch_page" or n.endswith("_search") for n in names):
        return raw
    if any(
        isinstance(m, dict) and (m.get("role") == "tool" or m.get("tool_calls"))
        for m in data.get("messages") or []
    ):
        return raw
    return json.dumps({**data, "tool_choice": "required"}, ensure_ascii=False).encode()


def has_tool_call(raw: bytes) -> bool:
    """Whether a chat/completions response calls a tool (also as raw text,
    which mas-deepr's guard turns into a real call)."""
    try:
        message = json.loads(raw)["choices"][0]["message"]
    except (ValueError, LookupError, TypeError):
        return True  # not a reply we can judge: leave it alone
    return bool(message.get("tool_calls")) or "<tool_call>" in str(
        message.get("content") or ""
    )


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
    on Google hosts also round-trips Gemini thought signatures."""

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport,
        signatures: ThoughtSignatureCache | None = None,
        *,
        force_first_search: bool = False,
    ) -> None:
        self._inner = inner
        self._signatures = signatures
        self._force_first_search = force_first_search
        self.forced_searches = 0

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
            request.extensions[_EXT_CLEAN_BODY] = clean
            wire = attach_signatures(clean, self._signatures) if google else clean  # type: ignore[arg-type]
            if wire is not raw:
                request = _with_body(request, wire)
            forced = require_first_search(clean) if self._force_first_search else clean
            if forced is not clean:
                # First Browser turn: let it write its reason and pick a call
                # freely; force a call only if it made none.
                response = await self._inner.handle_async_request(request)
                if response.status_code == 200 and not has_tool_call(
                    await response.aread()
                ):
                    self.forced_searches += 1
                    await response.aclose()
                    response = await self._inner.handle_async_request(
                        _with_body(request, forced)
                    )
            else:
                response = await self._inner.handle_async_request(request)
        else:
            response = await self._inner.handle_async_request(request)
        if not google or response.status_code != 200:
            return response
        body = await response.aread()  # decoded; rebuild without encoding hdrs
        remember_signatures(body, self._signatures)  # type: ignore[arg-type]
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

    def __init__(self, sink: ExchangeSink, *, force_first_search: bool = False) -> None:
        self._sink = sink
        self._force_first_search = force_first_search
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self.n_recorded = 0
        self.n_skipped = 0  # streaming / non-200 / unparsable
        self.signatures = ThoughtSignatureCache()  # Gemini 3.x only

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
                inner, self.signatures, force_first_search=self._force_first_search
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
            request_messages=[normalize_message(m) for m in body.messages],
            tools=body.tools,
            response=normalize_message(choice.message),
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
