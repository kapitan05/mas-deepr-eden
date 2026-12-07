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
"""

import contextlib
import itertools
import json
import logging
import threading
import time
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
    return ChatMessage.model_validate(
        {
            "role": role,
            "content": content,
            "tool_calls": message.tool_calls or None,
            "tool_call_id": message.tool_call_id,
        }
    )


def neutralize_special_tokens(text: str) -> str:
    """``<|end|>`` -> ``< |end| >``: web pages that contain chat-template tokens
    crash gpt-oss's harmony renderer (HarmonyError) and would be tokenized as
    real special tokens when training Qwen. Applied to the wire body, so the
    recorded text equals what the teacher saw."""
    return text.replace("<|", "< |").replace("|>", "| >")


def _neutralize_json(node: object) -> tuple[object, bool]:
    if isinstance(node, str):
        new = neutralize_special_tokens(node)
        return new, new != node
    if isinstance(node, list):
        items = [_neutralize_json(x) for x in node]
        return [v for v, _ in items], any(c for _, c in items)
    if isinstance(node, dict):
        out = {k: _neutralize_json(v) for k, v in node.items()}
        return {k: v for k, (v, _) in out.items()}, any(c for _, c in out.values())
    return node, False


def sanitize_chat_body(raw: bytes) -> bytes:
    """Neutralize special-token strings in every string of a chat request."""
    try:
        data = json.loads(raw)
    except ValueError:
        return raw
    clean, changed = _neutralize_json(data)
    return json.dumps(clean, ensure_ascii=False).encode() if changed else raw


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

    def __init__(self, sink: ExchangeSink) -> None:
        self._sink = sink
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self.n_recorded = 0
        self.n_skipped = 0  # streaming / non-200 / unparsable

    # -- wiring ---------------------------------------------------------

    def http_client(
        self, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> httpx.AsyncClient:
        """An httpx client with the SDK's defaults plus the recording hooks."""
        return DefaultAsyncHttpxClient(
            transport=transport,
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
        clean = sanitize_chat_body(request.content)
        if clean is not request.content:
            request._content = clean
            request.stream = httpx.ByteStream(clean)
            request.headers["Content-Length"] = str(len(clean))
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
        body = _WireRequest.model_validate_json(request.content)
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
