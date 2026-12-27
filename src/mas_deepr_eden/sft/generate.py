"""Resumable teacher generation: PromptItem JSONL -> sharded SFTRecord JSONL.

For each question (x ``samples_per_question``) run mas-deepr's
Manager -> Browser* -> Synthesizer pipeline against the teacher endpoint
with the wire recorder installed, assemble the recorded exchanges into one
``SFTRecord`` per role conversation, and append them to a shard.

Layout of ``out_dir``::

    records-00000.jsonl ...   SFTRecord shards (append-only, fsynced)
    done.jsonl                one DoneEntry per finished sample (the done-set)
    failed.jsonl              samples that exhausted retries (retried on resume)
    run_stats.json            totals of the last run
    telemetry/llm_calls.jsonl mas-deepr TelemetryTracker sink (tokens, latency)

A sample is committed as: records -> shard (fsync) -> done line (fsync). A
kill between the two leaves orphan records in the last shard; they are
removed on the next start, so shards never hold a sample twice.

Usage::

    python -m mas_deepr_eden.sft.generate --config cfg.yaml \
        --set concurrency=32 --set teacher_base_urls=http://n1:8000/v1,http://n1:8001/v1

Exit codes: 0 all samples done, 2 aborted (teacher looks down), 3 stopped by
SIGTERM/SIGINT/SIGUSR1 with work left (resubmit to resume).

Prompt and answer text is never logged -- ids, counts and timings only.
"""

import argparse
import asyncio
import contextlib
import itertools
import json
import logging
import os
import signal
import sys
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from mas_deepr_eden.obs.live import LiveRun, project_name
from mas_deepr_eden.sft.schema import (
    AnswerKind,
    Exchange,
    PromptItem,
    Role,
    SFTRecord,
)

if TYPE_CHECKING:
    from mas_deepr_eden.data.drtulu_sft import DrTuluTrace
    from mas_deepr_eden.sft.rewrite import DrTuluRewriter

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_ABORTED = 2
EXIT_INTERRUPTED = 3

_SHARD_PREFIX = "records-"
_DONE_FILE = "done.jsonl"
_FAILED_FILE = "failed.jsonl"
_STATS_FILE = "run_stats.json"


# -- config ---------------------------------------------------------------


class GenerateConfig(BaseModel):
    """Teacher-generation settings (YAML file + ``--set key=value`` overrides).

    Secrets are not part of this model: the endpoint key is read by
    mas-deepr's ``Settings`` from ``MAS_SLM_API_KEY`` (default ``EMPTY``).
    """

    model_config = ConfigDict(extra="forbid")

    prompts: Path
    out_dir: Path
    # pipeline = live mas-deepr regen; rewrite = dr-tulu trace rewrite
    # (sft.rewrite) for PromptItems of source dr_tulu_sft.
    mode: Literal["pipeline", "rewrite"] = "pipeline"
    rewrite_tool_scope: str = "wiki_paper"
    rewrite_google_policy: Literal["wikipedia", "web", "auto"] = "auto"
    drtulu_limit: int | None = None  # rows of dr-tulu-sft-data to scan

    # Teacher endpoint(s). Several URLs = replicas, used round-robin.
    profile: str | None = None  # optional configs/profiles/<name>.yaml defaults
    teacher_model: str = "openai/gpt-oss-120b"
    teacher_key: str = "teacher"
    teacher_family: str = "gpt-oss"
    # Thinking mode: preserve & round-trip reasoning_content / <think> blocks.
    thinking: bool = False
    # Hybrid non-thinking (e.g. base Qwen3-8B served without thinking): inject
    # chat_template_kwargs={"enable_thinking": false} into outgoing requests.
    disable_thinking_in_request: bool = False
    # Hosted teacher (e.g. Gemini's OpenAI-compatible endpoint): false + the
    # NAME of the env var holding its key; teacher_base_urls = that endpoint.
    teacher_self_hosted: bool = True
    teacher_api_key_env: str | None = None
    teacher_base_urls: list[str] = Field(
        default_factory=lambda: ["http://localhost:8000/v1"], min_length=1
    )
    # run_python off by default: mas-deepr's code_exec has no filesystem or
    # network isolation and Eden can't sandbox it (no bwrap; AppArmor blocks
    # user namespaces, probe job 2057487). GRPO runs without it too, so the
    # student is trained and evaluated with the same tool set.
    supports_code_exec: bool = False
    # Student spec (checkpoint evals, = GRPO): the last allowed turn keeps the
    # tools in the request (prefix-preserving guard). Teacher runs: False.
    final_turn_keeps_tools: bool = False
    llm_request_timeout_s: float = 600.0
    llm_max_retries: int = 3

    # mas-deepr environment
    mcp_server_url: str = "http://127.0.0.1:8765/mcp"
    tool_scope: str = "wiki_paper"
    memory: str = "folding"
    prefer_compiled: bool = False  # compiled browser prompt embeds a wiki dump
    max_sub_queries: int = 4
    max_tool_calls_per_query: int = 8
    # Per question over all Browsers, = mas-deepr default and GRPO (DR-Tulu: 10).
    max_tool_calls_total: int | None = Field(default=10, ge=1)
    fetch_max_chars: int = 5000
    # The Browser must search first, and write a reason before every tool call
    # (recorder._with_reason asks again if it didn't).
    force_first_search: bool = True
    include_compressor: bool = False

    # Sampling
    samples_per_question: int = Field(default=1, ge=1)
    temperature: float | None = Field(default=0.7, ge=0.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, gt=0)
    # vLLM sampling extras (profile), added to every chat request body
    top_k: int | None = Field(default=None, ge=1)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)

    # Scheduling / resilience
    concurrency: int = Field(default=16, ge=1)
    question_timeout_s: float = Field(default=1200.0, gt=0)
    retry_attempts: int = Field(default=3, ge=1)
    retry_wait_s: float = 5.0
    retry_wait_max_s: float = 120.0
    max_consecutive_failures: int = Field(default=25, ge=1)
    retry_failed: bool = True  # re-run samples listed in failed.jsonl on resume
    shutdown_grace_s: float = Field(default=60.0, ge=0)

    # Output
    shard_max_records: int = Field(default=2000, ge=1)
    exchanges_path: Path | None = None  # optional raw Exchange tee (large!)
    limit: int | None = Field(default=None, ge=1)  # first N questions only
    log_every_s: float = Field(default=60.0, gt=0)
    run_id: str = Field(default_factory=lambda: time.strftime("gen-%Y%m%d-%H%M%S"))

    @field_validator("teacher_base_urls", mode="before")
    @classmethod
    def _split_urls(cls, value: object) -> object:
        if isinstance(value, str):
            return [u.strip() for u in value.split(",") if u.strip()]
        return value


def sampling_extras(cfg: GenerateConfig) -> dict[str, float | int]:
    """vLLM sampling extras the recorder adds to every chat request."""
    extras: dict[str, float | int | None] = {
        "top_k": cfg.top_k,
        "min_p": cfg.min_p,
        "presence_penalty": cfg.presence_penalty,
    }
    return {k: v for k, v in extras.items() if v is not None}


def load_config(path: Path | None, overrides: Sequence[str] = ()) -> GenerateConfig:
    """Read the YAML config and apply ``key=value`` overrides (YAML values).

    When ``profile`` is set (in YAML or ``--set profile=<name>``), profile
    fields fill any keys not explicitly overridden by ``--set`` (and replace
    base YAML defaults for model/thinking/sampling settings).
    """
    data: dict[str, object] = {}
    if path is not None:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"{path}: config must be a YAML mapping")
        data = {str(k): v for k, v in loaded.items()}
    explicit: dict[str, object] = {}
    for override in overrides:
        key, sep, raw = override.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"override {override!r} is not key=value")
        explicit[key.strip().replace("-", "_")] = yaml.safe_load(raw)
    data.update(explicit)
    profile_name = data.get("profile")
    if isinstance(profile_name, str) and profile_name:
        from mas_deepr_eden.profiles import load_profile

        prof = load_profile(profile_name)
        # Preserve an explicit YAML ``teacher_model`` (e.g. eval_gen.yaml's
        # ``policy`` served-model alias) unless the user didn't specify one.
        profile_defaults: dict[str, object] = {
            "teacher_family": prof.family,
            "thinking": prof.thinking,
            "disable_thinking_in_request": prof.disable_thinking_in_request,
            "supports_code_exec": prof.supports_code_exec,
            "memory": prof.memory,
            "temperature": prof.temperature,
            "top_p": prof.top_p,
            "top_k": prof.top_k,
            "min_p": prof.min_p,
            "presence_penalty": prof.presence_penalty,
            "max_tokens": prof.max_completion_len,
        }
        if "teacher_model" not in data:
            profile_defaults["teacher_model"] = prof.model_id
        if "final_turn_keeps_tools" not in data:
            profile_defaults["final_turn_keeps_tools"] = prof.final_turn_keeps_tools
        for key, value in profile_defaults.items():
            if key not in explicit:
                data[key] = value
    return GenerateConfig.model_validate(data)


# -- samples ---------------------------------------------------------------


def sample_id_for(question_id: str, sample_index: int) -> str:
    """Id used as mas-deepr ``question_id`` for one sample of a question."""
    return question_id if sample_index == 0 else f"{question_id}#s{sample_index}"


class Sample(BaseModel):
    item: PromptItem
    sample_index: int

    @property
    def sample_id(self) -> str:
        return sample_id_for(self.item.question_id, self.sample_index)


class SampleResult(BaseModel):
    """What one pipeline run produced (counts are safe to log)."""

    records: list[SFTRecord]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    n_calls: int = 0


class SampleRunner(Protocol):
    """Runs one sample end to end; raises on failure."""

    async def __call__(self, item: PromptItem, sample_id: str) -> SampleResult: ...


def read_prompt_items(path: Path, limit: int | None = None) -> list[PromptItem]:
    """Load PromptItem JSONL, first occurrence wins on duplicate ids."""
    seen: set[str] = set()
    items: list[PromptItem] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = PromptItem.model_validate_json(line)
            if item.question_id in seen:
                continue
            seen.add(item.question_id)
            items.append(item)
            if limit is not None and len(items) >= limit:
                break
    return items


def plan_samples(
    items: Iterable[PromptItem], *, samples_per_question: int, skip: set[str]
) -> list[Sample]:
    """All (question, sample_index) pairs whose sample_id is not in ``skip``."""
    samples = [
        Sample(item=item, sample_index=index)
        for item in items
        for index in range(samples_per_question)
    ]
    return [s for s in samples if s.sample_id not in skip]


# -- shard store + done-set -------------------------------------------------


class DoneEntry(BaseModel):
    sample_id: str
    question_id: str
    sample_index: int
    status: Literal["ok", "empty", "failed"]
    n_records: int = 0
    shard: str | None = None
    error: str | None = None  # exception type only, never a message


def _fsync_append(path: Path, text: str) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


def atomic_write_text(path: Path, text: str) -> None:
    """Write via a temp file + ``os.replace`` so readers never see a torn file."""
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _read_valid_lines[T: BaseModel](path: Path, model: type[T]) -> tuple[list[T], int]:
    """Parse a JSONL file; returns (valid rows, number of bad lines)."""
    rows: list[T] = []
    bad = 0
    if not path.exists():
        return rows, bad
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                rows.append(model.model_validate_json(line))
            except ValidationError:
                bad += 1
    return rows, bad


def _to_jsonl(rows: Iterable[BaseModel]) -> str:
    return "".join(row.model_dump_json() + "\n" for row in rows)


class ShardStore:
    """Append-only record shards plus the done-set; single writer."""

    def __init__(self, out_dir: Path, *, shard_max_records: int = 2000) -> None:
        self.out_dir = out_dir
        self.shard_max_records = shard_max_records
        out_dir.mkdir(parents=True, exist_ok=True)
        self._done_path = out_dir / _DONE_FILE
        self._failed_path = out_dir / _FAILED_FILE
        self.done: dict[str, DoneEntry] = {}
        self.failed: set[str] = set()
        self._load_done()
        self._shard_index, self._shard_count = self._repair_last_shard()

    # -- recovery --

    def _load_done(self) -> None:
        entries, bad = _read_valid_lines(self._done_path, DoneEntry)
        self.done = {e.sample_id: e for e in entries}
        if bad:  # torn tail from a kill mid-write: rewrite clean
            logger.warning("done-set had %d torn line(s); rewriting", bad)
            atomic_write_text(self._done_path, _to_jsonl(self.done.values()))
        failed, bad_failed = _read_valid_lines(self._failed_path, DoneEntry)
        self.failed = {e.sample_id for e in failed} - set(self.done)
        if bad_failed:
            atomic_write_text(self._failed_path, _to_jsonl(failed))

    def shard_paths(self) -> list[Path]:
        return sorted(self.out_dir.glob(f"{_SHARD_PREFIX}[0-9]*.jsonl"))

    def _shard_path(self, index: int) -> Path:
        return self.out_dir / f"{_SHARD_PREFIX}{index:05d}.jsonl"

    def _repair_last_shard(self) -> tuple[int, int]:
        """Drop torn lines / records of uncommitted samples from the last shard.

        Only the last shard can hold them: commits are sequential and the
        done line is written right after the shard append.
        """
        paths = self.shard_paths()
        if not paths:
            return 0, 0
        last = paths[-1]
        index = int(last.stem.removeprefix(_SHARD_PREFIX))
        records, bad = _read_valid_lines(last, SFTRecord)
        kept = [r for r in records if _record_sample_id(r) in self.done]
        if bad or len(kept) != len(records):
            logger.warning(
                "repairing %s: %d torn line(s), %d orphan record(s)",
                last.name,
                bad,
                len(records) - len(kept),
            )
            atomic_write_text(last, _to_jsonl(kept))
        return index, len(kept)

    # -- writes --

    def commit(self, sample: Sample, records: Sequence[SFTRecord]) -> DoneEntry:
        """Persist one finished sample (records first, then the done line)."""
        shard: str | None = None
        if records:
            if self._shard_count >= self.shard_max_records:
                self._shard_index += 1
                self._shard_count = 0
            path = self._shard_path(self._shard_index)
            _fsync_append(path, _to_jsonl(records))
            self._shard_count += len(records)
            shard = path.name
        entry = DoneEntry(
            sample_id=sample.sample_id,
            question_id=sample.item.question_id,
            sample_index=sample.sample_index,
            status="ok" if records else "empty",
            n_records=len(records),
            shard=shard,
        )
        _fsync_append(self._done_path, entry.model_dump_json() + "\n")
        self.done[entry.sample_id] = entry
        self.failed.discard(entry.sample_id)
        return entry

    def mark_failed(self, sample: Sample, error: BaseException) -> None:
        entry = DoneEntry(
            sample_id=sample.sample_id,
            question_id=sample.item.question_id,
            sample_index=sample.sample_index,
            status="failed",
            error=type(error).__name__,
        )
        _fsync_append(self._failed_path, entry.model_dump_json() + "\n")
        self.failed.add(entry.sample_id)

    def iter_records(self) -> Iterator[SFTRecord]:
        for path in self.shard_paths():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        yield SFTRecord.model_validate_json(line)


def _record_sample_id(record: SFTRecord) -> str:
    value = record.metadata.get("sample_id")
    return value if isinstance(value, str) else record.question_id


def tag_records(records: Sequence[SFTRecord], sample: Sample) -> list[SFTRecord]:
    """Point records at the base question and stamp the sample they came from.

    The pipeline ran under ``sample_id`` (so ``record_id`` stays unique per
    sample); ``question_id`` is reset to the PromptItem's id for grouping.
    """
    tagged: list[SFTRecord] = []
    for record in records:
        metadata = {
            **record.metadata,
            "sample_id": sample.sample_id,
            "sample_index": sample.sample_index,
            "kind": sample.item.kind,
        }
        tagged.append(
            record.model_copy(
                update={"question_id": sample.item.question_id, "metadata": metadata}
            )
        )
    return tagged


# -- transient-error classification ------------------------------------------

_TRANSIENT_NAMES = (
    "APIConnectionError",
    "APITimeoutError",
    "RateLimitError",
    "InternalServerError",
    "ConnectError",
    "ConnectTimeout",
    "ReadTimeout",
    "ReadError",
    "WriteError",
    "PoolTimeout",
    "RemoteProtocolError",
    "ServiceResponseException",
)


def is_transient(exc: BaseException) -> bool:
    """True if ``exc`` (or anything in its cause chain) looks retryable.

    Matches by class name so MAF/openai/httpx wrappers all count without
    importing them here. A per-question ``TimeoutError`` is *not* transient:
    re-running a question that already burnt its whole budget is rarely worth
    it (it is retried on the next resume instead).
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        names = {cls.__name__ for cls in type(current).__mro__}
        if names & set(_TRANSIENT_NAMES) or isinstance(current, ConnectionError):
            return True
        current = current.__cause__ or current.__context__
    return False


# -- the loop ----------------------------------------------------------------


class RunStats(BaseModel):
    """Totals of one run -- counts only, safe to log."""

    run_id: str
    planned: int = 0
    skipped_done: int = 0
    ok: int = 0
    empty: int = 0
    failed: int = 0
    records: int = 0
    records_by_role: dict[str, int] = Field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 0
    elapsed_s: float = 0.0
    interrupted: bool = False
    aborted: bool = False

    @property
    def finished(self) -> int:
        return self.ok + self.empty + self.failed


class GenerationLoop:
    """Bounded-concurrency driver: timeout, retries, commit, progress, stop."""

    def __init__(
        self,
        *,
        runner: SampleRunner,
        store: ShardStore,
        concurrency: int = 16,
        question_timeout_s: float = 1200.0,
        retry_attempts: int = 3,
        retry_wait_s: float = 5.0,
        retry_wait_max_s: float = 120.0,
        max_consecutive_failures: int = 25,
        shutdown_grace_s: float = 60.0,
        log_every_s: float = 60.0,
        run_id: str = "gen",
        progress_hook: Callable[[dict[str, float]], None] | None = None,
    ) -> None:
        self._runner = runner
        self._store = store
        self._concurrency = concurrency
        self._timeout_s = question_timeout_s
        self._retry_attempts = retry_attempts
        self._retry_wait_s = retry_wait_s
        self._retry_wait_max_s = retry_wait_max_s
        self._max_consecutive_failures = max_consecutive_failures
        self._grace_s = shutdown_grace_s
        self._log_every_s = log_every_s
        self._progress_hook = progress_hook
        self._stop = asyncio.Event()
        self._consecutive_failures = 0
        self.stats = RunStats(run_id=run_id)

    def request_stop(self) -> None:
        """Stop pulling new samples (signal handlers call this)."""
        self.stats.interrupted = True
        self._stop.set()

    async def _attempt(self, sample: Sample) -> SampleResult:
        retrying = AsyncRetrying(
            retry=retry_if_exception(is_transient),
            stop=stop_after_attempt(self._retry_attempts),
            wait=wait_exponential_jitter(
                initial=self._retry_wait_s,
                max=self._retry_wait_max_s,
                jitter=min(1.0, self._retry_wait_s),
            ),
            reraise=True,
        )
        async for attempt in retrying:
            with attempt:
                async with asyncio.timeout(self._timeout_s):
                    return await self._runner(sample.item, sample.sample_id)
        raise RuntimeError("unreachable")  # pragma: no cover

    async def _run_one(self, sample: Sample) -> None:
        try:
            result = await self._attempt(sample)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._store.mark_failed(sample, exc)
            self.stats.failed += 1
            self._consecutive_failures += 1
            logger.warning(
                "sample failed sample_id=%s error=%s transient=%s",
                sample.sample_id,
                type(exc).__name__,
                is_transient(exc),
            )
            if self._consecutive_failures >= self._max_consecutive_failures:
                logger.error(
                    "%d consecutive failures -- aborting (teacher/MCP down?)",
                    self._consecutive_failures,
                )
                self.stats.aborted = True
                self._stop.set()
            return
        records = tag_records(result.records, sample)
        entry = self._store.commit(sample, records)  # sync: not cancellable
        self._consecutive_failures = 0
        if entry.status == "ok":
            self.stats.ok += 1
        else:
            self.stats.empty += 1
        self.stats.records += len(records)
        for record in records:
            by_role = self.stats.records_by_role
            by_role[record.role] = by_role.get(record.role, 0) + 1
        self.stats.prompt_tokens += result.prompt_tokens
        self.stats.completion_tokens += result.completion_tokens
        self.stats.llm_calls += result.n_calls

    async def _worker(self, queue: Iterator[Sample]) -> None:
        while not self._stop.is_set():
            sample = next(queue, None)
            if sample is None:
                return
            await self._run_one(sample)

    def _log_progress(self, started: float) -> None:
        stats = self.stats
        elapsed = max(time.monotonic() - started, 1e-6)
        rate_h = stats.finished / elapsed * 3600
        left = stats.planned - stats.finished
        eta_h = left / rate_h if rate_h > 0 else float("inf")
        if self._progress_hook is not None:
            self._progress_hook(
                {
                    "gen/finished": stats.finished,
                    "gen/planned": stats.planned,
                    "gen/ok": stats.ok,
                    "gen/empty": stats.empty,
                    "gen/failed": stats.failed,
                    "gen/records": stats.records,
                    "gen/samples_per_h": rate_h,
                    "gen/prompt_tokens": stats.prompt_tokens,
                    "gen/completion_tokens": stats.completion_tokens,
                    "gen/out_tokens_per_s": stats.completion_tokens / elapsed,
                    "gen/llm_calls": stats.llm_calls,
                    **{f"gen/records/{k}": v for k, v in stats.records_by_role.items()},
                }
            )
        logger.info(
            "progress %d/%d ok=%d empty=%d failed=%d records=%d "
            "rate=%.1f samples/h eta=%.1fh tokens_in=%d tokens_out=%d "
            "out_tok/s=%.0f llm_calls=%d",
            stats.finished,
            stats.planned,
            stats.ok,
            stats.empty,
            stats.failed,
            stats.records,
            rate_h,
            eta_h,
            stats.prompt_tokens,
            stats.completion_tokens,
            stats.completion_tokens / elapsed,
            stats.llm_calls,
        )

    async def _progress(self, started: float) -> None:
        while True:
            await asyncio.sleep(self._log_every_s)
            self._log_progress(started)

    async def run(self, samples: Sequence[Sample]) -> RunStats:
        """Process ``samples``; returns when done, stopped or aborted."""
        self.stats.planned = len(samples)
        started = time.monotonic()
        queue = iter(samples)
        workers = [
            asyncio.create_task(self._worker(queue), name=f"gen-worker-{i}")
            for i in range(min(self._concurrency, max(len(samples), 1)))
        ]
        progress = asyncio.create_task(self._progress(started))
        stopper = asyncio.create_task(self._stop.wait())
        try:
            pending: set[asyncio.Task[None]] = set(workers)
            while pending and not self._stop.is_set():
                done, _ = await asyncio.wait(
                    {*pending, stopper}, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done & pending:
                    task.result()  # surface worker bugs
                pending -= done
            if pending:
                # Stop requested: let in-flight samples finish within the grace
                # window, then cancel (uncommitted samples rerun on resume).
                _, late = await asyncio.wait(pending, timeout=self._grace_s)
                for task in late:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
        finally:
            for task in (progress, stopper, *workers):
                task.cancel()
            await asyncio.gather(progress, stopper, *workers, return_exceptions=True)
        self.stats.elapsed_s = round(time.monotonic() - started, 1)
        if self.stats.finished >= self.stats.planned and not self.stats.aborted:
            self.stats.interrupted = False  # signal raced with the last sample
        self._log_progress(started)
        return self.stats


# -- mas-deepr teacher runner ---------------------------------------------------


class BucketSink:
    """Recorder sink bucketing exchanges per question id (in memory).

    Implements the ``write(exchange)`` sink protocol of ``sft.recorder``;
    optionally tees every exchange to another sink (raw JSONL dump).
    """

    def __init__(self, tee: Callable[[Exchange], None] | None = None) -> None:
        self._buckets: defaultdict[str, list[Exchange]] = defaultdict(list)
        self._tee = tee

    def write(self, exchange: Exchange) -> None:
        if self._tee is not None:
            self._tee(exchange)
        if exchange.question_id is not None:
            self._buckets[exchange.question_id].append(exchange)

    def pop(self, question_id: str) -> list[Exchange]:
        return self._buckets.pop(question_id, [])


# (exchanges, sample_id, source) -> records. Adapter over sft.assemble.
AssembleFn = Callable[[Sequence[Exchange], str, str], list[SFTRecord]]
# (prompt, sample_id, answer_mode) -> None; runs one mas-deepr pipeline pass.
PipelineFn = Callable[[str, str, AnswerKind], Awaitable[None]]


class TeacherRunner:
    """``SampleRunner`` = pipeline call + recorded exchanges -> records."""

    def __init__(
        self, *, pipelines: Sequence[PipelineFn], sink: BucketSink, assemble: AssembleFn
    ) -> None:
        if not pipelines:
            raise ValueError("need at least one pipeline")
        self._pipelines = itertools.cycle(pipelines)
        self._sink = sink
        self._assemble = assemble

    async def __call__(self, item: PromptItem, sample_id: str) -> SampleResult:
        self._sink.pop(sample_id)  # leftovers of a failed earlier attempt
        run = next(self._pipelines)
        try:
            await run(item.prompt, sample_id, item.kind)
        except BaseException:
            self._sink.pop(sample_id)
            raise
        exchanges = self._sink.pop(sample_id)
        return SampleResult(
            records=self._assemble(exchanges, sample_id, item.source),
            prompt_tokens=sum(e.prompt_tokens for e in exchanges),
            completion_tokens=sum(e.completion_tokens for e in exchanges),
            n_calls=len(exchanges),
        )


def default_assembler(*, include_compressor: bool = False) -> AssembleFn:
    """Adapter over ``sft.assemble.assemble_question`` (owned by another WP)."""
    from mas_deepr_eden.sft.assemble import DEFAULT_ROLES, assemble_question

    roles: tuple[Role, ...] = (
        (*DEFAULT_ROLES, "compressor") if include_compressor else DEFAULT_ROLES
    )

    def _assemble(
        exchanges: Sequence[Exchange], sample_id: str, source: str
    ) -> list[SFTRecord]:
        records, stats = assemble_question(
            exchanges, question_id=sample_id, source=source, origin="regen", roles=roles
        )
        if stats.dropped:
            logger.debug("assemble drops sample_id=%s %s", sample_id, stats.dropped)
        return records

    return _assemble


@contextlib.contextmanager
def build_teacher_runner(cfg: GenerateConfig) -> Iterator[TeacherRunner]:
    """Build one recorded mas-deepr pipeline per teacher URL.

    Pipelines must be built while the recorder is installed (it patches the
    ``AsyncOpenAI`` factory); they keep recording afterwards.
    """
    from mas_deepr.agents.topology import (  # type: ignore[import-untyped, unused-ignore]
        ResearchPipeline,
        build_pipeline,
        run_pipeline,
    )
    from mas_deepr.config import (  # type: ignore[import-untyped, unused-ignore]
        ModelSpec,
        Settings,
    )
    from mas_deepr.config.tool_scopes import (  # type: ignore[import-untyped, unused-ignore]
        get_tool_scope,
    )
    from mas_deepr.memory import (  # type: ignore[import-untyped, unused-ignore]
        get_memory_strategy,
    )
    from mas_deepr.telemetry import (  # type: ignore[import-untyped, unused-ignore]
        TelemetryTracker,
    )
    from mas_deepr.telemetry.tracing import (  # type: ignore[import-untyped, unused-ignore]
        init_tracing,
    )

    from mas_deepr_eden.sft import mcp_patch
    from mas_deepr_eden.sft.recorder import ExchangeRecorder, JsonlSink

    mcp_patch.apply()
    get_memory_strategy(cfg.memory)  # fail fast on an unknown key
    init_tracing(f"{project_name()}-traces")
    spec = ModelSpec(
        key=cfg.teacher_key,
        model_id=cfg.teacher_model,
        family=cfg.teacher_family,
        # self-hosted -> Settings.slm_base_url / MAS_SLM_API_KEY; hosted ->
        # api_base_url + api_key_env (one pipeline per URL either way)
        self_hosted=cfg.teacher_self_hosted,
        api_key_env=cfg.teacher_api_key_env,
        supports_native_tools=True,
        supports_code_exec=cfg.supports_code_exec,
        final_turn_keeps_tools=cfg.final_turn_keeps_tools,
    )
    tracker = TelemetryTracker(
        sink=cfg.out_dir / "telemetry" / "llm_calls.jsonl",
        run_id=cfg.run_id,
        phase="sft_generate",
    )

    def _make(pipeline: ResearchPipeline) -> PipelineFn:
        async def _run(prompt: str, sample_id: str, answer_mode: AnswerKind) -> None:
            await run_pipeline(
                pipeline,
                prompt,
                question_id=sample_id,
                max_sub_queries=cfg.max_sub_queries,
                max_tool_calls_per_query=cfg.max_tool_calls_per_query,
                memory=get_memory_strategy(cfg.memory),
                answer_mode=answer_mode,
            )

        return _run

    with contextlib.ExitStack() as stack:
        tee: Callable[[Exchange], None] | None = None
        if cfg.exchanges_path is not None:
            tee = stack.enter_context(JsonlSink(cfg.exchanges_path)).write
        sink = BucketSink(tee)
        recorder = ExchangeRecorder(
            sink,
            force_first_search=cfg.force_first_search,
            keep_reasoning=cfg.thinking,
            disable_thinking_in_request=cfg.disable_thinking_in_request,
            sampling=sampling_extras(cfg),
        )
        pipelines: list[PipelineFn] = []
        with recorder.install():
            for base_url in cfg.teacher_base_urls:
                settings = Settings(
                    slm_base_url=base_url,
                    slm_model=cfg.teacher_model,
                    mcp_server_url=cfg.mcp_server_url,
                    mcp_enabled_tools=get_tool_scope(cfg.tool_scope),
                    llm_request_timeout_s=cfg.llm_request_timeout_s,
                    llm_max_retries=cfg.llm_max_retries,
                    fetch_max_chars=cfg.fetch_max_chars,
                    max_sub_queries=cfg.max_sub_queries,
                    max_tool_calls_per_query=cfg.max_tool_calls_per_query,
                    max_tool_calls_total=cfg.max_tool_calls_total,
                )
                pipeline = build_pipeline(
                    spec=spec
                    if cfg.teacher_self_hosted
                    else spec.model_copy(update={"api_base_url": base_url}),
                    settings=settings,
                    tracker=tracker,
                    prefer_compiled=cfg.prefer_compiled,
                )
                agents = (
                    pipeline.manager,
                    pipeline.browser,
                    pipeline.synthesizer,
                    pipeline.synthesizer_long,
                    pipeline.compressor,
                )
                for agent in agents:
                    if agent is None:
                        continue
                    if cfg.temperature is not None:
                        agent.default_options["temperature"] = cfg.temperature
                    if cfg.top_p is not None:
                        agent.default_options["top_p"] = cfg.top_p
                    if cfg.max_tokens is not None:
                        agent.default_options["max_tokens"] = cfg.max_tokens
                pipelines.append(_make(pipeline))
        yield TeacherRunner(
            pipelines=pipelines,
            sink=sink,
            assemble=default_assembler(include_compressor=cfg.include_compressor),
        )
        logger.info(
            "recorder: %d exchanges recorded, %d skipped",
            recorder.n_recorded,
            recorder.n_skipped,
        )
        logger.info(
            "browser turns: %s", json.dumps(dict(recorder.browser_turns.most_common()))
        )


# -- rewrite mode (sft.rewrite adapter) -------------------------------------


class RewriteFailedError(RuntimeError):
    """Rewriter gave up on a trace (its own retries are exhausted)."""


class RewriteRunner:
    """``SampleRunner`` over ``DrTuluRewriter.rewrite`` (never retried here)."""

    def __init__(
        self,
        rewriters: Sequence["DrTuluRewriter"],
        traces: dict[str, "DrTuluTrace"],
        usage: dict[str, tuple[int, int]],
    ) -> None:
        self._rewriters = itertools.cycle(rewriters)
        self._traces = traces
        self._usage = usage

    async def __call__(self, item: PromptItem, sample_id: str) -> SampleResult:
        trace = self._traces.get(item.question_id)
        if trace is None:
            raise RewriteFailedError("no dr-tulu trace for question")
        rewriter = next(self._rewriters)
        outcome = await rewriter.rewrite(trace)
        if outcome.error is not None:
            raise RewriteFailedError(outcome.error.split(":", 1)[0])
        p_tok, c_tok = self._usage.pop(item.question_id, (0, 0))
        return SampleResult(
            records=outcome.records,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            n_calls=outcome.attempts,
        )


def build_rewrite_runner(cfg: GenerateConfig) -> RewriteRunner:
    """Load dr-tulu traces (HF cache) and one rewriter per teacher URL."""
    from mas_deepr_eden.data.drtulu_sft import iter_drtulu_rows, parse_trace
    from mas_deepr_eden.sft.rewrite import (
        CallUsage,
        DrTuluRewriter,
        RewriteConfig,
        openai_completer,
    )

    traces: dict[str, DrTuluTrace] = {}
    for i, row in enumerate(iter_drtulu_rows(limit=cfg.drtulu_limit)):
        trace = parse_trace(row, row_index=i)
        traces[trace.question_id] = trace
    usage: dict[str, tuple[int, int]] = {}

    def on_usage(call: CallUsage) -> None:
        p_tok, c_tok = usage.get(call.question_id, (0, 0))
        usage[call.question_id] = (
            p_tok + call.prompt_tokens,
            c_tok + call.completion_tokens,
        )

    rewriters: list[DrTuluRewriter] = []
    for base_url in cfg.teacher_base_urls:
        rcfg = RewriteConfig(
            model=cfg.teacher_model,
            base_url=base_url,
            tool_scope=cfg.rewrite_tool_scope,
            google_policy=cfg.rewrite_google_policy,
            fetch_max_chars=cfg.fetch_max_chars,
            temperature=cfg.temperature if cfg.temperature is not None else 0.3,
        )
        rewriters.append(
            DrTuluRewriter(openai_completer(rcfg), rcfg, on_usage=on_usage)
        )
    logger.info("rewrite mode: %d dr-tulu traces loaded", len(traces))
    return RewriteRunner(rewriters, traces, usage)


# -- entry point ------------------------------------------------------------


async def generate(cfg: GenerateConfig, runner: SampleRunner) -> RunStats:
    """Run generation for ``cfg`` with ``runner``; installs signal handlers."""
    store = ShardStore(cfg.out_dir, shard_max_records=cfg.shard_max_records)
    items = read_prompt_items(cfg.prompts, cfg.limit)
    if cfg.mode == "rewrite":
        items = [i for i in items if i.source == "dr_tulu_sft"]
    skip = set(store.done) | (set() if cfg.retry_failed else store.failed)
    samples = plan_samples(
        items, samples_per_question=cfg.samples_per_question, skip=skip
    )
    total = len(items) * cfg.samples_per_question
    logger.info(
        "run_id=%s questions=%d samples=%d already_done=%d to_run=%d "
        "concurrency=%d endpoints=%d",
        cfg.run_id,
        len(items),
        total,
        total - len(samples),
        len(samples),
        cfg.concurrency,
        len(cfg.teacher_base_urls),
    )
    if cfg.samples_per_question > 1 and not cfg.temperature:
        logger.warning("samples_per_question > 1 with temperature 0: duplicates")
    live = LiveRun(
        name=cfg.run_id, job_type="generate", config=cfg.model_dump(mode="json")
    )
    loop = GenerationLoop(
        runner=runner,
        store=store,
        concurrency=cfg.concurrency,
        question_timeout_s=cfg.question_timeout_s,
        retry_attempts=cfg.retry_attempts,
        retry_wait_s=cfg.retry_wait_s,
        retry_wait_max_s=cfg.retry_wait_max_s,
        max_consecutive_failures=cfg.max_consecutive_failures,
        shutdown_grace_s=cfg.shutdown_grace_s,
        log_every_s=cfg.log_every_s,
        run_id=cfg.run_id,
        progress_hook=live.log,
    )
    loop.stats.skipped_done = total - len(samples)
    event_loop = asyncio.get_running_loop()
    handled = (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1)
    for sig in handled:
        with contextlib.suppress(NotImplementedError, RuntimeError):
            event_loop.add_signal_handler(sig, loop.request_stop)
    try:
        stats = await loop.run(samples)
    finally:
        for sig in handled:
            with contextlib.suppress(NotImplementedError, RuntimeError):
                event_loop.remove_signal_handler(sig)
        loop._log_progress(time.monotonic() - max(loop.stats.elapsed_s, 1e-6))
        live.finish()
    atomic_write_text(
        cfg.out_dir / _STATS_FILE, json.dumps(stats.model_dump(), indent=2) + "\n"
    )
    return stats


def exit_code(stats: RunStats) -> int:
    if stats.aborted:
        return EXIT_ABORTED
    if stats.interrupted:
        return EXIT_INTERRUPTED
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--config", type=Path, help="YAML GenerateConfig")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config field (YAML value); repeatable",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config, args.overrides)

    async def _main() -> RunStats:
        if cfg.mode == "rewrite":
            return await generate(cfg, build_rewrite_runner(cfg))
        with build_teacher_runner(cfg) as runner:
            return await generate(cfg, runner)

    stats = asyncio.run(_main())
    logger.info("finished %s", stats.model_dump_json())
    return exit_code(stats)


if __name__ == "__main__":
    sys.exit(main())
