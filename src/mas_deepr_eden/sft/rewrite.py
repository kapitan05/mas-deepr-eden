"""LLM rewrite of DR-Tulu traces into mas-deepr Browser conversations.

Division of labour (the point of this module):

- the teacher LLM only *plans*: it groups the trace's tool steps under 1-4
  sub-questions and writes the Browser's final findings per sub-question
  (prompt: ``prompts/rewrite_drtulu.yaml``, output: ``RewritePlan`` JSON);
- everything the Browser "saw" is filled in deterministically by code from
  the original trace: tool names via ``map_tool``, tool-call arguments are
  the original query/URL, tool outputs are re-rendered from the original
  snippets in mas-deepr's wire format (``json.dumps`` of
  ``[{"title","url","snippet"}]`` -- the exact serialization MAF applies to
  a tool's list return -- or page text for ``fetch_page``).

A plan is rejected (and retried) when it references unknown/duplicate steps
or when a sub-question's findings share too few content tokens with its own
snippets (``grounding_score``). Each SFTRecord is one Browser call:
system (non-compiled browser prompt) + user (sub-question) +
(assistant tool_call, tool output)* + assistant findings.

Logs carry question ids, token counts and latency only -- never prompt text.
"""

import asyncio
import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from functools import cache
from pathlib import Path
from typing import Literal, cast

import yaml
from jinja2 import Environment, StrictUndefined
from mas_deepr.prompts.registry import (  # type: ignore[import-untyped, unused-ignore]
    load_prompt,
)
from pydantic import BaseModel, Field, ValidationError, field_validator
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from mas_deepr_eden.data.decontam import tokenize
from mas_deepr_eden.data.drtulu_sft import DRTULU_SOURCE, DrTuluTrace, ToolStep
from mas_deepr_eden.sft.schema import (
    ChatMessage,
    SFTRecord,
    ToolCall,
    ToolCallFunction,
    ToolSpec,
)
from mas_deepr_eden.sft.tool_schemas import browser_tool_specs, scope_tool_names

logger = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "rewrite_drtulu.yaml"

GooglePolicy = Literal["wikipedia", "web", "auto"]
_SCHOLAR_TOOLS = frozenset({"snippet_search", "search_papers_by_relevance"})
_MIN_CONTENT_TOKEN_LEN = 4


class RewriteConfig(BaseModel):
    """Knobs for one rewrite run (teacher endpoint + mapping policy)."""

    model: str = "openai/gpt-oss-120b"
    base_url: str = "http://localhost:8000/v1"
    api_key_env: str = "TEACHER_API_KEY"  # value read from env, never logged
    # google_search -> wikipedia_search | web_search; "auto" = wikipedia_search
    # when every result URL is on wikipedia.org, else web_search.
    google_policy: GooglePolicy = "auto"
    # mas-deepr tool scope whose schemas go into ``tools``; steps mapped to a
    # tool outside the scope are not offered to the teacher.
    tool_scope: str = "general"
    max_sub_questions: int = 4
    max_steps_per_group: int = 8
    prompt_snippet_chars: int = 500  # teacher-prompt truncation only
    prompt_answer_chars: int = 1500
    fetch_max_chars: int = 8000  # mirrors mas-deepr settings.fetch_max_chars
    min_grounding: float = 0.5
    temperature: float = 0.3
    max_tokens: int = 4096
    use_json_schema: bool = True
    max_attempts: int = 3
    retry_wait_s: float = 2.0


class SubQuestionPlan(BaseModel):
    sub_question: str = Field(min_length=1)
    step_ids: list[int] = Field(min_length=1)
    findings: str = Field(min_length=1)


class RewritePlan(BaseModel):
    """Teacher output, validated before any record is built."""

    sub_questions: list[SubQuestionPlan] = Field(min_length=1)

    @field_validator("sub_questions")
    @classmethod
    def _no_shared_steps(cls, groups: list[SubQuestionPlan]) -> list[SubQuestionPlan]:
        ids = [i for g in groups for i in g.step_ids]
        if len(ids) != len(set(ids)):
            raise ValueError("a step is used in more than one sub-question")
        return groups


class Completion(BaseModel):
    """One teacher response, provider-agnostic."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class CallUsage(BaseModel):
    """Per-call telemetry (no prompt/response text)."""

    question_id: str
    attempt: int
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    ok: bool
    error: str | None = None


class RewriteOutcome(BaseModel):
    question_id: str
    records: list[SFTRecord] = Field(default_factory=list)
    error: str | None = None
    attempts: int = 0


class RewriteInvalidError(ValueError):
    """Teacher output failed parsing/validation/grounding (retryable)."""


Messages = list[dict[str, str]]
CompleteFn = Callable[[Messages], Awaitable[Completion]]
UsageHook = Callable[[CallUsage], None]


class _RewritePrompt(BaseModel):
    name: str
    version: str
    system: str
    user: str


@cache
def _prompt() -> _RewritePrompt:
    return _RewritePrompt.model_validate(
        yaml.safe_load(PROMPT_PATH.read_text(encoding="utf-8"))
    )


_JINJA = Environment(
    undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True, autoescape=False
)


# ---------------------------------------------------------------- mapping


def _is_wikipedia(url: str) -> bool:
    return re.match(r"^https?://([\w-]+\.)*wikipedia\.org/", url) is not None


def map_tool(step: ToolStep, google_policy: GooglePolicy = "auto") -> str | None:
    """DR-Tulu tool -> mas-deepr tool name; ``None`` for unknown tools."""
    if step.tool in _SCHOLAR_TOOLS:
        return "semantic_scholar_search"
    if step.tool == "browse_webpage":
        return "fetch_page"
    if step.tool == "google_search":
        if google_policy == "wikipedia":
            return "wikipedia_search"
        if google_policy == "web":
            return "web_search"
        urls = [s.url for s in step.output_snippets if s.url]
        all_wiki = bool(urls) and all(_is_wikipedia(u) for u in urls)
        return "wikipedia_search" if all_wiki else "web_search"
    return None


def tool_arguments(step: ToolStep, tool: str) -> dict[str, str]:
    """Original query (or URL for fetch_page) as the call's arguments."""
    return {"url": step.query} if tool == "fetch_page" else {"query": step.query}


def format_tool_output(step: ToolStep, tool: str, *, fetch_max_chars: int) -> str:
    """mas-deepr-format tool result, rendered from the original snippets."""
    if tool == "fetch_page":
        parts = []
        for s in step.output_snippets:
            head = f"# {s.title}\n\n" if s.title and s.title != s.url else ""
            parts.append(head + s.text)
        return "\n\n".join(parts)[:fetch_max_chars]
    results = [
        {"title": s.title, "url": s.url, "snippet": s.text}
        for s in step.output_snippets
    ]
    return json.dumps(results)  # MAF default: ensure_ascii=True


def grounding_score(findings: str, sources: Sequence[str]) -> float:
    """Share of the findings' content tokens that occur in ``sources``."""
    vocab = {t for src in sources for t in tokenize(src)}
    content = [t for t in tokenize(findings) if len(t) >= _MIN_CONTENT_TOKEN_LEN]
    if not content:
        return 0.0
    return sum(t in vocab for t in content) / len(content)


# ------------------------------------------------------------- planning


class _OfferedStep(BaseModel):
    step_id: int
    tool: str  # mapped mas-deepr tool
    step: ToolStep


def offered_steps(trace: DrTuluTrace, config: RewriteConfig) -> list[_OfferedStep]:
    """Tool steps the teacher may use: have snippets, map into the scope."""
    allowed = set(scope_tool_names(config.tool_scope))
    offered = []
    for i, step in enumerate(trace.tool_steps):
        tool = map_tool(step, config.google_policy)
        if tool in allowed and step.output_snippets and step.query:
            offered.append(_OfferedStep(step_id=i, tool=tool, step=step))
    return offered


def build_messages(
    trace: DrTuluTrace, offered: Sequence[_OfferedStep], config: RewriteConfig
) -> Messages:
    """Teacher chat messages, rendered from the YAML templates."""
    prompt = _prompt()
    n = config.prompt_snippet_chars
    steps = [
        {
            "step_id": o.step_id,
            "tool": o.tool,
            "query": o.step.query,
            "snippets": [
                {"title": s.title, "url": s.url, "text": s.text[:n]}
                for s in o.step.output_snippets
            ],
        }
        for o in offered
    ]
    limits = {
        "max_sub_questions": config.max_sub_questions,
        "max_steps_per_group": config.max_steps_per_group,
    }
    return [
        {"role": "system", "content": _JINJA.from_string(prompt.system).render(limits)},
        {
            "role": "user",
            "content": _JINJA.from_string(prompt.user).render(
                question=trace.question,
                steps=steps,
                answer=trace.answer_plain[: config.prompt_answer_chars],
            ),
        },
    ]


def parse_plan(content: str) -> RewritePlan:
    """Parse teacher JSON (tolerates code fences / leading prose)."""
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end <= start:
        raise RewriteInvalidError("no JSON object in teacher output")
    try:
        return RewritePlan.model_validate_json(content[start : end + 1])
    except ValidationError as e:
        raise RewriteInvalidError(f"invalid plan: {e.error_count()} errors") from e


def validate_plan(
    plan: RewritePlan, offered: Sequence[_OfferedStep], config: RewriteConfig
) -> list[float]:
    """Structural + grounding checks; returns per-group grounding scores."""
    if len(plan.sub_questions) > config.max_sub_questions:
        raise RewriteInvalidError("too many sub-questions")
    by_id = {o.step_id: o for o in offered}
    scores = []
    for group in plan.sub_questions:
        if len(group.step_ids) > config.max_steps_per_group:
            raise RewriteInvalidError("too many steps in a sub-question")
        unknown = [i for i in group.step_ids if i not in by_id]
        if unknown:
            raise RewriteInvalidError(f"unknown step ids {unknown}")
        sources = [
            f"{s.title} {s.url} {s.text}"
            for i in group.step_ids
            for s in by_id[i].step.output_snippets
        ]
        score = grounding_score(group.findings, sources)
        if score < config.min_grounding:
            raise RewriteInvalidError(f"ungrounded findings ({score:.2f})")
        scores.append(score)
    return scores


def _call_id(question_id: str, group: int, step_id: int) -> str:
    digest = hashlib.sha1(f"{question_id}:{group}:{step_id}".encode()).hexdigest()
    return f"call_{digest[:24]}"


def browser_system_prompt() -> str:
    """Non-compiled mas-deepr Browser instructions (no embedded demos)."""
    return str(load_prompt("browser", prefer_compiled=False).instructions)


def build_records(
    trace: DrTuluTrace,
    plan: RewritePlan,
    offered: Sequence[_OfferedStep],
    config: RewriteConfig,
    *,
    scores: Sequence[float],
    tools: list[ToolSpec],
    system_prompt: str,
) -> list[SFTRecord]:
    """One Browser SFTRecord per sub-question of a validated plan."""
    by_id = {o.step_id: o for o in offered}
    records = []
    for g, (group, score) in enumerate(zip(plan.sub_questions, scores, strict=True)):
        messages = [
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=group.sub_question.strip()),
        ]
        for step_id in sorted(group.step_ids):
            o = by_id[step_id]
            call_id = _call_id(trace.question_id, g, step_id)
            args = json.dumps(tool_arguments(o.step, o.tool))
            messages.append(
                ChatMessage(
                    role="assistant",
                    tool_calls=[
                        ToolCall(
                            id=call_id,
                            function=ToolCallFunction(name=o.tool, arguments=args),
                        )
                    ],
                )
            )
            output = format_tool_output(
                o.step, o.tool, fetch_max_chars=config.fetch_max_chars
            )
            messages.append(
                ChatMessage(role="tool", tool_call_id=call_id, content=output)
            )
        messages.append(ChatMessage(role="assistant", content=group.findings.strip()))
        records.append(
            SFTRecord(
                record_id=f"{trace.question_id}:browser:{g}",
                question_id=trace.question_id,
                source=DRTULU_SOURCE,
                role="browser",
                origin="rewrite",
                messages=messages,
                tools=tools,
                teacher_model=config.model,
                metadata={
                    "row_index": trace.row_index,
                    "drtulu_source": trace.drtulu_source,
                    "drtulu_type": trace.drtulu_type,
                    "kind": trace.kind,
                    "sub_question_index": g,
                    "step_ids": sorted(group.step_ids),
                    "drtulu_tools": [by_id[i].step.tool for i in group.step_ids],
                    "grounding": round(score, 4),
                    "google_policy": config.google_policy,
                    "tool_scope": config.tool_scope,
                    "prompt_version": _prompt().version,
                },
            )
        )
    return records


# --------------------------------------------------------------- client


def openai_completer(config: RewriteConfig) -> CompleteFn:
    """``CompleteFn`` over an OpenAI-compatible endpoint (vLLM teacher)."""
    from openai import AsyncOpenAI, omit
    from openai.types.chat import ChatCompletionMessageParam
    from openai.types.shared_params import ResponseFormatJSONSchema

    client = AsyncOpenAI(
        base_url=config.base_url,
        api_key=os.environ.get(config.api_key_env, "EMPTY"),
        max_retries=0,  # retries are ours (tenacity), so they are counted
    )
    schema_format: ResponseFormatJSONSchema = {
        "type": "json_schema",
        "json_schema": {
            "name": "rewrite_plan",
            "schema": RewritePlan.model_json_schema(),
        },
    }

    async def complete(messages: Messages) -> Completion:
        resp = await client.chat.completions.create(
            model=config.model,
            messages=cast(list[ChatCompletionMessageParam], messages),
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            response_format=schema_format if config.use_json_schema else omit,
        )
        usage = resp.usage
        return Completion(
            content=resp.choices[0].message.content or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )

    return complete


def _retryable_api_errors() -> tuple[type[BaseException], ...]:
    try:
        import openai
    except ImportError:
        return ()
    return (
        openai.APIConnectionError,
        openai.APITimeoutError,
        openai.RateLimitError,
        openai.InternalServerError,
    )


class DrTuluRewriter:
    """Rewrites parsed traces into Browser ``SFTRecord``s via a teacher."""

    def __init__(
        self,
        complete: CompleteFn,
        config: RewriteConfig | None = None,
        *,
        on_usage: UsageHook | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.complete = complete
        self.config = config or RewriteConfig()
        self.on_usage = on_usage
        self.system_prompt = system_prompt or browser_system_prompt()
        self.tools = browser_tool_specs(scope_tool_names(self.config.tool_scope))

    def _record_usage(self, usage: CallUsage) -> None:
        logger.info(
            "rewrite call qid=%s attempt=%d ok=%s prompt_tokens=%d "
            "completion_tokens=%d latency_s=%.2f",
            usage.question_id,
            usage.attempt,
            usage.ok,
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.latency_s,
        )
        if self.on_usage is not None:
            self.on_usage(usage)

    async def _attempt(
        self, trace: DrTuluTrace, offered: list[_OfferedStep], attempt: int
    ) -> list[SFTRecord]:
        t0 = time.perf_counter()
        completion = Completion(content="")
        error: str | None = None
        try:
            completion = await self.complete(
                build_messages(trace, offered, self.config)
            )
            plan = parse_plan(completion.content)
            scores = validate_plan(plan, offered, self.config)
            return build_records(
                trace,
                plan,
                offered,
                self.config,
                scores=scores,
                tools=self.tools,
                system_prompt=self.system_prompt,
            )
        except Exception as e:
            error = type(e).__name__
            raise
        finally:
            self._record_usage(
                CallUsage(
                    question_id=trace.question_id,
                    attempt=attempt,
                    model=self.config.model,
                    prompt_tokens=completion.prompt_tokens,
                    completion_tokens=completion.completion_tokens,
                    latency_s=time.perf_counter() - t0,
                    ok=error is None,
                    error=error,
                )
            )

    async def rewrite(self, trace: DrTuluTrace) -> RewriteOutcome:
        """Plan + validate + build; never raises (errors go to ``error``)."""
        outcome = RewriteOutcome(question_id=trace.question_id)
        offered = offered_steps(trace, self.config)
        if not offered:
            outcome.error = "no usable tool steps"
            return outcome
        retrying = AsyncRetrying(
            retry=retry_if_exception_type(
                (RewriteInvalidError, *_retryable_api_errors())
            ),
            stop=stop_after_attempt(self.config.max_attempts),
            wait=wait_exponential(multiplier=self.config.retry_wait_s, max=30),
            reraise=True,
        )
        try:
            async for attempt in retrying:
                with attempt:
                    n = attempt.retry_state.attempt_number
                    outcome.attempts = n
                    outcome.records = await self._attempt(trace, offered, n)
        except Exception as e:
            outcome.error = f"{type(e).__name__}: {e}"[:300]
        return outcome

    async def rewrite_many(
        self, traces: Sequence[DrTuluTrace], *, concurrency: int = 8
    ) -> list[RewriteOutcome]:
        """Rewrite ``traces`` concurrently, results in input order."""
        semaphore = asyncio.Semaphore(concurrency)

        async def one(trace: DrTuluTrace) -> RewriteOutcome:
            async with semaphore:
                return await self.rewrite(trace)

        return list(await asyncio.gather(*(one(t) for t in traces)))
