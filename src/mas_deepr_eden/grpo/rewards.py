"""Phased DR-Tulu RLER reward engine for multi-agent GRPO (Milestone 3.2).

Implements both training stages on top of a clean, provider-agnostic async
OpenAI-compatible judge client (default: ``gpt-6-luna``):

- **Stage 1 (`stage1` — verifiable short-form + deterministic gates, $0 default):**
  Exact-match / token-F1 on ``FINAL ANSWER:`` (optional cheap semantic judge on
  near-misses ``0.4 <= F1 < 0.9``) plus deterministic format, tool-validity,
  and URL-grounding gates.
- **Stage 2 (`stage2` — mixed short-form + DR-Tulu Evolving Rubrics / RLER):**
  Faithful to ``rlresearch/dr-tulu`` & ``allenai/open-instruct/open_instruct/rubrics``
  (arXiv:2511.19399):
  1. Per-question ``RubricBuffer`` tracking ``persistent``, ``active``, and
     ``inactive`` rubrics (serialized atomically across 24h checkpoints).
  2. Group-level evolving rubric generation (``INSTANCE_WISE_RUBRIC_GENERATION_PROMPT``)
     producing discriminative positive (``+1.0``) and negative (``-1.0``) criteria
     without mirroring or duplicating existing rubrics.
  3. 0-2 rubric scoring normalized to ``[0, 1]`` (batched per rollout by default
     for ~8x lower latency/cost, with automatic per-criterion fallback on parse
     failure) + SQLite WAL response cache.
  4. DR-Tulu zero-variance pruning (saturated active criteria move to ``inactive``)
     and FIFO ``max_active_rubrics`` cap.
  5. 50/50 normalized weighting between persistent and active evolving rubric
     scores (``docs/plan/fix-plan.md`` #12), gated by deterministic URL
     grounding so the policy cannot hallucinate citations to game the judge.

Reasoning-model API compatibility (``gpt-6-luna``, ``gpt-5-nano``, ``o1/o3/o4``):
automatically sends ``max_completion_tokens`` + ``reasoning_effort`` and omits
``temperature`` (preventing HTTP 400 validation errors), while non-reasoning
models (``gpt-4.1-nano``, ``gemini-2.5-flash-lite``, local vLLM) receive
``temperature=0.0`` + ``max_tokens``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from mas_deepr.evals.graders import (  # type: ignore[import-untyped, unused-ignore]
    best_f1,
    exact_match,
    extract_final_answer,
)
from pydantic import BaseModel, ConfigDict, Field
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from mas_deepr_eden.sft.grounding import urls_in
from mas_deepr_eden.sft.schema import AnswerKind, PromptItem

logger = logging.getLogger(__name__)

Stage = Literal["stage1", "stage2"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high"]

# Pricing in USD per 1M tokens: (input, cached_input, output).
MODEL_PRICING_PER_MTOK: dict[str, tuple[float, float, float]] = {
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-5-nano": (0.05, 0.01, 0.40),
    "gpt-5-mini": (0.25, 0.03, 2.00),
    "gpt-4.1-nano": (0.10, 0.025, 0.40),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gemini-2.5-flash-lite": (0.10, 0.01, 0.40),
    # user 2026-12-28: stage-2 judge; no cache discount assumed (cost cap side)
    "gemini-3.1-flash-lite": (0.25, 0.25, 1.50),
    "gemini-2.5-flash": (0.30, 0.03, 2.50),
}

_REASONING_PREFIXES = ("gpt-6", "gpt-5", "o1", "o3", "o4")
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_RAW_TOOL_CALL_RE = re.compile(r"<tool_call>|<\|call\|>|to=functions\.", re.IGNORECASE)
_FINAL_ANSWER_RE = re.compile(r"FINAL\s+ANSWER\s*:", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Official DR-Tulu / open-instruct Evolving Rubric Prompts
# ---------------------------------------------------------------------------

# DR-Tulu RLER (paper fork dr-tulu/rl/open-instruct, search_rewards/utils/
# rubric_utils.py), copied verbatim. Only change: their scoring string is a
# plain (not f-) string, so it sends '{{"score": x}}'; we send '{"score": x}'.
RUBRIC_SCORING_PROMPT = (
    "You will be given a question someone asked (in <question></question> tags) "
    "and the corresponding response (in <response></response> tags) given to them "
    "by an assistant.  You will then be given a specific criterion of the response "
    "to evaluate (in <criterion></criterion> tags).\n"
    "Return a score on a scale of 0 to 2 indicating how appropriate the response "
    "is based on the given criterion. Judge only the specified aspect(s), not any "
    'other qualities of the answer.  Output JSON in the format: {"score": x}.'
)

# Ours, for negative (weight < 0) rubrics only. DR-Tulu scores them with the
# prompt above and weight -1. Measured 2026-12-29 with gemini-3.1-flash-lite:
# that prompt reads a pitfall as "how appropriate" (clean answer -> 2, answer
# with the pitfall -> 0: 4/4 cases inverted, so weight -1 penalized the clean
# answer). This wording: 6/6 correct; positives unchanged (verbatim, 3/3).
NEGATIVE_RUBRIC_SCORING_PROMPT = (
    "You will be given a question someone asked (in <question></question> tags) "
    "and the corresponding response (in <response></response> tags) given to them "
    "by an assistant.  You will then be given a specific pitfall criterion (in "
    "<criterion></criterion> tags): it describes a mistake or undesirable property "
    "that a response may have.\n"
    "Return a score on a scale of 0 to 2 indicating how strongly the response "
    "exhibits that pitfall (0 = not at all, 1 = partially, 2 = clearly). Judge "
    "only the specified aspect(s), not any other qualities of the answer.  "
    'Output JSON in the format: {"score": x}.'
)

# Ours: all criteria of one response in one call (cost: per-criterion calls as
# in DR-Tulu would be ~$90 for stage 2 vs the $50 cap). Same two scales as the
# two prompts above; each criterion line carries its polarity tag.
BATCH_RUBRIC_SCORING_PROMPT = (
    "You will be given a question someone asked (in <question></question> tags), "
    "the corresponding response (in <response></response> tags) given to them by "
    "an assistant, and a numbered list of criteria (in <criteria></criteria> "
    "tags). Each criterion is tagged [desired] (a property of a good response) or "
    "[pitfall] (a mistake or undesirable property a response may have).\n"
    "For each [desired] criterion, return a score on a scale of 0 to 2 indicating "
    "how appropriate the response is based on that criterion. For each [pitfall] "
    "criterion, return a score on a scale of 0 to 2 indicating how strongly the "
    "response exhibits that pitfall (0 = not at all, 1 = partially, 2 = clearly). "
    "Judge each criterion independently and only on the specified aspect(s), not "
    "any other qualities of the answer.\n"
    'Output ONLY valid JSON: {"scores": [{"index": 0, "score": x}, ...]}.'
)

# DR-Tulu verbatim; sent as the whole user message (no system prompt) followed
# by "Question: ...\n\nResponses:\nResponse 1:\n...\n\n" and
# "\n\nExisting Rubrics:\n<json of the active rubrics>".
INSTANCE_WISE_RUBRIC_GENERATION_PROMPT = (
    "\n"
    "You are an expert evaluator generating adaptive rubrics to assess "
    "model responses.\n"
    "\n"
    "## Task\n"
    "Identify the most discriminative criteria that distinguish "
    "high-quality from low-quality answers. Capture subtle quality "
    "differences that existing rubrics miss.\n"
    "\n"
    "## Output Components\n"
    "- **Description**: Detailed, specific description of what makes a "
    "response excellent/problematic\n"
    "- **Title**: Concise abstract label (general, not question-specific)\n"
    "\n"
    "## Categories\n"
    "1. **Positive Rubrics**: Excellence indicators distinguishing "
    "superior responses\n"
    "2. **Negative Rubrics**: Critical flaws definitively degrading quality\n"
    "\n"
    "## Core Guidelines\n"
    "\n"
    "### 1. Discriminative Power\n"
    "- Focus ONLY on criteria meaningfully separating quality levels\n"
    "- Each rubric must distinguish between otherwise similar responses\n"
    "- Exclude generic criteria applying equally to all responses\n"
    "\n"
    "### 2. Novelty & Non-Redundancy\n"
    "With existing/ground truth rubrics:\n"
    "- Never duplicate overlapping rubrics in meaning/scope\n"
    "- Identify uncovered quality dimensions\n"
    "- Add granular criteria if existing ones are broad\n"
    "- Return empty lists if existing rubrics are comprehensive\n"
    "\n"
    "### 3. Avoid Mirror Rubrics\n"
    "Never create positive/negative versions of same criterion:\n"
    '- ❌ "Provides clear explanations" + "Lacks clear explanations"\n'
    "- ✅ Choose only the more discriminative direction\n"
    "\n"
    "### 4. Conservative Negative Rubrics\n"
    "- Identify clear failure modes, not absence of excellence\n"
    "- Response penalized if it exhibits ANY negative rubric behavior\n"
    "- Focus on active mistakes vs missing features\n"
    "\n"
    "## Selection Strategy\n"
    "\n"
    "### Quantity: 1-5 total rubrics (fewer high-quality > many generic)\n"
    "\n"
    "### Distribution Based on Response Patterns:\n"
    "- **More positive**: Responses lack sophistication but avoid "
    "major errors\n"
    "- **More negative**: Systematic failure patterns present\n"
    "- **Balanced**: Both excellence gaps and failure modes exist\n"
    "- **Empty lists**: Existing rubrics already comprehensive\n"
    "\n"
    "## Analysis Process\n"
    "1. Group responses by quality level\n"
    "2. Find factors separating higher/lower clusters\n"
    "3. Check if factors covered by existing rubrics\n"
    "4. Select criteria with highest discriminative value\n"
    "\n"
    "## Output Format\n"
    "```json\n"
    "{\n"
    '  "question": "<original question verbatim>",\n'
    '  "positive_rubrics": [\n'
    '    {"description": "<detailed excellence description>", "title": '
    '"<abstract label>"}\n'
    "  ],\n"
    '  "negative_rubrics": [\n'
    '    {"description": "<detailed failure description>", "title": '
    '"<abstract label>"}\n'
    "  ]\n"
    "}\n"
    "```\n"
    "\n"
    "## Examples\n"
    "\n"
    "**Positive:**\n"
    "```json\n"
    '{"description": "Anticipates and addresses potential edge cases '
    "or exceptions to the main solution, demonstrating thorough "
    'problem understanding", "title": "Edge Case Handling"}\n'
    "```\n"
    "\n"
    "**Negative:**\n"
    "```json\n"
    '{"description": "Conflates correlation with causation when '
    'interpreting data or making recommendations", "title": "Causal '
    'Misattribution"}\n'
    "```\n"
    "\n"
    "## Inputs\n"
    "1. **Question**: Original question being answered\n"
    "2. **Responses**: Multiple model responses (Response 1, Response "
    "2, etc.)\n"
    "3. **Existing Rubrics** (optional): Previously generated/ground "
    "truth rubrics\n"
    "\n"
    "## Critical Reminders\n"
    "- Each rubric must distinguish between actual provided responses\n"
    "- Exclude rubrics applying equally to all responses\n"
    "- Prefer empty lists over redundancy when existing rubrics are "
    "comprehensive\n"
    "- Focus on observable, objective, actionable criteria\n"
    "- Quality over quantity: 2 excellent rubrics > 5 mediocre ones\n"
    "\n"
    "Generate only the most impactful, non-redundant rubrics revealing "
    "meaningful quality differences.\n"
)

SHORT_SEMANTIC_JUDGE_PROMPT = (
    "You are grading a short factual answer against a gold reference answer. "
    "Decide if the candidate answer is semantically equivalent to the gold answer "
    "(ignoring minor phrasing, formatting, unit spelling, or extra precision that "
    "does not contradict the gold answer).\n"
    'Output ONLY valid JSON: {"equivalent": true} or {"equivalent": false}.'
)


# ---------------------------------------------------------------------------
# Pure Helpers (JSON extraction, reasoning model detection, pricing)
# ---------------------------------------------------------------------------


def is_reasoning_model(model: str) -> bool:
    """True for OpenAI reasoning models using max_completion_tokens + effort."""
    bare = model.rsplit("/", 1)[-1].strip().lower()
    return bare.startswith(_REASONING_PREFIXES)


def pricing_for_model(model: str) -> tuple[float, float, float]:
    bare = model.rsplit("/", 1)[-1].strip().lower()
    for key, prices in MODEL_PRICING_PER_MTOK.items():
        if bare == key or bare.startswith(f"{key}-"):
            return prices
    return (0.0, 0.0, 0.0)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object using JSONDecoder.raw_decode (no greedy regex)."""
    if not text:
        return None
    candidates: list[str] = [m.group(1) for m in _FENCE_RE.finditer(text)]
    candidates.append(text)
    decoder = json.JSONDecoder()
    for blob in candidates:
        pos = 0
        while True:
            idx = blob.find("{", pos)
            if idx == -1:
                break
            try:
                obj, _ = decoder.raw_decode(blob, idx)
            except json.JSONDecodeError:
                pos = idx + 1
                continue
            if isinstance(obj, dict):
                return obj
            pos = idx + 1
    return None


def _is_transient_exc(exc: BaseException) -> bool:
    msg = str(exc).lower()
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status in (408, 409, 429, 500, 502, 503, 504):
        return True
    return any(
        needle in msg
        for needle in (
            "rate limit",
            "429",
            "timeout",
            "timed out",
            "connection",
            "temporarily unavailable",
            "502",
            "503",
            "504",
            "overloaded",
        )
    )


# ---------------------------------------------------------------------------
# Judge Client & SQLite Cache
# ---------------------------------------------------------------------------


class JudgeConfig(BaseModel):
    """Configuration for the OpenAI-compatible GRPO reward judge."""

    model_config = ConfigDict(extra="forbid")

    model: str = "gpt-6-luna"
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    reasoning_effort: ReasoningEffort = "low"
    generation_reasoning_effort: ReasoningEffort = "low"
    max_completion_tokens: int = 2048
    temperature: float = 0.0  # applied to non-reasoning models only
    timeout_s: float = 60.0
    max_concurrency: int = 32
    max_retries: int = 4
    cache_path: Path | None = None
    input_price_per_mtok: float | None = None
    cached_input_price_per_mtok: float | None = None
    output_price_per_mtok: float | None = None

    def effective_prices(self) -> tuple[float, float, float]:
        p_in, p_cached, p_out = pricing_for_model(self.model)
        return (
            p_in if self.input_price_per_mtok is None else self.input_price_per_mtok,
            p_cached
            if self.cached_input_price_per_mtok is None
            else self.cached_input_price_per_mtok,
            p_out if self.output_price_per_mtok is None else self.output_price_per_mtok,
        )


@dataclass
class JudgeTelemetry:
    calls: int = 0
    cache_hits: int = 0
    errors: int = 0
    parse_failures: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    total_latency_s: float = 0.0

    def snapshot(self) -> dict[str, float]:
        total_reqs = self.calls + self.cache_hits
        return {
            "judge/calls": float(self.calls),
            "judge/cache_hits": float(self.cache_hits),
            "judge/cache_hit_pct": round(100.0 * self.cache_hits / total_reqs, 2)
            if total_reqs
            else 0.0,
            "judge/errors": float(self.errors),
            "judge/parse_failures": float(self.parse_failures),
            "judge/input_tokens": float(self.input_tokens),
            "judge/cached_input_tokens": float(self.cached_input_tokens),
            "judge/output_tokens": float(self.output_tokens),
            "judge/cost_usd": round(self.cost_usd, 6),
            "judge/latency_s_mean": round(self.total_latency_s / self.calls, 3)
            if self.calls
            else 0.0,
        }


class JudgeCache:
    """Persistent SQLite WAL cache for judge responses (resumable across jobs)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), timeout=30.0)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS judge_cache ("
            "  cache_key TEXT PRIMARY KEY,"
            "  response TEXT NOT NULL,"
            "  created_at REAL NOT NULL"
            ")"
        )
        self._conn.commit()

    @staticmethod
    def make_key(model: str, effort: str, system_prompt: str, user_prompt: str) -> str:
        payload = f"{model}\0{effort}\0{system_prompt}\0{user_prompt}".encode()
        return hashlib.sha256(payload).hexdigest()

    def get(self, key: str) -> str | None:
        row = self._conn.execute(
            "SELECT response FROM judge_cache WHERE cache_key = ?", (key,)
        ).fetchone()
        return str(row[0]) if row else None

    def put(self, key: str, response: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO judge_cache (cache_key, response, created_at) "
            "VALUES (?, ?, ?)",
            (key, response, time.time()),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


class AsyncJudgeBackend(Protocol):
    """Minimal async judge protocol (satisfied by OpenAIJudgeClient & test doubles)."""

    telemetry: JudgeTelemetry

    async def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> str: ...


def build_chat_completion_kwargs(
    config: JudgeConfig,
    *,
    system_prompt: str,
    user_prompt: str,
    reasoning_effort: ReasoningEffort | None = None,
) -> dict[str, Any]:
    """Build Chat Completions kwargs for both reasoning and standard models."""
    kwargs: dict[str, Any] = {
        "model": config.model,
        "messages": (
            [{"role": "system", "content": system_prompt}] if system_prompt else []
        )
        + [{"role": "user", "content": user_prompt}],
    }
    if is_reasoning_model(config.model):
        kwargs["max_completion_tokens"] = config.max_completion_tokens
        effort = reasoning_effort or config.reasoning_effort
        if effort:
            kwargs["reasoning_effort"] = effort
        # Reasoning models (gpt-6-luna, gpt-5-nano, o-series) reject temperature.
    else:
        kwargs["max_tokens"] = config.max_completion_tokens
        kwargs["temperature"] = config.temperature
    return kwargs


def _parse_single_score(raw: str) -> float | None:
    """Parse ``{"score": 0..2}`` -> normalized ``[0.0, 1.0]``, or ``None``."""
    obj = extract_json_object(raw)
    if obj is None or "score" not in obj:
        return None
    val = obj["score"]
    if isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return max(0.0, min(1.0, num / 2.0))


def _parse_batch_scores(raw: str, expected_count: int) -> list[float] | None:
    """Parse ``{"scores": [{"index": i, "score": x}, ...]}`` for all criteria."""
    obj = extract_json_object(raw)
    items = obj.get("scores") if isinstance(obj, dict) else None
    if not isinstance(items, list):
        return None
    by_idx: dict[int, float] = {}
    for entry in items:
        if not (isinstance(entry, dict) and "index" in entry and "score" in entry):
            continue
        raw_idx, raw_score = entry["index"], entry["score"]
        if isinstance(raw_idx, bool) or isinstance(raw_score, bool):
            continue
        try:
            idx = int(raw_idx)
            num = float(raw_score)
        except (TypeError, ValueError):
            continue
        if math.isnan(num) or math.isinf(num):
            continue
        if 0 <= idx < expected_count:
            by_idx[idx] = max(0.0, min(1.0, num / 2.0))
    if len(by_idx) != expected_count:
        return None
    return [by_idx[i] for i in range(expected_count)]


def _parse_semantic_equiv(raw: str) -> bool | None:
    """Parse ``{"equivalent": true|false}`` -> ``bool``, or ``None``."""
    obj = extract_json_object(raw)
    if obj is None or not isinstance(obj.get("equivalent"), bool):
        return None
    return bool(obj["equivalent"])


def _parse_evolving_rubrics(
    raw: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Parse evolving-rubric generation JSON object, or ``None``."""
    obj = extract_json_object(raw)
    if not isinstance(obj, dict):
        return None
    pos = obj.get("positive_rubrics")
    neg = obj.get("negative_rubrics")
    if pos is not None and not isinstance(pos, list):
        return None
    if neg is not None and not isinstance(neg, list):
        return None
    if pos is None and neg is None:
        return None
    return (
        [r for r in (pos or []) if isinstance(r, dict)],
        [r for r in (neg or []) if isinstance(r, dict)],
    )


def _default_cache_validator(system_prompt: str, raw: str) -> bool:
    """Only cache responses that match the prompt's expected parsed schema."""
    if system_prompt in (RUBRIC_SCORING_PROMPT, NEGATIVE_RUBRIC_SCORING_PROMPT):
        return _parse_single_score(raw) is not None
    if system_prompt == SHORT_SEMANTIC_JUDGE_PROMPT:
        return _parse_semantic_equiv(raw) is not None
    if system_prompt == "":  # DR-Tulu rubric generation: one user message
        return _parse_evolving_rubrics(raw) is not None
    if system_prompt == BATCH_RUBRIC_SCORING_PROMPT:
        obj = extract_json_object(raw)
        items = obj.get("scores") if isinstance(obj, dict) else None
        if not isinstance(items, list) or not items:
            return False
        return _parse_batch_scores(raw, len(items)) is not None
    return _parse_single_score(raw) is not None


class OpenAIJudgeClient:
    """Async OpenAI-compatible judge with caching, pacing, retries & cost tracking."""

    def __init__(self, config: JudgeConfig) -> None:
        from openai import AsyncOpenAI

        self.config = config
        api_key = os.environ.get(config.api_key_env, "")
        if not api_key and not config.base_url:
            raise RuntimeError(
                f"Judge API key env var {config.api_key_env!r} is not set"
            )
        self._client = AsyncOpenAI(
            api_key=api_key or "EMPTY",
            base_url=config.base_url,
            timeout=config.timeout_s,
            max_retries=0,  # retries handled by tenacity below
        )
        self._sem = asyncio.Semaphore(max(1, config.max_concurrency))
        self._cache = JudgeCache(config.cache_path) if config.cache_path else None
        self.telemetry = JudgeTelemetry()

    async def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        reasoning_effort: ReasoningEffort | None = None,
        cache_validator: Callable[[str], bool] | None = None,
    ) -> str:
        validator = cache_validator or (
            lambda raw: _default_cache_validator(system_prompt, raw)
        )
        eff = (
            (reasoning_effort or self.config.reasoning_effort)
            if is_reasoning_model(self.config.model)
            else ""
        )
        cache_key = (
            JudgeCache.make_key(self.config.model, eff, system_prompt, user_prompt)
            if self._cache
            else None
        )
        if self._cache and cache_key:
            cached = self._cache.get(cache_key)
            if cached is not None and validator(cached):
                self.telemetry.cache_hits += 1
                return cached

        kwargs = build_chat_completion_kwargs(
            self.config,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            reasoning_effort=reasoning_effort,
        )
        t0 = time.monotonic()
        try:
            async for attempt in AsyncRetrying(
                retry=retry_if_exception(_is_transient_exc),
                stop=stop_after_attempt(max(1, self.config.max_retries)),
                wait=wait_exponential_jitter(initial=1.0, max=30.0),
                reraise=True,
            ):
                with attempt:
                    async with self._sem:
                        resp = await self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            self.telemetry.errors += 1
            logger.warning("judge call failed (%s): %s", self.config.model, exc)
            raise

        latency = time.monotonic() - t0
        self.telemetry.calls += 1
        self.telemetry.total_latency_s += latency

        usage = getattr(resp, "usage", None)
        if usage is not None:
            p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            details = getattr(usage, "prompt_tokens_details", None)
            cached_tok = (
                int(getattr(details, "cached_tokens", 0) or 0) if details else 0
            )
            uncached_tok = max(0, p_tok - cached_tok)
            p_in, p_cached, p_out = self.config.effective_prices()
            self.telemetry.input_tokens += p_tok
            self.telemetry.cached_input_tokens += cached_tok
            self.telemetry.output_tokens += c_tok
            self.telemetry.cost_usd += (
                uncached_tok * p_in + cached_tok * p_cached + c_tok * p_out
            ) / 1_000_000.0

        content = ""
        if resp.choices:
            content = str(resp.choices[0].message.content or "")
        # Only cache responses that actually parse into valid judge outputs.
        if self._cache and cache_key and content and validator(content):
            self._cache.put(cache_key, content)
        return content

    async def close(self) -> None:
        await self._client.close()
        if self._cache:
            self._cache.close()


# ---------------------------------------------------------------------------
# DR-Tulu Persistent + Evolving Rubric Buffer (RLER)
# ---------------------------------------------------------------------------


class RubricSpec(BaseModel):
    """One rubric criterion stored in the evolving rubric buffer."""

    description: str
    weight: float = 1.0
    title: str = ""
    origin: Literal["persistent", "evolving"] = "persistent"
    created_step: int = 0
    rubric_id: str = ""

    def ensure_id(self, question_id: str) -> RubricSpec:
        if self.rubric_id:
            return self
        norm = " ".join(self.description.lower().split())
        digest = hashlib.sha256(f"{question_id}||{norm}".encode()).hexdigest()[:12]
        return self.model_copy(update={"rubric_id": digest})


class QueryRubricState(BaseModel):
    """Per-question DR-Tulu buffer: persistent + active + inactive rubrics."""

    question_id: str
    query: str
    persistent: list[RubricSpec] = Field(default_factory=list)
    active: list[RubricSpec] = Field(default_factory=list)
    inactive: list[RubricSpec] = Field(default_factory=list)
    steps_seen: int = 0


class RubricBuffer:
    """Cross-step DR-Tulu evolving rubric buffer with checkpoint persistence."""

    def __init__(self, *, max_active_rubrics: int = 5) -> None:
        self.max_active_rubrics = max(1, max_active_rubrics)
        self.entries: dict[str, QueryRubricState] = {}

    def ensure_query(self, item: PromptItem) -> QueryRubricState:
        state = self.entries.get(item.question_id)
        if state is not None:
            return state
        titles = item.metadata.get("rubric_titles")
        title_list = titles if isinstance(titles, list) else []
        persistent: list[RubricSpec] = []
        for idx, r in enumerate(item.rubrics or []):
            title = str(title_list[idx]) if idx < len(title_list) else ""
            spec = RubricSpec(
                description=r.criterion,
                weight=float(r.weight),
                title=title,
                origin="persistent",
            ).ensure_id(item.question_id)
            persistent.append(spec)
        state = QueryRubricState(
            question_id=item.question_id,
            query=item.prompt,
            persistent=persistent,
        )
        self.entries[item.question_id] = state
        return state

    def existing_rubrics_json(self, question_id: str) -> str:
        """DR-Tulu "Existing Rubrics": json.dumps of the ACTIVE adaptive rubrics
        (their buffer's active_rubrics; ground-truth rubrics are not listed)."""
        state = self.entries.get(question_id)
        active = state.active if state is not None else []
        return json.dumps(
            [
                {"description": r.description, "weight": r.weight, "title": r.title}
                for r in active
            ]
        )

    def add_evolving(
        self,
        question_id: str,
        *,
        positive: Sequence[dict[str, Any]],
        negative: Sequence[dict[str, Any]],
        step: int,
    ) -> tuple[int, int]:
        """Add novel positive (+1.0) and negative (-1.0) rubrics to active, all of
        them (DR-Tulu: the cap applies after scoring, see filter_after_scoring)."""
        state = self.entries[question_id]
        known_ids = {
            r.rubric_id for r in state.persistent + state.active + state.inactive
        }
        added_pos = 0
        added_neg = 0

        for raw in positive:
            desc = str(raw.get("description") or "").strip()
            if not desc:
                continue
            spec = RubricSpec(
                description=desc,
                weight=1.0,
                title=str(raw.get("title") or "").strip(),
                origin="evolving",
                created_step=step,
            ).ensure_id(question_id)
            if spec.rubric_id in known_ids:
                continue
            known_ids.add(spec.rubric_id)
            state.active.append(spec)
            added_pos += 1

        for raw in negative:
            desc = str(raw.get("description") or "").strip()
            if not desc:
                continue
            spec = RubricSpec(
                description=desc,
                weight=-1.0,
                title=str(raw.get("title") or "").strip(),
                origin="evolving",
                created_step=step,
            ).ensure_id(question_id)
            if spec.rubric_id in known_ids:
                continue
            known_ids.add(spec.rubric_id)
            state.active.append(spec)
            added_neg += 1

        state.steps_seen += 1
        return added_pos, added_neg

    def filter_after_scoring(
        self,
        question_id: str,
        scored_active: Sequence[RubricSpec],
        scores_per_rollout: Sequence[Sequence[float]],
    ) -> tuple[list[int], int, int]:
        """DR-Tulu buffer update after the step's scoring: an active rubric with
        zero std over the judged rollouts goes inactive; then, if more than
        max_active stay, only the max_active with the highest std stay (stable
        order). Rubrics added after scored_active was taken are not touched.

        Returns ``(nonzero_std_indices_into_scored_active, n_zero_std, n_capped)``.
        """
        state = self.entries[question_id]
        stds: dict[str, float] = {}
        nonzero: list[int] = []
        for idx, spec in enumerate(scored_active):
            col = [float(row[idx]) for row in scores_per_rollout if idx < len(row)]
            if len(col) < 2:
                nonzero.append(idx)  # no stats (DR-Tulu keeps these)
                continue
            mean = sum(col) / len(col)
            std = (sum((v - mean) ** 2 for v in col) / len(col)) ** 0.5
            if std <= 1e-9:
                stds[spec.rubric_id] = 0.0
            else:
                stds[spec.rubric_id] = std
                nonzero.append(idx)
        zero_ids = {k for k, v in stds.items() if v == 0.0}
        keep = [r for r in state.active if r.rubric_id not in zero_ids]
        dropped = [r for r in state.active if r.rubric_id in zero_ids]
        n_capped = 0
        if len(keep) > self.max_active_rubrics:
            ranked = sorted(
                range(len(keep)),
                key=lambda i: -stds.get(keep[i].rubric_id, float("inf")),
            )
            top = set(ranked[: self.max_active_rubrics])
            capped = [r for i, r in enumerate(keep) if i not in top]
            keep = [r for i, r in enumerate(keep) if i in top]
            dropped.extend(capped)
            n_capped = len(capped)
        state.active = keep
        state.inactive.extend(dropped)
        return nonzero, len(zero_ids), n_capped

    def stats(self) -> dict[str, float]:
        n = len(self.entries)
        if not n:
            return {
                "rubrics/queries": 0.0,
                "rubrics/persistent_total": 0.0,
                "rubrics/active_total": 0.0,
                "rubrics/active_mean": 0.0,
                "rubrics/inactive_total": 0.0,
            }
        pers = sum(len(e.persistent) for e in self.entries.values())
        act = sum(len(e.active) for e in self.entries.values())
        inact = sum(len(e.inactive) for e in self.entries.values())
        return {
            "rubrics/queries": float(n),
            "rubrics/persistent_total": float(pers),
            "rubrics/active_total": float(act),
            "rubrics/active_mean": round(act / n, 2),
            "rubrics/inactive_total": float(inact),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "max_active_rubrics": self.max_active_rubrics,
            "entries": {k: v.model_dump() for k, v in self.entries.items()},
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path, *, max_active_rubrics: int = 5) -> RubricBuffer:
        if not path.is_file():
            return cls(max_active_rubrics=max_active_rubrics)
        raw = json.loads(path.read_text(encoding="utf-8"))
        buf = cls(
            max_active_rubrics=int(raw.get("max_active_rubrics", max_active_rubrics))
        )
        for qid, entry in (raw.get("entries") or {}).items():
            buf.entries[qid] = QueryRubricState.model_validate(entry)
        return buf


# ---------------------------------------------------------------------------
# Scoring Math & Deterministic Grounding / Format Gates
# ---------------------------------------------------------------------------


def weighted_rubric_score(
    rubrics: Sequence[RubricSpec], scores: Sequence[float]
) -> float:
    """DR-Tulu signed weighted average: ``sum(s_i * w_i) / sum(|w_i|)``."""
    total_w = sum(abs(r.weight) for r in rubrics)
    if total_w <= 0.0:
        return 0.0
    total = sum(
        max(0.0, min(1.0, float(s))) * float(r.weight)
        for r, s in zip(rubrics, scores, strict=True)
    )
    return max(-1.0, min(1.0, total / total_w))


def pooled_rubric_score(
    rubrics: Sequence[RubricSpec], scores: Sequence[float]
) -> float:
    """DR-Tulu reward (_compute_rubric_scores_and_reward): persistent and adaptive
    rubrics pooled, ``sum(s_i * w_i) / max(sum of positive w_i, 1)``, s_i in
    [0, 1] (judge 0-2 / 2). Clamped to [-1, 1]."""
    if not rubrics:
        return 0.0
    pos_w = sum(float(r.weight) for r in rubrics if r.weight > 0)
    total = sum(
        max(0.0, min(1.0, float(s))) * float(r.weight)
        for r, s in zip(rubrics, scores, strict=True)
    )
    return max(-1.0, min(1.0, total / max(pos_w, 1.0)))


def combine_persistent_and_evolving(
    *,
    persistent_score: float,
    evolving_score: float,
    has_persistent: bool,
    has_evolving: bool,
    evolving_weight: float = 0.5,
) -> float:
    """50/50 normalized combination (fix-plan.md #12) so scales never collide."""
    if has_persistent and has_evolving:
        w = max(0.0, min(1.0, evolving_weight))
        return (1.0 - w) * persistent_score + w * evolving_score
    if has_persistent:
        return persistent_score
    if has_evolving:
        return evolving_score
    return 0.0


@dataclass
class RolloutInfo:
    """Minimal rollout observation needed for deterministic + rubric scoring."""

    final_answer: str
    shown_urls: set[str] = field(default_factory=set)
    invalid_tool_calls: int = 0
    raw_tool_call_leaks: int = 0
    final_turn_leaks: int = 0
    browser_tool_calls: int = 0
    error: str | None = None


@dataclass
class GateBreakdown:
    missing_final_penalty: float = 0.0
    invalid_tool_penalty: float = 0.0
    raw_leak_penalty: float = 0.0
    unseen_url_penalty: float = 0.0
    unseen_url_count: int = 0
    cited_url_count: int = 0
    grounding_multiplier: float = 1.0

    @property
    def total_penalty(self) -> float:
        return (
            self.missing_final_penalty
            + self.invalid_tool_penalty
            + self.raw_leak_penalty
            + self.unseen_url_penalty
        )


def compute_deterministic_gates(
    rollout: RolloutInfo, *, answer_kind: AnswerKind
) -> GateBreakdown:
    """Zero-cost deterministic format, tool-validity, and URL-grounding gates."""
    ans = rollout.final_answer or ""
    missing_final = 0.0
    if answer_kind == "short_form" and not _FINAL_ANSWER_RE.search(ans):
        missing_final = 0.25

    invalid_pen = 0.15 * min(max(0, rollout.invalid_tool_calls), 2)
    has_leak = rollout.raw_tool_call_leaks > 0 or bool(_RAW_TOOL_CALL_RE.search(ans))
    leak_pen = 0.20 if has_leak else 0.0

    cited = urls_in(ans)
    unseen = cited - rollout.shown_urls if cited else set()
    unseen_pen = 0.25 if unseen else 0.0
    # On long-form tasks, hallucinated citations also halve positive rubric score.
    mult = 0.5 if (answer_kind == "long_form" and unseen) else 1.0

    return GateBreakdown(
        missing_final_penalty=missing_final,
        invalid_tool_penalty=invalid_pen,
        raw_leak_penalty=leak_pen,
        unseen_url_penalty=unseen_pen,
        unseen_url_count=len(unseen),
        cited_url_count=len(cited),
        grounding_multiplier=mult,
    )


def compute_group_advantages(
    rewards: Sequence[float],
    *,
    valid_mask: Sequence[bool] | None = None,
    ngu_floor_eps: float = 0.0,
) -> tuple[list[float], bool]:
    """GRPO group-normalized advantages: ``(r_i - mean) / std`` over valid items.

    Errored or judge-failed rollouts (``valid_mask[i] is False``) are excluded
    from mean/std and receive ``0.0`` advantage. If fewer than 2 valid rollouts
    remain or ``stdev <= 1e-8``, returns all-zero advantages and ``zero_std=True``.
    """
    n = len(rewards)
    mask = [True] * n if valid_mask is None else list(valid_mask)
    if len(mask) != n:
        raise ValueError(f"valid_mask length {len(mask)} != rewards length {n}")
    valid_rewards = [r for r, ok in zip(rewards, mask, strict=True) if ok]
    if len(valid_rewards) < 2:
        return [0.0] * n, True
    mean = statistics.fmean(valid_rewards)
    stdev = statistics.pstdev(valid_rewards)
    if stdev <= 1e-8:
        if ngu_floor_eps > 0.0:
            return [0.0] * n, True
        return [0.0] * n, True
    advantages = [
        (r - mean) / stdev if ok else 0.0 for r, ok in zip(rewards, mask, strict=True)
    ]
    return advantages, False


# ---------------------------------------------------------------------------
# Phased Reward Engine
# ---------------------------------------------------------------------------


class RewardConfig(BaseModel):
    """Hyperparameters for Stage 1 & Stage 2 GRPO rewards."""

    model_config = ConfigDict(extra="forbid")

    stage: Stage = "stage1"
    evolving_rubrics: bool = True
    # pooled = DR-Tulu (one weighted sum over persistent + adaptive rubrics);
    # split = ours before 12-29 (50/50 of the two normalized scores)
    rubric_combine: Literal["pooled", "split"] = "pooled"
    evolving_weight: float = 0.5  # split only
    max_active_rubrics: int = 5
    # None = full answers to the rubric generator (DR-Tulu use_full_responses)
    answer_word_limit: int | None = None
    # True: one judge call per response (all criteria); False: DR-Tulu, one per
    # criterion (~5x the cost; stage 2 would pass the $50 cap)
    batch_rubrics: bool = True
    # negative rubrics scored with NEGATIVE_RUBRIC_SCORING_PROMPT (see there)
    pitfall_prompt: bool = True
    short_f1_full_threshold: float = 0.9
    short_f1_partial_scale: float = 0.5
    short_semantic_judge_band: tuple[float, float] | None = None  # e.g. (0.4, 0.9)
    enable_grounding_gates: bool = True
    rubric_buffer_path: Path | None = None


@dataclass
class GroupRewardResult:
    rewards: list[float]
    advantages: list[float]
    zero_std: bool
    all_zero: bool
    metrics: dict[str, float]
    new_pos_rubrics: int = 0
    new_neg_rubrics: int = 0
    pruned_rubrics: int = 0
    valid_mask: list[bool] = field(default_factory=list)
    excluded_count: int = 0


def _subsample_responses_for_rubric_gen(
    responses: Sequence[str], *, word_limit: int | None
) -> list[str]:
    """Non-empty answers for rubric generation; with ``word_limit``, add answers
    while the total stays within it (at least 2, DR-Tulu pattern)."""
    selected: list[str] = []
    total_words = 0
    for ans in responses:
        cleaned = ans.strip()
        if not cleaned:
            continue
        if word_limit is None:
            selected.append(cleaned)
            continue
        words = len(cleaned.split())
        if total_words + words <= word_limit or len(selected) < 2:
            selected.append(cleaned)
            total_words += words
        if total_words >= word_limit and len(selected) >= 2:
            break
    return selected


class PhasedRewardEngine:
    """Unified Stage 1 (verifiable) + Stage 2 (DR-Tulu RLER) reward engine."""

    def __init__(
        self,
        config: RewardConfig,
        *,
        judge: AsyncJudgeBackend | None = None,
        rubric_buffer: RubricBuffer | None = None,
    ) -> None:
        self.config = config
        self.judge = judge
        if rubric_buffer is not None:
            self.buffer = rubric_buffer
        elif config.rubric_buffer_path and config.rubric_buffer_path.is_file():
            self.buffer = RubricBuffer.load(
                config.rubric_buffer_path,
                max_active_rubrics=config.max_active_rubrics,
            )
        else:
            self.buffer = RubricBuffer(max_active_rubrics=config.max_active_rubrics)

    def save_state(self, path: Path | None = None) -> None:
        target = path or self.config.rubric_buffer_path
        if target is not None:
            self.buffer.save(target)

    async def _call_judge(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        reasoning_effort: ReasoningEffort | None = None,
        cache_validator: Callable[[str], bool] | None = None,
    ) -> str:
        assert self.judge is not None
        if isinstance(self.judge, OpenAIJudgeClient):
            return await self.judge.complete(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                reasoning_effort=reasoning_effort,
                cache_validator=cache_validator,
            )
        return await self.judge.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            reasoning_effort=reasoning_effort,
        )

    async def _score_one_criterion(
        self, question: str, response: str, spec: RubricSpec
    ) -> float | None:
        assert self.judge is not None
        user_prompt = (
            f"<question>{question}</question>\n"
            f"<response>{response}</response>\n"
            f"<criterion>{spec.description}</criterion>"
        )
        sys_prompt = (
            NEGATIVE_RUBRIC_SCORING_PROMPT
            if spec.weight < 0 and self.config.pitfall_prompt
            else RUBRIC_SCORING_PROMPT
        )
        try:
            raw = await self._call_judge(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                cache_validator=lambda s: _parse_single_score(s) is not None,
            )
        except Exception:
            return None
        parsed = _parse_single_score(raw)
        if parsed is None:
            self.judge.telemetry.parse_failures += 1
            return None
        return parsed

    async def _score_rubric_list(
        self, question: str, response: str, rubrics: Sequence[RubricSpec]
    ) -> list[float] | None:
        if not rubrics:
            return []
        if self.judge is None:
            return None
        if not self.config.batch_rubrics or len(rubrics) == 1:
            indiv = list(
                await asyncio.gather(
                    *[self._score_one_criterion(question, response, r) for r in rubrics]
                )
            )
            if any(v is None for v in indiv):
                return None
            return [float(v) for v in indiv if v is not None]
        criteria_lines = "\n".join(
            f"{i}. [{'pitfall' if r.weight < 0 else 'desired'}] {r.description}"
            for i, r in enumerate(rubrics)
        )
        user_prompt = (
            f"<question>{question}</question>\n"
            f"<response>{response}</response>\n"
            f"<criteria>\n{criteria_lines}\n</criteria>"
        )
        n_rubrics = len(rubrics)
        try:
            raw = await self._call_judge(
                system_prompt=BATCH_RUBRIC_SCORING_PROMPT,
                user_prompt=user_prompt,
                cache_validator=lambda s: _parse_batch_scores(s, n_rubrics) is not None,
            )
        except Exception:
            # Outage / network failure: do not score as 0 and do not fan out N calls.
            return None

        parsed_batch = _parse_batch_scores(raw, n_rubrics)
        if parsed_batch is not None:
            return parsed_batch
        self.judge.telemetry.parse_failures += 1
        # Malformed batch JSON: score individually; fail rollout if any fails.
        indiv = list(
            await asyncio.gather(
                *[self._score_one_criterion(question, response, r) for r in rubrics]
            )
        )
        if any(v is None for v in indiv):
            return None
        return [float(v) for v in indiv if v is not None]

    async def _generate_evolving_rubrics(
        self, item: PromptItem, responses: Sequence[str]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if self.judge is None:
            return [], []
        selected = _subsample_responses_for_rubric_gen(
            responses, word_limit=self.config.answer_word_limit
        )
        if len(selected) < 2:
            return [], []
        # DR-Tulu generate_instance_wise_adaptive_rubrics, verbatim format
        suffix = f"Question: {item.prompt}\n\nResponses:\n"
        for i, ans in enumerate(selected):
            suffix += f"Response {i + 1}:\n{ans}\n\n"
        suffix += (
            "\n\nExisting Rubrics:\n"
            f"{self.buffer.existing_rubrics_json(item.question_id)}"
        )
        user_prompt = INSTANCE_WISE_RUBRIC_GENERATION_PROMPT + suffix
        gen_effort: ReasoningEffort | None = None
        if isinstance(self.judge, OpenAIJudgeClient):
            gen_effort = self.judge.config.generation_reasoning_effort
        try:
            raw = await self._call_judge(
                system_prompt="",
                user_prompt=user_prompt,
                reasoning_effort=gen_effort,
                cache_validator=lambda s: _parse_evolving_rubrics(s) is not None,
            )
        except Exception:
            return [], []
        parsed = _parse_evolving_rubrics(raw)
        if parsed is None:
            self.judge.telemetry.parse_failures += 1
            return [], []
        return parsed

    async def _semantic_short_match(
        self, question: str, pred: str, gold: str
    ) -> bool | None:
        if self.judge is None:
            return None
        if not pred.strip():
            return False
        user_prompt = (
            f"<question>{question}</question>\n"
            f"<gold_answer>{gold}</gold_answer>\n"
            f"<candidate_answer>{pred}</candidate_answer>"
        )
        try:
            raw = await self._call_judge(
                system_prompt=SHORT_SEMANTIC_JUDGE_PROMPT,
                user_prompt=user_prompt,
                cache_validator=lambda s: _parse_semantic_equiv(s) is not None,
            )
        except Exception:
            return None
        parsed = _parse_semantic_equiv(raw)
        if parsed is None:
            self.judge.telemetry.parse_failures += 1
            return None
        return parsed

    async def _score_short_group(
        self, item: PromptItem, rollouts: Sequence[RolloutInfo]
    ) -> GroupRewardResult:
        gold = item.answer or ""
        aliases = item.answer_aliases
        band = self.config.short_semantic_judge_band

        rewards: list[float] = []
        valid_mask: list[bool] = []
        base_scores: list[float] = []
        em_hits = 0
        f1_vals: list[float] = []
        penalties: list[float] = []
        unseen_hits = 0

        for ro in rollouts:
            if ro.error:
                rewards.append(0.0)
                valid_mask.append(False)
                continue
            pred = extract_final_answer(ro.final_answer or "")
            em = exact_match(pred, gold, aliases)
            f1 = best_f1(pred, gold, aliases)
            if em:
                em_hits += 1
                base = 1.0
            elif f1 >= self.config.short_f1_full_threshold:
                base = 1.0
            elif (
                band is not None and self.judge is not None and band[0] <= f1 < band[1]
            ):
                verdict = await self._semantic_short_match(item.prompt, pred, gold)
                if verdict is None:
                    # Judge outage / parse failure: exclude from group stats.
                    rewards.append(0.0)
                    valid_mask.append(False)
                    continue
                base = 1.0 if verdict else self.config.short_f1_partial_scale * f1
            else:
                base = self.config.short_f1_partial_scale * f1

            gate = (
                compute_deterministic_gates(ro, answer_kind="short_form")
                if self.config.enable_grounding_gates
                else GateBreakdown()
            )
            if gate.unseen_url_count > 0:
                unseen_hits += 1
            f1_vals.append(f1)
            penalties.append(gate.total_penalty)
            base_scores.append(base)
            rewards.append(round(max(0.0, base - gate.total_penalty), 4))
            valid_mask.append(True)

        adv, zero_std = compute_group_advantages(rewards, valid_mask=valid_mask)
        valid_rewards = [r for r, ok in zip(rewards, valid_mask, strict=True) if ok]
        n_valid = len(valid_rewards)
        denom = max(1, n_valid)
        excluded = len(rollouts) - n_valid
        metrics = {
            "reward/mean": round(sum(valid_rewards) / denom, 4) if n_valid else 0.0,
            "reward/base_mean": round(sum(base_scores) / denom, 4) if n_valid else 0.0,
            "reward/penalty_mean": round(sum(penalties) / denom, 4) if n_valid else 0.0,
            "reward/short_em": round(em_hits / denom, 4) if n_valid else 0.0,
            "reward/short_f1": round(sum(f1_vals) / denom, 4) if n_valid else 0.0,
            "reward/unseen_url_rate": round(unseen_hits / denom, 4) if n_valid else 0.0,
            "reward/zero_std": float(zero_std),
            "reward/excluded_rollouts": float(excluded),
        }
        return GroupRewardResult(
            rewards=rewards,
            advantages=adv,
            zero_std=zero_std,
            all_zero=all(r <= 1e-8 for r in valid_rewards),
            metrics=metrics,
            valid_mask=valid_mask,
            excluded_count=excluded,
        )

    async def _score_long_group(
        self, item: PromptItem, rollouts: Sequence[RolloutInfo], *, step: int
    ) -> GroupRewardResult:
        state = self.buffer.ensure_query(item)
        new_pos = 0
        new_neg = 0

        if self.config.evolving_rubrics and self.judge is not None:
            pos_raw, neg_raw = await self._generate_evolving_rubrics(
                item, [r.final_answer for r in rollouts if not r.error]
            )
            new_pos, new_neg = self.buffer.add_evolving(
                item.question_id, positive=pos_raw, negative=neg_raw, step=step
            )

        persistent = list(state.persistent)
        active = list(state.active)
        combined_specs = persistent + active
        n_pers = len(persistent)

        # Score every non-error, non-empty rollout against persistent + active criteria.
        # Returns:
        #   None -> errored rollout or judge outage (exclude from group mean/std)
        #   []   -> valid rollout with empty answer (scores lowest floor -1.0)
        #   list -> valid judged criterion scores (len == len(combined_specs))
        async def _eval_one(ro: RolloutInfo) -> tuple[str, list[float] | None]:
            if ro.error:
                return "error", None
            if not ro.final_answer.strip():
                return "empty", None
            scored = await self._score_rubric_list(
                item.prompt, ro.final_answer, combined_specs
            )
            if scored is None:
                return "judge_error", None
            return "ok", scored

        eval_results = list(await asyncio.gather(*[_eval_one(r) for r in rollouts]))
        # DR-Tulu buffer update from the judged rollouts: zero-std -> inactive,
        # then top max_active by std. The current reward still uses every rubric
        # scored this step (pooled); split mode leaves zero-std ones out.
        judged_act_rows = [
            row[n_pers:]
            for status, row in eval_results
            if status == "ok" and row is not None
        ]
        kept_idx, n_pruned, n_capped = self.buffer.filter_after_scoring(
            item.question_id, active, judged_act_rows
        )
        kept_active = [active[i] for i in kept_idx]
        pooled = self.config.rubric_combine == "pooled"

        rewards: list[float] = []
        valid_mask: list[bool] = []
        pers_vals: list[float] = []
        evol_vals: list[float] = []
        penalties: list[float] = []
        unseen_hits = 0

        for ro, (status, row) in zip(rollouts, eval_results, strict=True):
            if status in ("error", "judge_error"):
                rewards.append(0.0)
                valid_mask.append(False)
                continue
            if status == "empty":
                # Empty/missing policy answer gets the lowest reward floor (-1.0)
                # so it never outscores penalized real answers.
                rewards.append(-1.0)
                valid_mask.append(True)
                pers_vals.append(0.0)
                evol_vals.append(0.0)
                penalties.append(0.0)
                continue
            assert row is not None
            p_row = row[:n_pers]
            a_row = row[n_pers:]
            if pooled:
                p_score = pooled_rubric_score(persistent, p_row)
                e_score = pooled_rubric_score(active, a_row)
                raw_rubric = pooled_rubric_score(combined_specs, row)
            else:
                p_score = (
                    weighted_rubric_score(persistent, p_row) if persistent else 0.0
                )
                e_score = (
                    weighted_rubric_score(kept_active, [a_row[i] for i in kept_idx])
                    if kept_active
                    else 0.0
                )
                raw_rubric = combine_persistent_and_evolving(
                    persistent_score=p_score,
                    evolving_score=e_score,
                    has_persistent=bool(persistent),
                    has_evolving=bool(kept_active),
                    evolving_weight=self.config.evolving_weight,
                )
            pers_vals.append(p_score)
            evol_vals.append(e_score)
            gate = (
                compute_deterministic_gates(ro, answer_kind="long_form")
                if self.config.enable_grounding_gates
                else GateBreakdown()
            )
            if gate.unseen_url_count > 0:
                unseen_hits += 1
            penalties.append(gate.total_penalty)
            gated = (
                raw_rubric * gate.grounding_multiplier if raw_rubric > 0 else raw_rubric
            )
            rewards.append(round(max(-1.0, gated - gate.total_penalty), 4))
            valid_mask.append(True)

        adv, zero_std = compute_group_advantages(rewards, valid_mask=valid_mask)
        valid_rewards = [r for r, ok in zip(rewards, valid_mask, strict=True) if ok]
        n_valid = len(valid_rewards)
        denom = max(1, n_valid)
        excluded = len(rollouts) - n_valid
        metrics = {
            "reward/mean": round(sum(valid_rewards) / denom, 4) if n_valid else 0.0,
            "reward/persistent_mean": round(sum(pers_vals) / denom, 4)
            if n_valid
            else 0.0,
            "reward/evolving_mean": round(sum(evol_vals) / denom, 4)
            if n_valid
            else 0.0,
            "reward/penalty_mean": round(sum(penalties) / denom, 4) if n_valid else 0.0,
            "reward/unseen_url_rate": round(unseen_hits / denom, 4) if n_valid else 0.0,
            "reward/zero_std": float(zero_std),
            "reward/excluded_rollouts": float(excluded),
            "rubrics/new_pos": float(new_pos),
            "rubrics/new_neg": float(new_neg),
            "rubrics/pruned": float(n_pruned),
            "rubrics/capped": float(n_capped),
            "rubrics/scored": float(len(combined_specs)),
            "rubrics/kept_evolving": float(len(kept_active)),
            **self.buffer.stats(),
        }
        return GroupRewardResult(
            rewards=rewards,
            advantages=adv,
            zero_std=zero_std,
            all_zero=all(r <= 1e-8 for r in valid_rewards),
            metrics=metrics,
            new_pos_rubrics=new_pos,
            new_neg_rubrics=new_neg,
            pruned_rubrics=n_pruned,
            valid_mask=valid_mask,
            excluded_count=excluded,
        )

    async def score_group(
        self,
        item: PromptItem,
        rollouts: Sequence[RolloutInfo],
        *,
        step: int = 0,
    ) -> GroupRewardResult:
        """Score a GRPO group of ``G`` rollouts according to stage & answer kind."""
        if self.config.stage == "stage1" or item.kind == "short_form":
            res = await self._score_short_group(item, rollouts)
        else:
            res = await self._score_long_group(item, rollouts, step=step)
        if self.judge is not None:
            res.metrics.update(self.judge.telemetry.snapshot())
        return res
