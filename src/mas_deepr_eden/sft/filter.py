"""Grade, filter and balance SFTRecords (plan Phase 4).

Records are grouped into trajectories (one pipeline run = one sample of one
question). Per trajectory:

    1. structural checks   manager plan present; short-form ends in FINAL ANSWER
    2. score               short-form: EM / token-F1 on the FINAL ANSWER line;
                           list questions (BioASQ): F1 over matched items
                           long-form:  rubric judge (self-hosted gpt-oss)
    3. selection           best trajectory per question, score >= threshold
    4. record rules        failed MCP calls, leaked ``<tool_call>`` text,
                           Browser without tool calls, over-long samples
    5. balancing           role caps, rewrite cap

Everything up to the I/O section is pure (no network, no files) so the rules
are unit-testable; the judge sits behind the ``Judge`` protocol.

Resumable: each finished score is appended to ``<out>.cache.jsonl`` (key =
hash of the scoring config, judge prompts, prompt item and trajectory), so a
run cut by the time limit or a dead judge redoes only what is missing.
Outputs are written only when the run finished with few grading errors
(``max_grading_error_fraction``); a dead judge exits 1 instead of writing a
silently truncated dataset.

Usage::

    python -m mas_deepr_eden.sft.filter --config filter.yaml \
        --set judge_base_url=http://node:8000/v1

Only ids, counts and scores are logged -- never prompt or answer text.
"""

import argparse
import asyncio
import contextlib
import hashlib
import json
import logging
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import IO, Any, Literal, Protocol

import yaml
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

from mas_deepr_eden.sft.data_ready import records_fingerprint
from mas_deepr_eden.sft.generate import atomic_write_text, is_transient
from mas_deepr_eden.sft.grounding import (
    citation_problems,
    evidence_text,
    find_in_evidence,
    numbers_in,
    plain_text,
    unseen_urls,
    unsupported_answer_numbers,
    unsupported_numbers,
    urls_in,
)
from mas_deepr_eden.sft.schema import PromptItem, Role, RubricItem, SFTRecord

logger = logging.getLogger(__name__)

DIRECT_PREFIX = "DIRECT:"  # only in runs older than mas-deepr manager v0.3.0
FINAL_ANSWER_MARKER = "FINAL ANSWER:"
MCP_FAILURE_MARKER = "[mcp_call_failed"
FETCH_FAILURE_MARKER = "[fetch_failed:"
EMPTY_RESULT = "[]"  # a search without hits
RAW_TOOL_CALL_MARKER = "<tool_call>"
# MAF's answers to a bad call: unknown tool name / unparsable arguments.
TOOL_ERROR_MARKERS = ("Error: Requested function", "Error: Argument parsing failed")
FetchFailedPolicy = Literal["reject_unrecovered", "reject_all", "allow"]
LongPass = Literal["strict", "lenient"]
_TAINTING_RECORD_REASONS = frozenset(
    {
        "mcp_call_failed",
        "fetch_failed",
        "tool_error_result",
        "unoffered_tool_call",
        "raw_tool_call_text",
        "removed_invalid_calls",
        "uncited_finding",
        "unseen_url",
        "unsupported_number",
    }
)
_PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
SHORT_JUDGE_PATH = _PROMPTS / "judge_short.yaml"
LONG_JUDGE_PATH = _PROMPTS / "judge_long.yaml"
GROUNDED_JUDGE_PATH = _PROMPTS / "judge_grounded.yaml"
NUMBERS_JUDGE_PATH = _PROMPTS / "judge_numbers.yaml"
_SUPPORTED_RE = re.compile(r"supported:\W*(yes|no)\b")
_VERDICT_RE = re.compile(r"correct:\W*(yes|no)\b")
_ITEM_PREFIX = re.compile(r"^\s*(?:[-*•]|\d+[.)]|and\b)\s*", re.IGNORECASE)
_NUMBERED_LINE = re.compile(r"^\s*\d+[.)]\s*\S", re.MULTILINE)

_DEFAULT_RUBRICS: list[RubricItem] = [
    RubricItem(
        criterion="The response directly and completely answers the question asked.",
        weight=3.0,
    ),
    RubricItem(
        criterion=(
            "The key claims are specific and supported by cited sources (URLs) "
            "rather than vague or unsupported assertions."
        ),
        weight=2.0,
    ),
    RubricItem(
        criterion=(
            "The response is internally consistent and acknowledges material "
            "uncertainty or conflicting evidence where relevant."
        ),
        weight=1.0,
    ),
    RubricItem(
        criterion=(
            "The response states that it could not find the information or "
            "refuses to answer."
        ),
        weight=-3.0,
    ),
]


# -- config ---------------------------------------------------------------


class FilterConfig(BaseModel):
    """Filter settings (YAML + ``--set`` overrides). No secrets in here."""

    model_config = ConfigDict(extra="forbid")

    records: list[Path]  # JSONL files and/or directories of records-*.jsonl
    prompts: Path
    out: Path
    stats_out: Path | None = None  # default: <out>.stats.json
    verdicts_out: Path | None = None  # default: <out>.verdicts.jsonl
    # Finished scores, appended as they come (resume after a cut run).
    # Default <out>.cache.jsonl; use_cache=false: always re-score.
    cache_out: Path | None = None
    # Read-only caches loaded first (scores of an extra set's own filter run,
    # an early run); entries of cache_path() win. Missing files are skipped.
    cache_seed: list[Path] = Field(default_factory=list)
    use_cache: bool = True
    # More grading errors (judge down / unparseable) than this share of the
    # graded trajectories (and more than 5) -> no outputs, exit 1.
    max_grading_error_fraction: float = Field(default=0.005, ge=0.0, le=1.0)
    progress_every_s: float = Field(default=60.0, gt=0.0)

    # Scoring
    short_f1_threshold: float = 0.6
    list_f1_threshold: float = 0.8  # item-level F1, list questions only
    long_score_threshold: float = 0.5
    long_pass: LongPass = "strict"  # judge_long rule, see _LONG_PASS
    short_judge_fallback: bool = False  # judge-correct verdict when F1 is low
    # A question with neither a gold answer nor rubrics:
    # "judge_long": checklist prompt (complete, sourced, no refusal) + >= 1 URL.
    ungraded_policy: Literal["judge_long", "default_rubrics", "keep", "drop"] = (
        "default_rubrics"
    )
    # Majority of N (odd) for the yes/no judges; some verdicts flip on a retry.
    judge_votes: int = Field(default=1, ge=1)
    default_rubrics: list[RubricItem] = Field(
        default_factory=lambda: list(_DEFAULT_RUBRICS)
    )

    # Record rules
    max_tokens: int = 16384  # applied only where n_tokens is set
    require_numbered_plan: bool = True
    fetch_failed_policy: FetchFailedPolicy = "reject_unrecovered"
    # Tolerate a failed LAST tool turn when an earlier one returned evidence.
    allow_failed_last_call: bool = False
    # Findings must name a source they were shown; no URLs from nowhere.
    require_shown_sources: bool = False
    # Reject a trace with a tool call that no written reason comes before.
    require_call_reasons: bool = False
    # Every number in a Browser finding must appear in its evidence.
    require_grounded_numbers: bool = False
    # A short final answer must be in the tool results (text match, else judge).
    require_grounded_answer: bool = False
    # A long final answer with numbers that no finding and no tool result shows:
    # the judge decides; made up -> the Synthesizer row is rejected. Not part of
    # scoring_fingerprint (own cache entries), so older score caches stay valid.
    check_answer_numbers: bool = False
    grounding_evidence_chars: int = Field(default=80_000, ge=1000)
    reject_trajectory_on_browser_error: bool = True
    # Step drop (replaces the two trajectory-level rejects above): a row with
    # its own reject reasons is dropped alone; a Manager / Synthesizer row is
    # also dropped when its output repeats a number or URL of a dropped
    # Browser row; the question stays if >= 1 clean Browser row is left.
    step_drop: bool = False
    max_removed_invalid_calls: int | None = 0
    tokenizer: str | None = None  # HF id; fills n_tokens when missing
    thinking: bool = False  # count reasoning_content with Qwen3 thinking template
    chat_template: Path | None = None  # optional custom .jinja for token counting

    # Balancing
    max_role_fraction: dict[Role, float] = Field(
        default_factory=lambda: dict[Role, float]({"browser": 0.6})
    )
    max_rewrite_browser_fraction: float = Field(default=0.30, ge=0.0, lt=1.0)
    seed: int = 0

    # Judge (OpenAI-compatible; key from MAS_SLM_API_KEY, default EMPTY)
    judge_base_url: str = "http://localhost:8000/v1"
    judge_model: str = "openai/gpt-oss-120b"
    # Hosted judge (e.g. W&B Inference): judge_self_hosted=false and the
    # NAME of the env var holding its key (never the key itself).
    judge_self_hosted: bool = True
    judge_api_key_env: str | None = None
    judge_concurrency: int = Field(default=8, ge=1)
    judge_timeout_s: float = 300.0
    judge_retry_attempts: int = Field(default=4, ge=1)
    # USD per million tokens, for the cost in telemetry (0 = not tracked).
    judge_input_price_per_mtok: float = Field(default=0.0, ge=0.0)
    judge_output_price_per_mtok: float = Field(default=0.0, ge=0.0)
    run_id: str = Field(default_factory=lambda: time.strftime("filter-%Y%m%d-%H%M%S"))

    def stats_path(self) -> Path:
        return self.stats_out or self.out.with_suffix(".stats.json")

    def verdicts_path(self) -> Path:
        return self.verdicts_out or self.out.with_suffix(".verdicts.jsonl")

    def cache_path(self) -> Path:
        return self.cache_out or self.out.with_suffix(".cache.jsonl")


# Config fields a trajectory's score depends on (cache key). Not the judge
# endpoint or concurrency: those change per job, the verdict does not.
_SCORING_FIELDS = (
    "short_f1_threshold",
    "list_f1_threshold",
    "long_score_threshold",
    "long_pass",
    "short_judge_fallback",
    "ungraded_policy",
    "judge_votes",
    "default_rubrics",
    "require_grounded_answer",
    "grounding_evidence_chars",
    "judge_model",
)


def scoring_fingerprint(cfg: FilterConfig) -> str:
    """Hash of everything besides the trajectory that decides its score."""
    fields = cfg.model_dump(mode="json", include=set(_SCORING_FIELDS))
    templates = [
        p.read_text(encoding="utf-8")
        for p in (SHORT_JUDGE_PATH, LONG_JUDGE_PATH, GROUNDED_JUDGE_PATH)
    ]
    blob = json.dumps({"cfg": fields, "templates": templates}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


# -- trajectories ------------------------------------------------------------


@dataclass
class Trajectory:
    """All regen records of one pipeline run (one sample of one question)."""

    question_id: str
    sample_index: int
    records: list[SFTRecord] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.question_id}#{self.sample_index}"

    @property
    def source(self) -> str:
        return self.records[0].source if self.records else "unknown"

    def by_role(self, role: Role) -> list[SFTRecord]:
        return [r for r in self.records if r.role == role]


def _sample_index(record: SFTRecord) -> int:
    value = record.metadata.get("sample_index", 0)
    return value if isinstance(value, int) else 0


def group_trajectories(records: Iterable[SFTRecord]) -> list[Trajectory]:
    """Group records by (question_id, sample_index), input order preserved."""
    grouped: dict[tuple[str, int], Trajectory] = {}
    for record in records:
        key = (record.question_id, _sample_index(record))
        if key not in grouped:
            grouped[key] = Trajectory(question_id=key[0], sample_index=key[1])
        grouped[key].records.append(record)
    return list(grouped.values())


def final_text(record: SFTRecord) -> str:
    """Content of the record's last message if it is an assistant turn."""
    if not record.messages or record.messages[-1].role != "assistant":
        return ""
    return (record.messages[-1].content or "").strip()


def n_tool_calls(record: SFTRecord) -> int:
    return sum(len(m.tool_calls or []) for m in record.messages)


def final_answer_text(trajectory: Trajectory) -> str:
    """The trajectory's answer: the last Synthesizer output."""
    synthesizers = trajectory.by_role("synthesizer")
    return final_text(synthesizers[-1]) if synthesizers else ""


# -- pure rules -------------------------------------------------------------


def trajectory_reject_reason(
    trajectory: Trajectory,
    *,
    require_numbered_plan: bool = True,
    require_final_answer: bool = True,
) -> str | None:
    """Structural reason to discard a whole trajectory, or ``None``."""
    managers = trajectory.by_role("manager")
    if not managers:
        return "no_manager"
    plan = final_text(managers[-1])
    if not plan:
        return "empty_manager_plan"
    if plan.startswith(DIRECT_PREFIX):
        return "direct_answer"  # answered from memory, no research
    if require_numbered_plan and not _NUMBERED_LINE.search(plan):
        return "unparsable_manager_plan"
    synthesizers = trajectory.by_role("synthesizer")
    if not synthesizers:
        return "no_synthesizer"
    if require_final_answer and FINAL_ANSWER_MARKER not in final_text(synthesizers[-1]):
        return "missing_final_answer"
    return None


def _has_fetch_failure(record: SFTRecord) -> tuple[bool, bool]:
    """Return ``(saw_fetch_failed, unrecovered)`` for ``record``'s tool turns.

    A ``[fetch_failed: ...`` turn is considered recovered when at least one
    subsequent ``tool`` turn in the same conversation returned non-empty,
    non-error evidence.
    """
    last_fail_idx = -1
    tool_turns: list[tuple[int, str, bool]] = []
    for idx, m in enumerate(record.messages):
        if m.role != "tool":
            continue
        content = (m.content or "").strip()
        is_fetch_fail = FETCH_FAILURE_MARKER in content
        is_clean = (
            bool(content)
            and not is_fetch_fail
            and MCP_FAILURE_MARKER not in content
            and not content.startswith(TOOL_ERROR_MARKERS)
        )
        tool_turns.append((idx, content, is_clean))
        if is_fetch_fail:
            last_fail_idx = idx
    if last_fail_idx < 0:
        return False, False
    recovered = any(is_clean for idx, _, is_clean in tool_turns if idx > last_fail_idx)
    return True, not recovered


def _only_last_call_failed(record: SFTRecord) -> bool:
    """The last tool turn is the only failed one, and an earlier one returned
    non-empty evidence: the Browser had no call left to recover with, but did
    answer from real results."""
    contents = [(m.content or "").strip() for m in record.messages if m.role == "tool"]
    failed = [
        MCP_FAILURE_MARKER in c
        or FETCH_FAILURE_MARKER in c
        or c.startswith(TOOL_ERROR_MARKERS)
        for c in contents
    ]
    if not failed or not failed[-1] or any(failed[:-1]):
        return False
    return any(c and not c.startswith(EMPTY_RESULT) for c in contents[:-1])


def record_reject_reasons(
    record: SFTRecord,
    *,
    max_tokens: int | None = None,
    require_final_answer: bool = True,
    fetch_failed_policy: FetchFailedPolicy = "reject_unrecovered",
    max_removed_invalid_calls: int | None = None,
    allow_failed_last_call: bool = False,
    require_shown_sources: bool = False,
    require_call_reasons: bool = False,
    require_grounded_numbers: bool = False,
) -> list[str]:
    """Reasons to drop one record (empty list = keep)."""
    reasons: list[str] = []
    tolerated = allow_failed_last_call and _only_last_call_failed(record)
    if not final_text(record):
        reasons.append("empty_final_assistant")
    if not tolerated and any(
        m.role == "tool" and MCP_FAILURE_MARKER in (m.content or "")
        for m in record.messages
    ):
        reasons.append("mcp_call_failed")
    saw_fetch_failed, unrecovered_fetch = _has_fetch_failure(record)
    if (fetch_failed_policy == "reject_all" and saw_fetch_failed) or (
        fetch_failed_policy == "reject_unrecovered"
        and unrecovered_fetch
        and not tolerated
    ):
        reasons.append("fetch_failed")
    if any(
        m.role == "assistant" and RAW_TOOL_CALL_MARKER in (m.content or "")
        for m in record.messages
    ):
        reasons.append("raw_tool_call_text")
    offered = {str(t.function.get("name", "")) for t in record.tools}
    if any(
        call.function.name not in offered
        for m in record.messages
        for call in m.tool_calls or []
    ):
        reasons.append("unoffered_tool_call")
    if any(
        m.role == "tool" and (m.content or "").startswith(TOOL_ERROR_MARKERS)
        for m in record.messages
    ):
        reasons.append("tool_error_result")
    if max_removed_invalid_calls is not None:
        removed = record.metadata.get("removed_invalid_calls", 0)
        if isinstance(removed, int) and removed > max_removed_invalid_calls:
            reasons.append("removed_invalid_calls")
    if (
        require_final_answer
        and record.role == "synthesizer"
        and FINAL_ANSWER_MARKER not in final_text(record)
    ):
        reasons.append("missing_final_answer")
    if require_shown_sources:
        reasons.extend(citation_problems(record))
    if (
        require_call_reasons
        and record.role == "browser"
        and any(
            m.tool_calls
            and not (m.content or "").strip()
            and not (m.reasoning_content or "").strip()
            for m in record.messages
        )
    ):
        reasons.append("call_without_reason")
    if require_grounded_numbers and unsupported_numbers(record):
        reasons.append("unsupported_number")
    if record.role == "browser" and n_tool_calls(record) == 0:
        reasons.append("browser_no_tool_calls")
    if (
        max_tokens is not None
        and record.n_tokens is not None
        and record.n_tokens > max_tokens
    ):
        reasons.append("too_many_tokens")
    return reasons


def _output_text(record: SFTRecord) -> str:
    """What the row trains the model to write: assistant contents and tool-call
    arguments (not the thinking, which sees the Browser findings as input)."""
    parts: list[str] = []
    for m in record.messages:
        if m.role != "assistant":
            continue
        parts.append(m.content or "")
        parts.extend(c.function.arguments for c in m.tool_calls or [])
    return "\n".join(parts)


def step_drop(
    evaluated: Sequence[tuple[SFTRecord, list[str]]],
) -> tuple[list[SFTRecord], dict[str, str]]:
    """Rows of one trajectory to keep, and dropped record_id -> why.

    ``own``: the row has record-level reasons. A dropped Browser row's
    numbers / URLs from no evidence (``unsupported_numbers``, ``unseen_urls``)
    are flagged; a Manager or Synthesizer row whose output repeats one is
    dropped too (``repeats_flagged``): it would teach the unsupported fact."""
    drops: dict[str, str] = {}
    numbers: set[str] = set()
    urls: set[str] = set()
    for record, reasons in evaluated:
        if reasons:
            drops[record.record_id] = f"{record.role}:own"
            if record.role == "browser":
                numbers |= unsupported_numbers(record)
                urls |= unseen_urls(record)
    for record, reasons in evaluated:
        if reasons or record.role not in ("manager", "synthesizer"):
            continue
        if not numbers and not urls:
            break
        out = _output_text(record)
        if numbers_in(out) & numbers or urls_in(out) & urls:
            drops[record.record_id] = f"{record.role}:repeats_flagged"
    kept = [r for r, _ in evaluated if r.record_id not in drops]
    return kept, drops


def score_short_form(answer_text: str, gold: str, aliases: Sequence[str] = ()) -> float:
    """1.0 on exact match, else best token-F1, on the ``FINAL ANSWER`` line."""
    prediction = extract_final_answer(answer_text)
    if exact_match(prediction, gold, list(aliases)):
        return 1.0
    return best_f1(prediction, gold, list(aliases))


def list_entries(item: PromptItem) -> list[list[str]]:
    """Gold entries (each a list of synonyms) of a list question, else ``[]``."""
    entries = item.metadata.get("entries")
    if item.metadata.get("type") != "list" or not isinstance(entries, list):
        return []
    return [[str(name) for name in entry] for entry in entries if entry]


def split_list_answer(text: str) -> list[str]:
    """Items of a predicted list: one per line, else split on ``;``, else ``,``."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    parts = lines if len(lines) > 1 else text.split(";" if ";" in text else ",")
    cleaned = (_ITEM_PREFIX.sub("", p).strip(" \t*.") for p in parts)
    return [p for p in cleaned if p]


def score_list(answer_text: str, entries: Sequence[Sequence[str]]) -> float:
    """BioASQ list metric: F1 over items. An item is right if it equals any
    synonym of a gold entry not matched yet (order and case ignored)."""
    _, marker, tail = answer_text.rpartition(FINAL_ANSWER_MARKER)
    predicted = split_list_answer(tail if marker else answer_text)
    open_entries = [list(e) for e in entries]
    hits = 0
    for item in predicted:
        for i, names in enumerate(open_entries):
            if exact_match(item, names[0], names[1:]):
                hits += 1
                del open_entries[i]
                break
    if not hits:
        return 0.0
    return 2 * hits / (len(predicted) + len(entries))


@dataclass
class Scored:
    trajectory: Trajectory
    score: float
    method: str  # em_f1 | list_f1 | judge_short | rubrics | default_rubrics | ungraded
    grounding: str | None = None  # exact | words | judge (short answers only)
    numbers: str | None = None  # NumberCheck (long answers only)


def select_best(scored: Sequence[Scored], *, threshold: float) -> Scored | None:
    """Highest-scoring candidate at or above ``threshold``.

    Ties go to the lower sample index (deterministic, favours sample 0).
    """
    eligible = [s for s in scored if s.score >= threshold]
    if not eligible:
        return None
    return min(eligible, key=lambda s: (-s.score, s.trajectory.sample_index))


def _stable_rank(key: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def _max_allowed(others: int, fraction: float) -> int:
    """Largest n with n / (n + others) <= fraction."""
    if fraction >= 1.0:
        return sys.maxsize
    return int(fraction / (1.0 - fraction) * others + 1e-9)


def cap_subset(
    records: Sequence[SFTRecord],
    *,
    in_subset: Callable[[SFTRecord], bool],
    in_pool: Callable[[SFTRecord], bool],
    fraction: float,
    seed: int = 0,
) -> tuple[list[SFTRecord], int]:
    """Downsample ``in_subset`` records to at most ``fraction`` of the pool.

    The pool is the records matching ``in_pool`` (subset included). Which
    ones go is decided by a seeded hash of ``record_id`` (order-independent).
    Returns (kept records in input order, number dropped).
    """
    subset = [r for r in records if in_pool(r) and in_subset(r)]
    others = sum(1 for r in records if in_pool(r) and not in_subset(r))
    allowed = _max_allowed(others, fraction)
    if len(subset) <= allowed:
        return list(records), 0
    ranked = sorted(subset, key=lambda r: _stable_rank(r.record_id, seed))
    dropped = {r.record_id for r in ranked[allowed:]}
    return [r for r in records if r.record_id not in dropped], len(dropped)


def cap_rewrites(
    records: Sequence[SFTRecord], *, fraction: float, seed: int = 0
) -> tuple[list[SFTRecord], int]:
    """Keep rewrite-origin Browser records to ``fraction`` of Browser records."""
    return cap_subset(
        records,
        in_subset=lambda r: r.origin == "rewrite",
        in_pool=lambda r: r.role == "browser",
        fraction=fraction,
        seed=seed,
    )


def balance_roles(
    records: Sequence[SFTRecord],
    *,
    max_fraction: Mapping[Role, float],
    seed: int = 0,
) -> tuple[list[SFTRecord], dict[str, int]]:
    """Cap each role's share of all records; returns (kept, dropped per role).

    Roles are capped one after another (a later cap sees earlier drops), so
    with several caps the result is approximate, never above a cap by more
    than the rounding of the last pass.
    """
    kept = list(records)
    dropped: dict[str, int] = {}
    for _ in range(4):
        changed = False
        for role, fraction in max_fraction.items():

            def _is_role(record: SFTRecord, role: Role = role) -> bool:
                return record.role == role

            kept, n = cap_subset(
                kept,
                in_subset=_is_role,
                in_pool=lambda r: True,
                fraction=fraction,
                seed=seed,
            )
            if n:
                dropped[role] = dropped.get(role, 0) + n
                changed = True
        if not changed:
            break
    return kept, dropped


# -- judge ------------------------------------------------------------------


class Judge(Protocol):
    """LLM grading used for long-form (and optional short-form fallback)."""

    async def grade_rubrics(
        self,
        *,
        prompt: str,
        rubrics: Sequence[RubricItem],
        response: str,
        question_id: str,
    ) -> float: ...

    async def grade_short(
        self, *, question: str, gold: str, response: str, question_id: str
    ) -> bool: ...

    async def grade_long(
        self, *, question: str, response: str, question_id: str
    ) -> bool: ...

    async def grade_grounded(
        self, *, question: str, answer: str, evidence: str, question_id: str
    ) -> bool: ...

    async def grade_numbers(
        self, *, question: str, claims: str, evidence: str, question_id: str
    ) -> bool: ...


@cache
def short_judge_template() -> str:
    """The ``judge_short.yaml`` prompt template."""
    return str(yaml.safe_load(SHORT_JUDGE_PATH.read_text(encoding="utf-8"))["template"])


def short_judge_prompt(*, question: str, gold: str, response: str) -> str:
    """Judge prompt on the ``FINAL ANSWER`` part only, not the explanation."""
    _, marker, tail = response.rpartition(FINAL_ANSWER_MARKER)
    prediction = (tail if marker else response).strip()
    return short_judge_template().format(
        question=question, gold=gold, prediction=prediction
    )


def parse_short_verdict(text: str) -> bool | None:
    """Last ``correct: yes|no`` of a judge reply, ``None`` if there is none."""
    matches = _VERDICT_RE.findall(text.lower())
    return matches[-1] == "yes" if matches else None


@cache
def long_judge_template() -> str:
    """The ``judge_long.yaml`` prompt template."""
    return str(yaml.safe_load(LONG_JUDGE_PATH.read_text(encoding="utf-8"))["template"])


def long_judge_prompt(*, question: str, response: str) -> str:
    return long_judge_template().format(question=question, response=response)


# strict: complete, sourced, no refusal. lenient: usable as an example -- not
# cut off, not a refusal (an answer that covers part of the question and says
# what the evidence lacks is kept; the URL rule still applies).
_LONG_PASS: dict[str, dict[str, str]] = {
    "strict": {"complete": "yes", "sourced": "yes", "refusal": "no"},
    "lenient": {"cut_off": "no", "refusal": "no"},
}


def parse_long_verdict(text: str, mode: LongPass = "strict") -> bool | None:
    """Last value of each verdict line; ``None`` if one is missing."""
    wanted = _LONG_PASS[mode]
    verdicts = {
        key: re.findall(rf"{key}:\W*(yes|no)\b", text.lower()) for key in wanted
    }
    if not all(verdicts.values()):
        return None
    return all(verdicts[key][-1] == value for key, value in wanted.items())


@cache
def grounded_judge_template() -> str:
    """The ``judge_grounded.yaml`` prompt template."""
    text = GROUNDED_JUDGE_PATH.read_text(encoding="utf-8")
    return str(yaml.safe_load(text)["template"])


def grounded_judge_prompt(*, question: str, answer: str, evidence: str) -> str:
    return grounded_judge_template().format(
        question=question, answer=answer, evidence=evidence
    )


def parse_grounded_verdict(text: str) -> bool | None:
    matches = _SUPPORTED_RE.findall(text.lower())
    return matches[-1] == "yes" if matches else None


def tool_evidence(trajectory: Trajectory, *, max_chars: int) -> str:
    """All Browser tool results of a trajectory, readable, capped at
    ``max_chars`` (each result gets an equal share when over the cap)."""
    results = [
        plain_text(m.content or "")
        for record in trajectory.by_role("browser")
        for m in record.messages
        if m.role == "tool" and (m.content or "").strip()
    ]
    if not results:
        return ""
    share = max_chars // len(results)
    return "\n\n---\n\n".join(r[:share] for r in results)


async def answer_grounding(
    trajectory: Trajectory,
    item: PromptItem,
    *,
    cfg: FilterConfig,
    judge: Judge | None,
) -> str | None:
    """How a short answer is backed by the tool results: ``exact``/``words``
    (found as text, list: every item), ``judge`` (judge says supported), or
    ``None`` (not supported). Findings don't count: they may come from memory.
    """
    answer = extract_final_answer(final_answer_text(trajectory)).strip()
    evidence = tool_evidence(trajectory, max_chars=cfg.grounding_evidence_chars)
    haystack = f"{item.prompt}\n{evidence}"
    parts = split_list_answer(answer) if list_entries(item) else [answer]
    matches = [find_in_evidence(part, haystack) for part in parts if part]
    if matches and all(matches):
        return "exact" if all(m == "exact" for m in matches) else "words"
    if judge is None or not evidence:
        return None
    supported = await judge.grade_grounded(
        question=item.prompt,
        answer=answer,
        evidence=evidence,
        question_id=item.question_id,
    )
    return "judge" if supported else None


@cache
def numbers_judge_template() -> str:
    """The ``judge_numbers.yaml`` prompt template."""
    text = NUMBERS_JUDGE_PATH.read_text(encoding="utf-8")
    return str(yaml.safe_load(text)["template"])


def numbers_judge_prompt(*, question: str, claims: str, evidence: str) -> str:
    return numbers_judge_template().format(
        question=question, claims=claims, evidence=evidence
    )


# How the numbers of a long final answer are backed. shown: all are in a finding
# or tool result; judge: the judge accepts the others; made_up: it does not;
# unclear: no readable verdict. made_up / unclear reject the Synthesizer row.
NumberCheck = Literal["shown", "judge", "made_up", "unclear"]
_BAD_NUMBERS = frozenset({"made_up", "unclear"})
_MAX_CLAIMS = 40


def numbers_to_check(trajectory: Trajectory, item: PromptItem) -> dict[str, str]:
    """Numbers of the final answer that neither the question, the Synthesizer's
    input (findings, system prompt with today's date) nor any tool result shows
    -> the text around them."""
    shown = [item.prompt, *(evidence_text(r) for r in trajectory.by_role("browser"))]
    for record in trajectory.by_role("synthesizer"):
        shown += [m.content or "" for m in record.messages if m.role != "assistant"]
    return unsupported_answer_numbers(final_answer_text(trajectory), "\n".join(shown))


async def check_numbers(
    trajectory: Trajectory,
    item: PromptItem,
    numbers: Mapping[str, str],
    *,
    cfg: FilterConfig,
    judge: Judge | None,
) -> NumberCheck:
    """Ask the judge about ``numbers`` (from ``numbers_to_check``)."""
    if judge is None:
        return "unclear"
    findings = "\n\n".join(
        plain_text(evidence_text(r)) for r in trajectory.by_role("synthesizer")
    )[: cfg.grounding_evidence_chars]
    left = max(1000, cfg.grounding_evidence_chars - len(findings))
    tools = tool_evidence(trajectory, max_chars=left)
    claims = "\n".join(
        f'- {number}: "{excerpt}"'
        for number, excerpt in list(numbers.items())[:_MAX_CLAIMS]
    )
    try:
        fine = await judge.grade_numbers(
            question=item.prompt,
            claims=claims,
            evidence=f"{findings}\n\n---\n\n{tools}",
            question_id=item.question_id,
        )
    except UnparseableVerdictError:
        return "unclear"
    return "judge" if fine else "made_up"


def numbers_cache_key(
    cfg: FilterConfig, item: PromptItem, trajectory: Trajectory
) -> str:
    """Cache key of the number check, separate from the score's key."""
    fields = [cfg.judge_model, cfg.judge_votes, cfg.grounding_evidence_chars]
    blob = json.dumps(["numbers", *fields, numbers_judge_template()])
    return trajectory_cache_key(blob, item, trajectory)


_NOTE_CHARS = 1500  # tail of each judge reply kept in the verdict


class UnparseableVerdictError(ValueError):
    """Judge reply without a verdict line; worth another try."""


def _retry_judge(exc: BaseException) -> bool:
    return isinstance(exc, UnparseableVerdictError) or is_transient(exc)


class MasDeeprJudge:
    """``Judge`` over mas-deepr's ``JudgeClient`` on a self-hosted endpoint."""

    def __init__(self, cfg: FilterConfig) -> None:
        from mas_deepr.config import (  # type: ignore[import-untyped, unused-ignore]
            ModelSpec,
            Settings,
        )
        from mas_deepr.evals.judge import (  # type: ignore[import-untyped, unused-ignore]
            JudgeClient,
        )
        from mas_deepr.telemetry import (  # type: ignore[import-untyped, unused-ignore]
            TelemetryTracker,
        )

        spec = ModelSpec(
            key="sft-judge",
            model_id=cfg.judge_model,
            family="gpt-oss" if cfg.judge_self_hosted else "frontier",
            # self-hosted -> Settings.slm_base_url / MAS_SLM_API_KEY
            self_hosted=cfg.judge_self_hosted,
            api_base_url=None if cfg.judge_self_hosted else cfg.judge_base_url,
            api_key_env=cfg.judge_api_key_env,
            input_price_per_mtok=cfg.judge_input_price_per_mtok,
            output_price_per_mtok=cfg.judge_output_price_per_mtok,
        )
        settings = Settings(
            slm_base_url=cfg.judge_base_url,
            llm_request_timeout_s=cfg.judge_timeout_s,
        )
        tracker = TelemetryTracker(
            sink=cfg.out.parent / "telemetry" / "judge_calls.jsonl",
            run_id=cfg.run_id,
            phase="sft_filter",
        )
        self._client = JudgeClient(
            spec=spec, settings=settings, tracker=tracker, raise_on_parse_error=True
        )
        self._attempts = cfg.judge_retry_attempts
        # question_id -> judge replies, so a verdict can say why (trace viewer)
        self.notes: defaultdict[str, list[str]] = defaultdict(list)
        self._votes = cfg.judge_votes
        self.calls = 0  # judge requests sent (progress / stats)
        self._long_pass: LongPass = cfg.long_pass

    def _retrying(self) -> AsyncRetrying:
        return AsyncRetrying(
            retry=retry_if_exception(_retry_judge),
            stop=stop_after_attempt(self._attempts),
            wait=wait_exponential_jitter(initial=2.0, max=60.0),
            reraise=True,
        )

    async def grade_rubrics(
        self,
        *,
        prompt: str,
        rubrics: Sequence[RubricItem],
        response: str,
        question_id: str,
    ) -> float:
        from mas_deepr.data.schema import (  # type: ignore[import-untyped, unused-ignore]
            RubricCriterion,
        )

        criteria = [
            RubricCriterion(criterion=r.criterion, weight=r.weight, axis="general")
            for r in rubrics
        ]
        async for attempt in self._retrying():
            with attempt:
                self.calls += 1
                score, _ = await self._client.grade_research_rubrics(
                    prompt=prompt,
                    rubrics=criteria,
                    response=response,
                    question_id=question_id,
                )
                return min(1.0, float(score))
        raise RuntimeError("unreachable")  # pragma: no cover

    async def grade_short(
        self, *, question: str, gold: str, response: str, question_id: str
    ) -> bool:
        prompt = short_judge_prompt(question=question, gold=gold, response=response)
        return await self._majority(prompt, parse_short_verdict, question_id)

    async def grade_long(
        self, *, question: str, response: str, question_id: str
    ) -> bool:
        prompt = long_judge_prompt(question=question, response=response)
        mode = self._long_pass
        return await self._majority(
            prompt, lambda text: parse_long_verdict(text, mode), question_id
        )

    async def grade_grounded(
        self, *, question: str, answer: str, evidence: str, question_id: str
    ) -> bool:
        prompt = grounded_judge_prompt(
            question=question, answer=answer, evidence=evidence
        )
        return await self._majority(prompt, parse_grounded_verdict, question_id)

    async def grade_numbers(
        self, *, question: str, claims: str, evidence: str, question_id: str
    ) -> bool:
        prompt = numbers_judge_prompt(
            question=question, claims=claims, evidence=evidence
        )
        return await self._majority(prompt, parse_grounded_verdict, question_id)

    async def _majority(
        self, prompt: str, parse: Callable[[str], bool | None], question_id: str
    ) -> bool:
        """Majority of ``judge_votes``, stopping once it is decided."""
        needed = self._votes // 2 + 1
        counts = {True: 0, False: 0}
        while max(counts.values()) < needed:
            counts[await self._verdict(prompt, parse, question_id)] += 1
        return counts[True] >= needed

    async def _verdict(
        self, prompt: str, parse: Callable[[str], bool | None], question_id: str
    ) -> bool:
        async for attempt in self._retrying():
            with attempt:
                self.calls += 1
                reply = await self._client._run(prompt, question_id=question_id)
                verdict = parse(reply)
                self.notes[question_id].append(reply.strip()[-_NOTE_CHARS:])
                if verdict is None:
                    raise UnparseableVerdictError("unparseable judge verdict")
                return verdict
        raise RuntimeError("unreachable")  # pragma: no cover


# -- stats ------------------------------------------------------------------


class SourceStats(BaseModel):
    questions: int = 0
    trajectories: int = 0
    kept_questions: int = 0
    kept_records: int = 0
    mean_kept_score: float | None = None

    @property
    def question_yield(self) -> float:
        return self.kept_questions / self.questions if self.questions else 0.0


class FilterStats(BaseModel):
    """Yield report -- counts and scores only."""

    input_records: int = 0
    input_trajectories: int = 0
    input_questions: int = 0
    kept_records: int = 0
    kept_questions: int = 0
    recovered_fetch_failed: int = 0
    question_yield: float = 0.0
    by_source: dict[str, SourceStats] = Field(default_factory=dict)
    source_yield: dict[str, float] = Field(default_factory=dict)
    input_by_role: dict[str, int] = Field(default_factory=dict)
    kept_by_role: dict[str, int] = Field(default_factory=dict)
    kept_by_origin: dict[str, int] = Field(default_factory=dict)
    score_methods: dict[str, int] = Field(default_factory=dict)
    answer_grounding: dict[str, int] = Field(default_factory=dict)  # kept, by match
    # check_answer_numbers: best long trajectories by NumberCheck
    answer_numbers: dict[str, int] = Field(default_factory=dict)
    trajectory_rejects: dict[str, int] = Field(default_factory=dict)
    record_rejects: dict[str, int] = Field(default_factory=dict)
    balance_drops: dict[str, int] = Field(default_factory=dict)
    # Run health / provenance (data_ready.py checks records_fingerprint).
    grading_errors: int = 0
    cache_hits: int = 0
    judge_calls: int | None = None
    records_fingerprint: str | None = None
    # "step_drop" or "trajectory" (data_ready.py --filter-policy checks it)
    filter_policy: str | None = None
    # step_drop: questions by kind, and those whose Synthesizer answer is kept
    input_by_kind: dict[str, int] = Field(default_factory=dict)
    kept_by_kind: dict[str, int] = Field(default_factory=dict)
    kept_with_answer: int = 0
    kept_with_answer_by_kind: dict[str, int] = Field(default_factory=dict)
    step_drops: dict[str, int] = Field(default_factory=dict)
    # The kept-records file as written: a copy cut short (node -> home
    # mirror) is caught by data_ready.py before anything is exported from it.
    out_bytes: int | None = None
    out_sha256: str | None = None


class TrajectoryVerdict(BaseModel):
    """Why one trajectory was kept or dropped (for trace inspection)."""

    question_id: str
    sample_index: int
    source: str
    kept: bool
    reason: str | None = None  # trajectory-level reject reason
    score: float | None = None
    method: str | None = None
    grounding: str | None = None  # how the short answer was found in evidence
    numbers: str | None = None  # NumberCheck of a long final answer
    judge_notes: list[str] = Field(default_factory=list)  # judge replies (tails)
    record_rejects: dict[str, list[str]] = Field(default_factory=dict)  # id->why


class FilterResult(BaseModel):
    records: list[SFTRecord]
    stats: FilterStats
    verdicts: list[TrajectoryVerdict] = Field(default_factory=list)


# -- pipeline (pure given a Judge) -----------------------------------------


async def score_trajectory(
    trajectory: Trajectory,
    item: PromptItem,
    *,
    cfg: FilterConfig,
    judge: Judge | None,
) -> Scored | str:
    """Score one structurally valid trajectory; a ``str`` is a reject reason."""
    if item.answer is None:
        return await _score_long(trajectory, item, cfg=cfg, judge=judge)
    scored = await _score_short(trajectory, item, cfg=cfg, judge=judge)
    if not cfg.require_grounded_answer or scored.score < _threshold(item, cfg):
        return scored
    grounding = await answer_grounding(trajectory, item, cfg=cfg, judge=judge)
    if grounding is None:
        return "ungrounded_answer"
    scored.grounding = grounding
    return scored


async def _score_short(
    trajectory: Trajectory,
    item: PromptItem,
    *,
    cfg: FilterConfig,
    judge: Judge | None,
) -> Scored:
    """Correctness against the gold answer (``item.answer`` is set)."""
    assert item.answer is not None
    answer = final_answer_text(trajectory)
    entries = list_entries(item)
    if entries:
        score, method = score_list(answer, entries), "list_f1"
    else:
        score = score_short_form(answer, item.answer, item.answer_aliases)
        method = "em_f1"
    if score < _threshold(item, cfg) and cfg.short_judge_fallback and judge is not None:
        correct = await judge.grade_short(
            question=item.prompt,
            gold=item.answer,
            response=answer,
            question_id=item.question_id,
        )
        if correct:
            return Scored(trajectory, 1.0, "judge_short")
    return Scored(trajectory, score, method)


async def _score_long(
    trajectory: Trajectory,
    item: PromptItem,
    *,
    cfg: FilterConfig,
    judge: Judge | None,
) -> Scored | str:
    answer = final_answer_text(trajectory)
    rubrics: Sequence[RubricItem]
    if item.rubrics:
        rubrics, method = item.rubrics, "rubrics"
    elif cfg.ungraded_policy == "keep":
        return Scored(trajectory, 1.0, "ungraded")
    elif cfg.ungraded_policy == "drop":
        return "ungraded"
    elif cfg.ungraded_policy == "judge_long":
        if not urls_in(answer):
            return "uncited_answer"
        if judge is None:
            return "no_judge"
        good = await judge.grade_long(
            question=item.prompt, response=answer, question_id=item.question_id
        )
        return Scored(trajectory, float(good), "judge_long")
    else:
        rubrics, method = cfg.default_rubrics, "default_rubrics"
    if judge is None:
        return "no_judge"
    score = await judge.grade_rubrics(
        prompt=item.prompt,
        rubrics=rubrics,
        response=answer,
        question_id=item.question_id,
    )
    return Scored(trajectory, score, method)


def _threshold(item: PromptItem, cfg: FilterConfig) -> float:
    if item.answer is None:
        return cfg.long_score_threshold
    return cfg.list_f1_threshold if list_entries(item) else cfg.short_f1_threshold


class ScoreCache(Protocol):
    """Finished trajectory scores by key (see ``trajectory_cache_key``)."""

    def get(self, key: str) -> Mapping[str, object] | None: ...

    def put(self, key: str, entry: Mapping[str, object]) -> None: ...


# Outcomes that depend on the run, not the trajectory: never cached.
_UNCACHED = frozenset({"grading_error", "no_judge"})


def trajectory_cache_key(
    fingerprint: str, item: PromptItem, trajectory: Trajectory
) -> str:
    digest = hashlib.sha256(fingerprint.encode())
    digest.update(item.model_dump_json().encode())
    for record in trajectory.records:
        digest.update(record.model_dump_json().encode())
    return digest.hexdigest()


def outcome_entry(outcome: Scored | str, notes: Sequence[str]) -> dict[str, object]:
    if isinstance(outcome, str):
        return {"reason": outcome, "notes": list(notes)}
    return {
        "score": outcome.score,
        "method": outcome.method,
        "grounding": outcome.grounding,
        "notes": list(notes),
    }


def outcome_from_entry(
    entry: Mapping[str, object], trajectory: Trajectory
) -> Scored | str | None:
    reason = entry.get("reason")
    if isinstance(reason, str):
        return reason
    score, method, grounding = (
        entry.get("score"),
        entry.get("method"),
        entry.get("grounding"),
    )
    if isinstance(score, int | float) and isinstance(method, str):
        return Scored(
            trajectory,
            float(score),
            method,
            grounding if isinstance(grounding, str) else None,
        )
    return None


@dataclass
class _Progress:
    total: int = 0
    done: int = 0
    hits: int = 0
    errors: int = 0


async def filter_records(
    records: Sequence[SFTRecord],
    items: Mapping[str, PromptItem],
    *,
    cfg: FilterConfig,
    judge: Judge | None = None,
    count_tokens: Callable[[SFTRecord], int] | None = None,
    cache: ScoreCache | None = None,
) -> FilterResult:
    """Run the whole Phase-4 policy on in-memory records.

    With ``cache``, finished scores are looked up / stored there, so a rerun
    after a cut run asks the judge only for the trajectories still missing.
    """
    stats = FilterStats(input_records=len(records))
    stats.input_by_role = dict(Counter(r.role for r in records))
    traj_rejects: Counter[str] = Counter()
    rec_rejects: Counter[str] = Counter()

    regen = [r for r in records if r.origin == "regen"]
    rewrites = [r for r in records if r.origin == "rewrite"]
    trajectories = group_trajectories(regen)
    stats.input_trajectories = len(trajectories)
    by_question: defaultdict[str, list[Trajectory]] = defaultdict(list)
    for trajectory in trajectories:
        by_question[trajectory.question_id].append(trajectory)
    stats.input_questions = len(by_question)
    for question_id, group in by_question.items():
        source = stats.by_source.setdefault(group[0].source, SourceStats())
        source.questions += 1
        source.trajectories += len(group)
        if question_id not in items:
            traj_rejects["no_prompt_item"] += len(group)

    # 1+2: structural checks, then scoring (judge calls bounded by a semaphore)
    semaphore = asyncio.Semaphore(cfg.judge_concurrency)
    fingerprint = scoring_fingerprint(cfg) if cache is not None else ""
    cached_notes: dict[str, list[str]] = {}
    progress = _Progress()

    async def _score(trajectory: Trajectory) -> Scored | str:
        try:
            return await _score_one(trajectory)
        finally:
            progress.done += 1

    async def _score_one(trajectory: Trajectory) -> Scored | str:
        item = items[trajectory.question_id]
        outcome = await _score_base(trajectory, item)
        if (
            not cfg.check_answer_numbers
            or isinstance(outcome, str)
            or item.answer is not None
            or outcome.score < _threshold(item, cfg)
        ):
            return outcome
        numbers = numbers_to_check(trajectory, item)
        if not numbers:
            outcome.numbers = "shown"
            return outcome
        key = numbers_cache_key(cfg, item, trajectory) if cache is not None else ""
        entry = cache.get(key) if cache is not None else None
        if entry is not None and entry.get("numbers") in ("judge", "made_up"):
            outcome.numbers = str(entry["numbers"])
            notes = entry.get("notes")
            if isinstance(notes, list):
                cached_notes.setdefault(item.question_id, []).extend(map(str, notes))
            return outcome
        live: Mapping[str, list[str]] = getattr(judge, "notes", {})
        before = len(live.get(item.question_id, []))
        async with semaphore:
            try:
                outcome.numbers = await check_numbers(
                    trajectory, item, numbers, cfg=cfg, judge=judge
                )
            except Exception as exc:
                logger.warning(
                    "number check failed trajectory=%s error=%s",
                    trajectory.key,
                    type(exc).__name__,
                )
                progress.errors += 1
                return "grading_error"
        if cache is not None and outcome.numbers != "unclear":
            new = live.get(item.question_id, [])[before:]
            cache.put(key, {"numbers": outcome.numbers, "notes": list(new)})
        return outcome

    async def _score_base(trajectory: Trajectory, item: PromptItem) -> Scored | str:
        reason = trajectory_reject_reason(
            trajectory,
            require_numbered_plan=cfg.require_numbered_plan,
            require_final_answer=item.kind == "short_form",
        )
        if reason is not None:
            return reason
        key = ""
        if cache is not None:
            key = trajectory_cache_key(fingerprint, item, trajectory)
            entry = cache.get(key)
            cached = outcome_from_entry(entry, trajectory) if entry else None
            if entry is not None and cached is not None:
                progress.hits += 1
                notes = entry.get("notes")
                if isinstance(notes, list) and notes:
                    cached_notes[trajectory.question_id] = [str(n) for n in notes]
                return cached
        async with semaphore:
            try:
                outcome = await score_trajectory(trajectory, item, cfg=cfg, judge=judge)
            except Exception as exc:
                logger.warning(
                    "grading failed trajectory=%s error=%s",
                    trajectory.key,
                    type(exc).__name__,
                )
                progress.errors += 1
                return "grading_error"
        uncached = isinstance(outcome, str) and outcome in _UNCACHED
        if cache is not None and not uncached:
            all_notes: Mapping[str, list[str]] = getattr(judge, "notes", {})
            cache.put(
                key, outcome_entry(outcome, all_notes.get(trajectory.question_id, []))
            )
        return outcome

    finished = asyncio.Event()

    async def _report() -> None:
        # wait_for on an event, not asyncio.sleep: tests patch sleep away
        while not finished.is_set():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(finished.wait(), timeout=cfg.progress_every_s)
            logger.info(
                "filter progress scored=%d/%d cache_hits=%d grading_errors=%d "
                "judge_calls=%s",
                progress.done,
                progress.total,
                progress.hits,
                progress.errors,
                getattr(judge, "calls", None),
            )

    verdicts: dict[str, TrajectoryVerdict] = {
        t.key: TrajectoryVerdict(
            question_id=t.question_id,
            sample_index=t.sample_index,
            source=t.source,
            kept=False,
            reason=None if t.question_id in items else "no_prompt_item",
        )
        for t in trajectories
    }
    gradable = [t for t in trajectories if t.question_id in items]
    progress.total = len(gradable)
    reporter = asyncio.create_task(_report())
    try:
        outcomes = await asyncio.gather(*(_score(t) for t in gradable))
    finally:
        finished.set()
        await reporter  # logs the final count once
    stats.grading_errors = progress.errors
    stats.cache_hits = progress.hits
    calls = getattr(judge, "calls", None)
    stats.judge_calls = calls if isinstance(calls, int) else None
    scored: defaultdict[str, list[Scored]] = defaultdict(list)
    for trajectory, outcome in zip(gradable, outcomes, strict=True):
        if isinstance(outcome, str):
            traj_rejects[outcome] += 1
            verdicts[trajectory.key].reason = outcome
        else:
            scored[outcome.trajectory.question_id].append(outcome)
            verdicts[trajectory.key].score = round(outcome.score, 4)
            verdicts[trajectory.key].method = outcome.method
            verdicts[trajectory.key].grounding = outcome.grounding
            verdicts[trajectory.key].numbers = outcome.numbers

    # 3: best trajectory per question
    kept: list[SFTRecord] = []
    kept_scores: defaultdict[str, list[float]] = defaultdict(list)
    methods: Counter[str] = Counter()
    groundings: Counter[str] = Counter()
    number_checks: Counter[str] = Counter()
    step_counts: Counter[str] = Counter()
    kept_kinds: Counter[str] = Counter()
    answer_kinds: Counter[str] = Counter()
    for question_id, candidates in scored.items():
        threshold = _threshold(items[question_id], cfg)
        best = select_best(candidates, threshold=threshold)
        for c in candidates:
            if c.score < threshold:
                traj_rejects["below_threshold"] += 1
                verdicts[c.trajectory.key].reason = "below_threshold"
            elif c is not best:
                traj_rejects["not_best"] += 1
                verdicts[c.trajectory.key].reason = "not_best"
        if best is None:
            continue
        verdict = verdicts[best.trajectory.key]
        methods[best.method] += 1
        if best.numbers:
            number_checks[best.numbers] += 1
        # 4: record-level rules on the winner
        require_final_answer = items[question_id].kind == "short_form"
        evaluated: list[tuple[SFTRecord, list[str]]] = []
        for record in best.trajectory.records:
            record = _with_tokens(record, count_tokens).model_copy(
                update={"score": best.score}
            )
            reasons = record_reject_reasons(
                record,
                max_tokens=cfg.max_tokens,
                require_final_answer=require_final_answer,
                fetch_failed_policy=cfg.fetch_failed_policy,
                max_removed_invalid_calls=cfg.max_removed_invalid_calls,
                allow_failed_last_call=cfg.allow_failed_last_call,
                require_shown_sources=cfg.require_shown_sources,
                require_call_reasons=cfg.require_call_reasons,
                require_grounded_numbers=cfg.require_grounded_numbers,
            )
            if record.role == "synthesizer" and best.numbers in _BAD_NUMBERS:
                reasons = [*reasons, "made_up_number"]
            if reasons:
                rec_rejects.update(reasons)
                verdict.record_rejects[record.record_id] = reasons
            evaluated.append((record, reasons))

        if cfg.step_drop:
            survivors, drops = step_drop(evaluated)
            step_counts.update(drops.values())
            for record_id, why in drops.items():
                if record_id not in verdict.record_rejects:
                    verdict.record_rejects[record_id] = [why]
            if any(r.role == "browser" for r in survivors):
                kept.extend(survivors)
                kept_scores[best.trajectory.source].append(best.score)
                if best.grounding:
                    groundings[best.grounding] += 1
                verdict.kept = True
                kind = items[question_id].kind
                kept_kinds[kind] += 1
                if any(r.role == "synthesizer" for r in survivors):
                    answer_kinds[kind] += 1
            else:
                traj_rejects["no_clean_browser"] += 1
                verdict.reason = "no_clean_browser"
            continue
        synth_rejected = any(r.role == "synthesizer" and rs for r, rs in evaluated)
        browser_tainted = cfg.reject_trajectory_on_browser_error and any(
            r.role == "browser" and bool(set(rs) & _TAINTING_RECORD_REASONS)
            for r, rs in evaluated
        )
        if synth_rejected or browser_tainted:
            traj_rejects["tainted_trajectory"] += 1
            verdict.reason = "tainted_trajectory"
        else:
            survivors = [r for r, rs in evaluated if not rs]
            if survivors:
                kept.extend(survivors)
                kept_scores[best.trajectory.source].append(best.score)
                if best.grounding:
                    groundings[best.grounding] += 1
                verdict.kept = True
            else:
                verdict.reason = "all_records_rejected"

    # Rewrites carry no trajectory to grade: record rules only.
    for record in rewrites:
        record = _with_tokens(record, count_tokens)
        reasons = record_reject_reasons(
            record,
            max_tokens=cfg.max_tokens,
            fetch_failed_policy=cfg.fetch_failed_policy,
            max_removed_invalid_calls=cfg.max_removed_invalid_calls,
            allow_failed_last_call=cfg.allow_failed_last_call,
            require_shown_sources=cfg.require_shown_sources,
            require_call_reasons=cfg.require_call_reasons,
            require_grounded_numbers=cfg.require_grounded_numbers,
        )
        if reasons:
            rec_rejects.update(f"rewrite:{r}" for r in reasons)
        else:
            kept.append(record)

    # 5: balancing
    balance: dict[str, int] = {}
    kept, n = cap_rewrites(
        kept, fraction=cfg.max_rewrite_browser_fraction, seed=cfg.seed
    )
    if n:
        balance["browser_rewrite"] = n
    kept, role_drops = balance_roles(
        kept, max_fraction=cfg.max_role_fraction, seed=cfg.seed
    )
    balance.update({f"role:{role}": n for role, n in role_drops.items()})

    # stats
    stats.kept_records = len(kept)
    kept_regen = [r for r in kept if r.origin == "regen"]
    stats.kept_questions = len({r.question_id for r in kept_regen})
    stats.recovered_fetch_failed = sum(
        1 for r in kept if _has_fetch_failure(r) == (True, False)
    )
    stats.question_yield = (
        stats.kept_questions / stats.input_questions if stats.input_questions else 0.0
    )
    stats.kept_by_role = dict(Counter(r.role for r in kept))
    stats.kept_by_origin = dict(Counter(r.origin for r in kept))
    for source_name, source in stats.by_source.items():
        mine = [r for r in kept_regen if r.source == source_name]
        source.kept_questions = len({r.question_id for r in mine})
        source.kept_records = len(mine)
        values = kept_scores.get(source_name, [])
        source.mean_kept_score = round(sum(values) / len(values), 4) if values else None
        stats.source_yield[source_name] = round(source.question_yield, 4)
    stats.score_methods = dict(methods)
    stats.answer_grounding = dict(groundings)
    stats.answer_numbers = dict(number_checks)
    stats.trajectory_rejects = {k: v for k, v in traj_rejects.items() if v}
    stats.record_rejects = dict(rec_rejects)
    stats.balance_drops = balance
    stats.filter_policy = "step_drop" if cfg.step_drop else "trajectory"
    if cfg.step_drop:
        regen_ids = {t.question_id for t in trajectories if t.question_id in items}
        stats.input_by_kind = dict(Counter(items[q].kind for q in regen_ids))
        stats.kept_by_kind = dict(kept_kinds)
        stats.kept_with_answer = sum(answer_kinds.values())
        stats.kept_with_answer_by_kind = dict(answer_kinds)
        stats.step_drops = dict(step_counts)
    notes: Mapping[str, list[str]] = getattr(judge, "notes", {})
    for verdict in verdicts.values():
        verdict.judge_notes = [
            *cached_notes.get(verdict.question_id, []),
            *notes.get(verdict.question_id, []),
        ]
    kept_ids = {r.record_id for r in kept}
    for trajectory in trajectories:
        verdict = verdicts[trajectory.key]
        if verdict.kept and not any(
            r.record_id in kept_ids for r in trajectory.records
        ):
            verdict.kept, verdict.reason = False, "balanced_out"
    return FilterResult(records=kept, stats=stats, verdicts=list(verdicts.values()))


def _with_tokens(
    record: SFTRecord, count_tokens: Callable[[SFTRecord], int] | None
) -> SFTRecord:
    if record.n_tokens is not None or count_tokens is None:
        return record
    return record.model_copy(update={"n_tokens": count_tokens(record)})


# -- I/O ----------------------------------------------------------------------


def expand_record_paths(paths: Sequence[Path]) -> list[Path]:
    """Files as given; directories expand to their ``records-*.jsonl`` shards."""
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(path.glob("records-*.jsonl")))
        else:
            files.append(path)
    return files


def read_records(paths: Sequence[Path]) -> list[SFTRecord]:
    """Load records, last one wins on a duplicate ``record_id``."""
    records: dict[str, SFTRecord] = {}
    for path in expand_record_paths(paths):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = SFTRecord.model_validate_json(line)
                    records[record.record_id] = record
    return list(records.values())


def read_prompt_map(path: Path) -> dict[str, PromptItem]:
    items: dict[str, PromptItem] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = PromptItem.model_validate_json(line)
                items.setdefault(item.question_id, item)
    return items


def hf_token_counter(
    tokenizer_name: str,
    *,
    thinking: bool = False,
    chat_template: str | None = None,
) -> Callable[[SFTRecord], int]:
    """Count tokens with the policy tokenizer's chat template (tools included)."""
    from transformers import AutoTokenizer

    from mas_deepr_eden.sft.export_llamafactory import _hf_messages

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    tpl_kwargs: dict[str, Any] = {}
    if chat_template is not None:
        tpl_kwargs["chat_template"] = chat_template
    if thinking:
        tpl_kwargs["enable_thinking"] = True

    def _count(record: SFTRecord) -> int:
        messages: list[Any]
        try:
            messages = list(_hf_messages(record, thinking=thinking))
        except ValueError:
            messages = [m.model_dump(exclude_none=True) for m in record.messages]
        ids = tokenizer.apply_chat_template(
            messages,
            tools=[t.model_dump() for t in record.tools] or None,
            tokenize=True,
            return_dict=False,  # transformers 5 returns a 2-key BatchEncoding
            **tpl_kwargs,
        )
        return len(ids)

    return _count


def load_config(path: Path | None, overrides: Sequence[str] = ()) -> FilterConfig:
    data: dict[str, object] = {}
    if path is not None:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"{path}: config must be a YAML mapping")
        data = {str(k): v for k, v in loaded.items()}
    for override in overrides:
        key, sep, raw = override.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"override {override!r} is not key=value")
        data[key.strip().replace("-", "_")] = yaml.safe_load(raw)
    return FilterConfig.model_validate(data)


def needs_judge(items: Iterable[PromptItem], cfg: FilterConfig) -> bool:
    for item in items:
        if item.answer is not None:
            if cfg.short_judge_fallback:
                return True
        elif item.rubrics or cfg.ungraded_policy in ("judge_long", "default_rubrics"):
            return True
    return False


class FileScoreCache:
    """``ScoreCache`` over an append-only JSONL file.

    One line per finished trajectory, flushed as it comes, so a killed run
    loses at most the scores in flight. A torn last line is skipped on load
    and a newline is put before the next append.
    """

    def __init__(self, path: Path, seeds: Sequence[Path] = ()) -> None:
        self.path = path
        self._entries: dict[str, dict[str, object]] = {}
        self._handle: IO[str] | None = None
        self.seeded = 0
        for source in [*seeds, path]:
            if not source.exists():
                continue
            with source.open(encoding="utf-8") as handle:
                for line in handle:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(row, dict) and isinstance(row.get("key"), str):
                        self._entries[row["key"]] = row
            if source != path:
                self.seeded = len(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str) -> Mapping[str, object] | None:
        return self._entries.get(key)

    def put(self, key: str, entry: Mapping[str, object]) -> None:
        row = {"key": key, **entry}
        self._entries[key] = row
        if self._handle is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            torn = False
            if self.path.exists() and self.path.stat().st_size > 0:
                with self.path.open("rb") as handle:
                    handle.seek(-1, 2)
                    torn = handle.read(1) != b"\n"
            self._handle = self.path.open("a", encoding="utf-8")
            if torn:
                self._handle.write("\n")
        self._handle.write(json.dumps(row) + "\n")
        self._handle.flush()

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


class TooManyGradingErrorsError(RuntimeError):
    """The judge failed on too many trajectories: outputs not written."""


def allowed_grading_errors(cfg: FilterConfig, graded: int) -> int:
    return max(5, int(cfg.max_grading_error_fraction * graded))


async def run_filter(cfg: FilterConfig, judge: Judge | None = None) -> FilterStats:
    """Load, filter, and write kept records + the stats JSON (atomically).

    Raises ``TooManyGradingErrorsError`` (nothing written; the cache keeps
    the finished scores) when the judge failed on too many trajectories.
    """
    records = read_records(cfg.records)
    items = read_prompt_map(cfg.prompts)
    used = {r.question_id for r in records}
    if judge is None and needs_judge((items[q] for q in used if q in items), cfg):
        judge = MasDeeprJudge(cfg)
    chat_template_str = (
        cfg.chat_template.read_text(encoding="utf-8")
        if cfg.chat_template is not None
        else None
    )
    counter = (
        hf_token_counter(
            cfg.tokenizer, thinking=cfg.thinking, chat_template=chat_template_str
        )
        if cfg.tokenizer
        else None
    )
    cache = FileScoreCache(cfg.cache_path(), cfg.cache_seed) if cfg.use_cache else None
    if cache is not None and cfg.cache_seed:
        logger.info(
            "score cache: %d entries after %d seed file(s)",
            cache.seeded,
            len(cfg.cache_seed),
        )
    logger.info(
        "filtering %d records, %d prompt items, %d cached scores",
        len(records),
        len(items),
        len(cache) if cache is not None else 0,
    )
    try:
        result = await filter_records(
            records, items, cfg=cfg, judge=judge, count_tokens=counter, cache=cache
        )
    finally:
        if cache is not None:
            cache.close()
    result.stats.records_fingerprint = records_fingerprint(
        expand_record_paths(cfg.records)
    )
    allowed = allowed_grading_errors(cfg, result.stats.input_trajectories)
    if result.stats.grading_errors > allowed:
        raise TooManyGradingErrorsError(
            f"{result.stats.grading_errors} grading errors > {allowed} allowed "
            f"(of {result.stats.input_trajectories} trajectories): judge down? "
            "Nothing written; rerun resumes from the cache."
        )
    cfg.out.parent.mkdir(parents=True, exist_ok=True)
    # Stats last: data_ready.py takes <out>.stats.json as "filter finished".
    cfg.stats_path().unlink(missing_ok=True)
    kept = "".join(r.model_dump_json() + "\n" for r in result.records).encode()
    atomic_write_text(cfg.out, kept.decode())
    result.stats.out_bytes = len(kept)
    result.stats.out_sha256 = hashlib.sha256(kept).hexdigest()
    atomic_write_text(
        cfg.verdicts_path(),
        "".join(v.model_dump_json() + "\n" for v in result.verdicts),
    )
    atomic_write_text(
        cfg.stats_path(), json.dumps(result.stats.model_dump(), indent=2) + "\n"
    )
    return result.stats


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--config", type=Path, help="YAML FilterConfig")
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
    try:
        stats = asyncio.run(run_filter(cfg))
    except TooManyGradingErrorsError as exc:
        logger.error("filter FAILED: %s", exc)
        return 1
    logger.info("filter done %s", stats.model_dump_json())
    return 0


if __name__ == "__main__":
    sys.exit(main())
