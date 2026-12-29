"""Checkpoint evaluation during SFT: eval sets, next-turn probe, scoring, W&B.

One checkpoint = one directory ``<eval_root>/step-<N>/`` (written by
``jobs/sft/eval_ckpt.sbatch``)::

    probe.json                  next-turn probe (no tools run)
    gen/<set>/records-*.jsonl   agentic runs (``sft.generate``, student spec)
    metrics.json                ``score``: no judge (EM/F1, format, health)
    graded.json                 ``grade``: judge (long answers, rubrics,
                                short-answer fallback), later and batched

Subcommands::

    build-sets  held-out in-domain set (validation questions of the pool) +
                FRAMES / ResearchQA samples, as PromptItem JSONL
    probe       vLLM endpoint + validation records -> probe.json
    score       gen/<set> -> metrics.json (+ W&B)
    grade       gen/<set> -> graded.json with the judge (+ W&B)
    prune       delete eval weights except the best k / final / KEEP

Scoring reuses ``sft.filter`` (same rules that built the data). Metrics go
to the W&B run ``<sft run>-eval`` with x-axis ``train/global_step``. Only
ids, counts and scores are logged -- never prompt or answer text.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from mas_deepr_eden.sft.export_llamafactory import is_validation
from mas_deepr_eden.sft.filter import (
    FINAL_ANSWER_MARKER,
    MCP_FAILURE_MARKER,
    FilterConfig,
    Judge,
    Scored,
    Trajectory,
    final_answer_text,
    group_trajectories,
    n_tool_calls,
    read_prompt_map,
    read_records,
    record_reject_reasons,
    score_trajectory,
    trajectory_reject_reason,
)
from mas_deepr_eden.sft.generate import atomic_write_text, is_transient
from mas_deepr_eden.sft.grounding import urls_in
from mas_deepr_eden.sft.schema import ChatMessage, PromptItem, RubricItem, SFTRecord
from mas_deepr_eden.thinking import normalize_reasoning, split_thinking

logger = logging.getLogger(__name__)

Row = dict[str, Any]
EVAL_SETS = ("indomain", "frames", "research_qa")
SHORT_SOURCES_DEFAULT = ("musique", "2wiki", "popqa", "bioasq")
_STEP_RE = re.compile(r"step-(\d+)")


# -- config -----------------------------------------------------------------


class EvalConfig(BaseModel):
    """``sft/configs/eval_ckpt.yaml``."""

    model_config = ConfigDict(extra="forbid")

    # build-sets
    prompts: Path = Path("runs/data/prompts_v2.jsonl")
    sets_dir: Path = Path("runs/data/eval")
    val_fraction: float = 0.05  # = export --val-fraction (same hash split)
    n_short: int = 100
    n_long: int = 100
    n_frames: int = 100
    n_research_qa: int = 100
    sample_seed: int = 0
    # probe
    probe_per_role: int = 100
    probe_concurrency: int = 16
    probe_max_tokens: int = 2048
    probe_temperature: float = 0.0
    thinking: bool = False
    disable_thinking_in_request: bool = False
    # score / grade
    short_threshold: float = 0.9  # = filter short_f1_threshold
    list_threshold: float = 0.8  # = filter list_f1_threshold
    # Judge-based grading: FilterConfig overrides (judge endpoint by --set).
    grade: dict[str, Any] = Field(
        default_factory=lambda: {
            "short_judge_fallback": True,
            "require_grounded_answer": False,  # correctness only, not grounding
            "ungraded_policy": "judge_long",
            "long_pass": "lenient",
            "judge_votes": 3,
        }
    )
    keep_best: int = 2
    # Tool-server health: share of tool calls that failed in transport (not
    # the model's arguments) above this = infrastructure broke during the
    # run -> score writes metrics.suspect.json instead, exit 2 (rerun).
    max_mcp_failed_share: float = 0.25


def load_config(path: Path | None, overrides: Sequence[str] = ()) -> EvalConfig:
    data: Row = {}
    if path is not None:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for item in overrides:
        key, _, value = item.partition("=")
        data[key] = yaml.safe_load(value)
    return EvalConfig.model_validate(data)


# -- build-sets ------------------------------------------------------------


def _stable(text: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()


def pick_round_robin(
    items: Sequence[PromptItem], n: int, *, seed: int = 0
) -> list[PromptItem]:
    """``n`` items, sources taking turns (stable order within a source)."""
    by_source: defaultdict[str, list[PromptItem]] = defaultdict(list)
    for item in sorted(items, key=lambda i: _stable(i.question_id, seed)):
        by_source[item.source].append(item)
    picked: list[PromptItem] = []
    while len(picked) < n and any(by_source.values()):
        for source in sorted(by_source):
            if by_source[source] and len(picked) < n:
                picked.append(by_source[source].pop(0))
    return picked


def indomain_set(
    pool: Sequence[PromptItem],
    *,
    val_fraction: float,
    n_short: int,
    n_long: int,
    seed: int = 0,
) -> list[PromptItem]:
    """Held-out in-domain questions: drawn from the validation questions of
    the pool, so they are never trained on (export also drops them)."""
    val = [i for i in pool if is_validation(i.question_id, val_fraction)]
    short = [i for i in val if i.kind == "short_form" and i.answer]
    long = [i for i in val if i.kind == "long_form"]
    return pick_round_robin(short, n_short, seed=seed) + pick_round_robin(
        long, n_long, seed=seed
    )


def question_to_item(question: Any) -> PromptItem:
    """mas-deepr ``Question`` -> ``PromptItem`` (rubrics kept for the judge)."""
    rubrics = (
        [RubricItem(criterion=r.criterion, weight=r.weight) for r in question.rubrics]
        if question.rubrics
        else None
    )
    return PromptItem(
        question_id=question.question_id,
        source=question.source,
        prompt=question.prompt,
        kind="long_form" if rubrics else "short_form",
        answer=question.answer,
        answer_aliases=list(question.answer_aliases),
        rubrics=rubrics,
        metadata={"split": question.split},
    )


def write_items(path: Path, items: Iterable[PromptItem]) -> int:
    rows = [item.model_dump_json() + "\n" for item in items]
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, "".join(rows))
    return len(rows)


def build_sets(cfg: EvalConfig) -> dict[str, int]:
    from mas_deepr.config import Settings  # type: ignore[import-untyped, unused-ignore]
    from mas_deepr.data.frames import (  # type: ignore[import-untyped, unused-ignore]
        load_frames,
    )
    from mas_deepr.data.research_qa import (  # type: ignore[import-untyped, unused-ignore]
        load_research_qa,
    )

    pool = list(read_prompt_map(cfg.prompts).values())
    counts = {
        "indomain": write_items(
            cfg.sets_dir / "indomain.jsonl",
            indomain_set(
                pool,
                val_fraction=cfg.val_fraction,
                n_short=cfg.n_short,
                n_long=cfg.n_long,
                seed=cfg.sample_seed,
            ),
        )
    }
    settings = Settings()
    frames = load_frames(settings, limit=cfg.n_frames, sample_seed=cfg.sample_seed)
    counts["frames"] = write_items(
        cfg.sets_dir / "frames.jsonl", (question_to_item(q) for q in frames)
    )
    rqa = load_research_qa(
        settings, limit=cfg.n_research_qa, sample_seed=cfg.sample_seed
    )
    counts["research_qa"] = write_items(
        cfg.sets_dir / "research_qa.jsonl", (question_to_item(q) for q in rqa)
    )
    return counts


# -- next-turn probe -------------------------------------------------------


class ProbeCase(BaseModel):
    record_id: str
    role: str
    messages: list[ChatMessage]  # prompt: everything before the target turn
    tools: list[Row]
    target: ChatMessage


def probe_cases(
    records: Sequence[SFTRecord], *, per_role: int, seed: int = 0
) -> list[ProbeCase]:
    """Per role, ``per_role`` records (stable sample), each cut before one
    assistant turn picked by hash -- first, middle and final turns alike."""
    by_role: defaultdict[str, list[SFTRecord]] = defaultdict(list)
    for record in sorted(records, key=lambda r: _stable(r.record_id, seed)):
        by_role[record.role].append(record)
    cases: list[ProbeCase] = []
    for role in sorted(by_role):
        for record in by_role[role][:per_role]:
            turns = [i for i, m in enumerate(record.messages) if m.role == "assistant"]
            if not turns:
                continue
            index = turns[int(_stable(record.record_id, seed + 1), 16) % len(turns)]
            cases.append(
                ProbeCase(
                    record_id=record.record_id,
                    role=role,
                    messages=record.messages[:index],
                    tools=[t.model_dump() for t in record.tools],
                    target=record.messages[index],
                )
            )
    return cases


class ProbeReply(BaseModel):
    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[tuple[str, str]] = Field(default_factory=list)  # name, args
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    error: str | None = None


def _required(tool: Row) -> set[str]:
    params = (tool.get("function") or {}).get("parameters") or {}
    return set(params.get("required") or [])


def score_probe(case: ProbeCase, reply: ProbeReply) -> dict[str, float | None]:
    """Per-case checks; ``None`` = not applicable to this case."""
    if reply.error is not None:
        return {"error": 1.0}
    tools = {str((t.get("function") or {}).get("name")): t for t in case.tools}
    want_call = bool(case.target.tool_calls)
    got_call = bool(reply.tool_calls)
    names_ok = all(name in tools for name, _ in reply.tool_calls)
    args_ok = True
    for name, raw in reply.tool_calls:
        try:
            args = json.loads(raw or "{}")
        except json.JSONDecodeError:
            args_ok = False
            continue
        if not isinstance(args, dict) or (
            name in tools and not _required(tools[name]) <= set(args)
        ):
            args_ok = False
    target_text = case.target.content or ""
    wants_final = FINAL_ANSWER_MARKER in target_text
    has_reasoning = bool(reply.reasoning_content.strip())
    result: dict[str, float | None] = {
        "error": 0.0,
        "action_match": float(want_call == got_call),
        "raw_tool_call_text": float("<tool_call>" in reply.content),
        "tool_name_valid": float(names_ok) if got_call else None,
        "args_valid": float(args_ok) if got_call else None,
        "reason_written": (
            float(bool(reply.content.strip()) or has_reasoning)
            if got_call and case.role == "browser"
            else None
        ),
        "final_answer": (
            float(FINAL_ANSWER_MARKER in reply.content) if wants_final else None
        ),
        "finish_length": float(reply.finish_reason == "length"),
        "len_ratio": (
            len(reply.content) / len(target_text)
            if target_text and not got_call and not want_call
            else None
        ),
    }
    if case.target.reasoning_content or has_reasoning:
        result["thinking_present"] = float(has_reasoning)
    return result


def aggregate_probe(
    cases: Sequence[ProbeCase], replies: Sequence[ProbeReply]
) -> dict[str, float]:
    """``probe/<role|all>/<check>`` means (+ token / latency telemetry)."""
    values: defaultdict[str, list[float]] = defaultdict(list)
    for case, reply in zip(cases, replies, strict=True):
        for key, value in score_probe(case, reply).items():
            if value is None:
                continue
            values[f"probe/{case.role}/{key}"].append(value)
            values[f"probe/all/{key}"].append(value)
    out = {
        key: (statistics.median(v) if key.endswith("len_ratio") else statistics.mean(v))
        for key, v in values.items()
    }
    out["probe/all/n"] = float(len(cases))
    ok = [r for r in replies if r.error is None]
    if ok:
        out["probe/all/prompt_tokens"] = float(sum(r.prompt_tokens for r in ok))
        out["probe/all/completion_tokens"] = float(sum(r.completion_tokens for r in ok))
        out["probe/all/latency_s_p50"] = statistics.median(r.latency_s for r in ok)
    return out


async def run_probe(
    cases: Sequence[ProbeCase],
    *,
    base_url: str,
    model: str,
    concurrency: int,
    max_tokens: int,
    temperature: float,
    disable_thinking_in_request: bool = False,
) -> list[ProbeReply]:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        base_url=base_url, api_key=os.environ.get("MAS_SLM_API_KEY", "EMPTY")
    )
    semaphore = asyncio.Semaphore(concurrency)
    extra_body = (
        {"chat_template_kwargs": {"enable_thinking": False}}
        if disable_thinking_in_request
        else None
    )

    async def _one(case: ProbeCase) -> ProbeReply:
        messages = [m.model_dump(exclude_none=True) for m in case.messages]
        async with semaphore:
            start = time.monotonic()
            try:
                async for attempt in AsyncRetrying(
                    retry=retry_if_exception(is_transient),
                    stop=stop_after_attempt(4),
                    wait=wait_exponential_jitter(initial=2, max=30),
                    reraise=True,
                ):
                    with attempt:
                        response = await client.chat.completions.create(
                            model=model,
                            messages=messages,  # type: ignore[arg-type]
                            tools=case.tools or None,  # type: ignore[arg-type]
                            max_tokens=max_tokens,
                            temperature=temperature,
                            extra_body=extra_body,
                        )
            except Exception as exc:
                logger.warning(
                    "probe %s failed: %s", case.record_id, type(exc).__name__
                )
                return ProbeReply(error=type(exc).__name__)
        choice = response.choices[0]
        usage = response.usage
        raw_content = choice.message.content or ""
        raw_rc = getattr(choice.message, "reasoning_content", None) or getattr(
            choice.message, "reasoning", None
        )
        if raw_rc is None and ("<think>" in raw_content or "</think>" in raw_content):
            rc, content = split_thinking(raw_content)
        else:
            rc = normalize_reasoning(raw_rc) if isinstance(raw_rc, str) else None
            content = raw_content
        return ProbeReply(
            content=content,
            reasoning_content=rc or "",
            tool_calls=[
                (call.function.name, call.function.arguments)
                for call in choice.message.tool_calls or []
                if call.type == "function"
            ],
            finish_reason=choice.finish_reason,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            latency_s=time.monotonic() - start,
        )

    try:
        return list(await asyncio.gather(*(_one(c) for c in cases)))
    finally:
        await client.close()


# -- score (no judge) -------------------------------------------------------


def _mean(values: Sequence[float]) -> float | None:
    return statistics.mean(values) if values else None


def _no_judge_cfg(cfg: EvalConfig) -> FilterConfig:
    return FilterConfig(
        records=[],
        prompts=Path("-"),
        out=Path("-"),
        short_f1_threshold=cfg.short_threshold,
        list_f1_threshold=cfg.list_threshold,
        short_judge_fallback=False,
        require_grounded_answer=False,
        ungraded_policy="keep",
    )


def _threshold(item: PromptItem, cfg: EvalConfig) -> float:
    return (
        cfg.list_threshold
        if item.metadata.get("type") == "list"
        else (cfg.short_threshold)
    )


_NOT_GRADED = frozenset({"ungraded", "no_judge"})


def _counted_score(
    outcome: Scored | str | None, item: PromptItem, *, judged: bool
) -> float | None:
    """Score a question counts with, or None when it is left out (long
    answer and no judge ran on it). Short: anything not scored is 0."""
    if isinstance(outcome, Scored):
        return None if outcome.method in _NOT_GRADED else outcome.score
    if item.kind == "short_form" or (judged and outcome not in _NOT_GRADED):
        return 0.0
    return None


async def _scores(
    trajectories: Sequence[Trajectory],
    items: Mapping[str, PromptItem],
    fcfg: FilterConfig,
    judge: Judge | None,
) -> dict[str, Scored | str]:
    """question_id -> Scored or reject reason (first sample per question)."""
    first: dict[str, Trajectory] = {}
    for trajectory in trajectories:
        if trajectory.question_id in items:
            first.setdefault(trajectory.question_id, trajectory)
    semaphore = asyncio.Semaphore(fcfg.judge_concurrency)

    async def _one(trajectory: Trajectory) -> Scored | str:
        item = items[trajectory.question_id]
        reason = trajectory_reject_reason(
            trajectory, require_final_answer=item.kind == "short_form"
        )
        if reason is not None:
            return reason
        async with semaphore:
            try:
                return await score_trajectory(trajectory, item, cfg=fcfg, judge=judge)
            except Exception as exc:
                logger.warning(
                    "scoring failed %s: %s", trajectory.question_id, type(exc).__name__
                )
                return "grading_error"

    results = await asyncio.gather(*(_one(t) for t in first.values()))
    return dict(zip(first, results, strict=True))


def score_set(
    name: str,
    items: Mapping[str, PromptItem],
    records: Sequence[SFTRecord],
    outcomes: Mapping[str, Scored | str],
    cfg: EvalConfig,
    *,
    prefix: str = "eval",
    judged: bool = False,
) -> dict[str, float]:
    """Metrics of one eval set. Questions that never ran count as 0.

    Long answers get a score only from a judge: without one (``judged``
    False) they are left out of ``long/score``; with one, a long question
    that failed or never ran counts 0 (else a checkpoint that breaks on most
    of ResearchQA would outscore a sound one).
    """
    out: dict[str, float] = {}
    trajectories = {t.question_id: t for t in reversed(group_trajectories(records))}
    planned = list(items.values())
    p = f"{prefix}/{name}"
    out[f"{p}/n"] = float(len(planned))
    out[f"{p}/ran"] = len([q for q in planned if q.question_id in trajectories]) / max(
        1, len(planned)
    )
    struct_ok = [
        float(not isinstance(outcomes.get(q.question_id), str))
        for q in planned
        if q.question_id in trajectories
    ]
    out[f"{p}/structure_ok"] = _mean(struct_ok) or 0.0
    # Reject reasons of the outcome (no_manager, missing_final_answer, ...).
    reasons = Counter(
        o for q in planned if isinstance(o := outcomes.get(q.question_id), str)
    )
    for reason, count in reasons.items():
        out[f"{p}/reject/{reason}"] = count / max(1, len(planned))

    groups: dict[str, list[PromptItem]] = {
        "short": [q for q in planned if q.kind == "short_form"],
        "long": [q for q in planned if q.kind == "long_form"],
    }
    for kind, group in groups.items():
        if not group:
            continue
        scores: list[float] = []
        correct: list[float] = []
        cited: list[float] = []
        for item in group:
            outcome = outcomes.get(item.question_id)
            score = _counted_score(outcome, item, judged=judged)
            if score is not None:
                scores.append(score)
                correct.append(float(score >= _threshold(item, cfg)))
            trajectory = trajectories.get(item.question_id)
            answer = final_answer_text(trajectory) if trajectory else ""
            cited.append(float(bool(answer) and bool(urls_in(answer))))
        if scores:
            out[f"{p}/{kind}/score"] = statistics.mean(scores)
        if kind == "short" and correct:
            out[f"{p}/{kind}/acc"] = statistics.mean(correct)
        out[f"{p}/{kind}/answered_cited"] = statistics.mean(cited)

    by_source: defaultdict[str, list[float]] = defaultdict(list)
    for item in planned:
        score = _counted_score(outcomes.get(item.question_id), item, judged=judged)
        if score is not None:
            by_source[item.source].append(score)
    for source, values in by_source.items():
        out[f"{p}/by_source/{source}"] = statistics.mean(values)

    # Format / behaviour of every record (filter's own rules, no judge).
    reasons_per_record: Counter[str] = Counter()
    for record in records:
        for reason in set(
            record_reject_reasons(
                record,
                require_final_answer=False,
                allow_failed_last_call=True,
                require_shown_sources=True,
                require_call_reasons=True,
            )
        ):
            reasons_per_record[reason] += 1
    for reason, count in reasons_per_record.items():
        out[f"{p}/records/{reason}"] = count / max(1, len(records))
    # Tool-server health, apart from the model: the MCP client marks every
    # failure "[mcp_call_failed: <Type>: ...]"; ToolError = the tool ran and
    # refused (bad arguments: the model's fault), any other type = transport.
    calls = [m.content or "" for r in records for m in r.messages if m.role == "tool"]
    if calls:
        transport = sum(1 for c in calls if _transport_failure(c))
        out[f"{p}/tools/calls"] = float(len(calls))
        out[f"{p}/tools/transport_failed"] = transport / len(calls)
    browsers = [r for r in records if r.role == "browser"]
    if browsers:
        out[f"{p}/browser/tool_calls_mean"] = statistics.mean(
            n_tool_calls(r) for r in browsers
        )
        out[f"{p}/browser/per_question"] = len(browsers) / max(1, len(trajectories))
    tokens = [r.n_tokens for r in records if r.n_tokens]
    if tokens:
        out[f"{p}/record_tokens_max"] = float(max(tokens))
    return out


def read_run_stats(gen_dir: Path) -> dict[str, float]:
    path = gen_dir / "run_stats.json"
    if not path.exists():
        return {}
    stats = json.loads(path.read_text(encoding="utf-8"))
    keys = ("ok", "failed", "empty", "prompt_tokens", "completion_tokens", "llm_calls")
    out = {k: float(stats[k]) for k in keys if isinstance(stats.get(k), int | float)}
    if isinstance(stats.get("elapsed_s"), int | float):
        out["elapsed_s"] = float(stats["elapsed_s"])
    return out


def progress_score(metrics: Mapping[str, float], *, graded: bool) -> float | None:
    """Test-subset progress summary (DR-Tulu style): fixed FRAMES/ResearchQA
    subsets, same questions at every evaluated checkpoint. Only shows that SFT
    improves; never used to pick the final model (= end of training).

    No judge: FRAMES acc + ResearchQA answered-with-citation. Graded: FRAMES
    acc + ResearchQA rubric score.
    """
    pre = "graded" if graded else "eval"
    keys = (
        f"{pre}/frames/short/acc",
        f"{pre}/research_qa/long/score"
        if graded
        else f"{pre}/research_qa/long/answered_cited",
    )
    values = [metrics[k] for k in keys if k in metrics]
    return statistics.mean(values) if len(values) == len(keys) else None


def _set_items(sets_dir: Path, name: str) -> dict[str, PromptItem]:
    return read_prompt_map(sets_dir / f"{name}.jsonl")


def score_step(step_dir: Path, cfg: EvalConfig) -> dict[str, float]:
    """``metrics.json`` for one checkpoint (no judge)."""
    metrics: dict[str, float] = {}
    probe_path = step_dir / "probe.json"
    if probe_path.exists():
        metrics.update(json.loads(probe_path.read_text(encoding="utf-8")))
    fcfg = _no_judge_cfg(cfg)
    for name in EVAL_SETS:
        gen_dir = step_dir / "gen" / name
        set_path = cfg.sets_dir / f"{name}.jsonl"
        if not gen_dir.exists() or not set_path.exists():
            continue
        items = _set_items(cfg.sets_dir, name)
        records = read_records([gen_dir])
        trajectories = group_trajectories(records)
        outcomes = asyncio.run(_scores(trajectories, items, fcfg, None))
        metrics.update(score_set(name, items, records, outcomes, cfg))
        for key, value in read_run_stats(gen_dir).items():
            metrics[f"eval/{name}/run/{key}"] = value
    select = progress_score(metrics, graded=False)
    if select is not None:
        metrics["progress/interim"] = select
    return metrics


class GradingFailedError(RuntimeError):
    """Too many judge failures for a step: its graded.json is not written."""


def grade_step(
    step_dir: Path, cfg: EvalConfig, judge_overrides: Row
) -> dict[str, float]:
    """``graded.json`` for one checkpoint: judge-based (long answers,
    ResearchQA rubrics, short-answer judge fallback)."""
    from mas_deepr_eden.sft.filter import MasDeeprJudge

    fcfg = FilterConfig.model_validate(
        {
            **_no_judge_cfg(cfg).model_dump(),
            **cfg.grade,
            **judge_overrides,
            "out": str(step_dir / "graded.verdicts.jsonl"),  # judge telemetry dir
            "run_id": f"grade-{step_dir.name}",
        }
    )
    judge = MasDeeprJudge(fcfg)
    metrics: dict[str, float] = {}
    errors = graded = 0
    for name in EVAL_SETS:
        gen_dir = step_dir / "gen" / name
        if not gen_dir.exists() or not (cfg.sets_dir / f"{name}.jsonl").exists():
            continue
        items = _set_items(cfg.sets_dir, name)
        records = read_records([gen_dir])
        outcomes = asyncio.run(_scores(group_trajectories(records), items, fcfg, judge))
        graded += len(outcomes)
        errors += sum(1 for o in outcomes.values() if o == "grading_error")
        # A dead judge would count every question 0: no graded.json, rerun.
        if errors > max(3, int(0.02 * graded)):
            raise GradingFailedError(
                f"{step_dir.name}: {errors} grading errors in {graded} questions"
            )
        metrics.update(
            {
                k: v
                for k, v in score_set(
                    name, items, records, outcomes, cfg, prefix="graded", judged=True
                ).items()
                if "/records/" not in k and "/browser/" not in k
            }
        )
    select = progress_score(metrics, graded=True)
    if select is not None:
        metrics["progress/graded"] = select
    return metrics


# -- W&B --------------------------------------------------------------------


def step_of(step_dir: Path) -> int:
    match = _STEP_RE.search(step_dir.name)
    if match is None:
        raise ValueError(f"not a step-<N> directory: {step_dir}")
    return int(match.group(1))


def log_wandb(
    metrics: Mapping[str, float], *, step: int, run_id: str, group: str, label: str
) -> bool:
    """Append one point to the eval run (x = ``train/global_step``)."""
    if not os.environ.get("WANDB_API_KEY") or os.environ.get("OBS_WANDB") == "0":
        return False
    try:
        import wandb

        run = wandb.init(
            project=os.environ.get("WANDB_PROJECT") or "mas-deepr-eden",
            id=run_id,
            name=run_id,
            group=group,
            job_type="eval",
            resume="allow",
        )
        run.define_metric("train/global_step")
        run.define_metric("*", step_metric="train/global_step")
        run.log({**metrics, "train/global_step": step})
        run.summary[f"last_{label}_step"] = step
        run.finish()
    except Exception as exc:  # never fail an eval job for W&B
        logger.warning("W&B log failed: %s", exc)
        return False
    return True


def read_identity(output_dir: Path | None) -> tuple[str, str] | None:
    """(eval run id, group) from the SFT run's ``wandb_run.json``."""
    if output_dir is None:
        return None
    path = output_dir / "wandb_run.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return f"{data['run_id']}-eval", str(data["group"])


# -- prune ------------------------------------------------------------------


def prune(eval_root: Path, *, keep: int) -> list[Path]:
    """Delete weights of evaluated checkpoints except the best ``keep`` (by
    graded, else interim progress score), ``final`` and ``KEEP``-marked."""
    ranked: list[tuple[float, Path]] = []
    for step_dir in sorted(eval_root.glob("step-*")):
        score = None
        for name, key in (
            ("graded.json", "progress/graded"),
            ("metrics.json", "progress/interim"),
        ):
            path = step_dir / name
            if path.exists():
                score = json.loads(path.read_text(encoding="utf-8")).get(key)
                if score is not None:
                    break
        if score is not None:
            ranked.append((float(score), step_dir))
    ranked.sort(key=lambda pair: (pair[0], step_of(pair[1])), reverse=True)
    removed: list[Path] = []
    for _, step_dir in ranked[keep:]:
        if (step_dir / "KEEP").exists() or step_dir.name.endswith("-final"):
            continue
        for weights in step_dir.glob("*.safetensors"):
            weights.unlink()
            removed.append(weights)
    return removed


# -- CLI --------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "command",
        choices=["build-sets", "probe", "score", "grade", "prune", "log", "summary"],
    )
    parser.add_argument(
        "--config", type=Path, default=Path("sft/configs/eval_ckpt.yaml")
    )
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--step-dir", type=Path, help="<eval_root>/step-<N>")
    parser.add_argument("--eval-root", type=Path, help="for grade (all steps) / prune")
    parser.add_argument("--sft-output-dir", type=Path, help="has wandb_run.json")
    parser.add_argument("--records", type=Path, help="probe: validation records")
    parser.add_argument("--base-url", help="probe: policy endpoint (…/v1)")
    parser.add_argument("--model", default="policy")
    parser.add_argument(
        "--judge", action="append", default=[], help="grade: FilterConfig key=value"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(args.config if args.config.exists() else None, args.overrides)
    identity = read_identity(args.sft_output_dir)

    if args.command == "build-sets":
        logger.info("eval sets: %s", json.dumps(build_sets(cfg)))
        return 0
    if args.command == "prune":
        if args.eval_root is None:
            parser.error("prune needs --eval-root")
        removed = prune(args.eval_root, keep=cfg.keep_best)
        logger.info("pruned %d weight files", len(removed))
        return 0
    if args.command == "probe":
        if args.step_dir is None or args.records is None or args.base_url is None:
            parser.error("probe needs --step-dir, --records, --base-url")
        cases = probe_cases(read_records([args.records]), per_role=cfg.probe_per_role)
        replies = asyncio.run(
            run_probe(
                cases,
                base_url=args.base_url,
                model=args.model,
                concurrency=cfg.probe_concurrency,
                max_tokens=cfg.probe_max_tokens,
                temperature=cfg.probe_temperature,
                disable_thinking_in_request=cfg.disable_thinking_in_request,
            )
        )
        result = aggregate_probe(cases, replies)
        args.step_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(args.step_dir / "probe.json", json.dumps(result, indent=2))
        logger.info("probe: %d cases", len(cases))
        return 0

    if args.command == "log":
        return log_existing(args, identity)
    if args.command == "summary":
        if args.eval_root is None:
            logger.error("summary needs --eval-root")
            return 1
        text = summary_tsv(args.eval_root)
        print(text, end="")
        atomic_write_text(args.eval_root / "SUMMARY.tsv", text)
        return 0

    steps: list[Path]
    if args.step_dir is not None:
        steps = [args.step_dir]
    elif args.eval_root is not None:
        # grade: only evals that finished (scored -> metrics.json); a
        # half-run gen/ would bake failures into graded.json.
        need = "metrics.json" if args.command == "grade" else "gen"
        target = "graded.json" if args.command == "grade" else "metrics.json"
        steps = [
            d
            for d in sorted(args.eval_root.glob("step-*"), key=step_of)
            if (d / need).exists() and not (d / target).exists()
        ]
    else:
        parser.error("need --step-dir or --eval-root")
    judge_overrides: Row = {}
    for item in args.judge:
        key, _, value = item.partition("=")
        judge_overrides[key] = yaml.safe_load(value)
    for step_dir in steps:
        if args.command == "score":
            metrics, out_name, label = score_step(step_dir, cfg), "metrics.json", "eval"
            broken = infra_problems(metrics, cfg)
            if broken:
                atomic_write_text(
                    step_dir / "metrics.suspect.json",
                    json.dumps(metrics, indent=2, sort_keys=True),
                )
                logger.error(
                    "%s: tool server failed during the run (%s): not scored, "
                    "metrics.suspect.json; rerun the eval",
                    step_dir.name,
                    ", ".join(broken),
                )
                return 2
        else:
            metrics = grade_step(step_dir, cfg, judge_overrides)
            out_name, label = "graded.json", "graded"
        atomic_write_text(
            step_dir / out_name, json.dumps(metrics, indent=2, sort_keys=True)
        )
        logger.info("%s %s: %d metrics", label, step_dir.name, len(metrics))
        _log_step(step_dir, metrics, label, identity)
    return 0


def _transport_failure(content: str) -> bool:
    if not content.startswith(MCP_FAILURE_MARKER):
        return False
    kind = content[len(MCP_FAILURE_MARKER) :].lstrip(": ").split(":", 1)[0]
    return kind.strip() != "ToolError"


SUMMARY_COLUMNS: tuple[tuple[str, str], ...] = (
    ("interim", "progress/interim"),
    ("graded", "progress/graded"),
    ("frames_acc", "eval/frames/short/acc"),
    ("rqa_cited", "eval/research_qa/long/answered_cited"),
    ("rqa_score", "graded/research_qa/long/score"),
    ("indomain_short", "eval/indomain/short/acc"),
    ("indomain_long", "graded/indomain/long/score"),
    ("probe_action", "probe/all/action_match"),
    ("tools_failed", "eval/frames/tools/transport_failed"),
)


def summary_tsv(eval_root: Path) -> str:
    """One row per step dir: state + headline numbers (blank = not yet)."""
    header = ["step", "state", *(name for name, _ in SUMMARY_COLUMNS)]
    lines = ["\t".join(header)]
    for d in sorted(eval_root.glob("step-*"), key=step_of):
        values: dict[str, float] = {}
        for name in ("probe.json", "metrics.json", "graded.json"):
            if (d / name).exists():
                values.update(json.loads((d / name).read_text(encoding="utf-8")))
        state = (
            "graded"
            if (d / "graded.json").exists()
            else "scored"
            if (d / "metrics.json").exists()
            else "SUSPECT"
            if (d / "metrics.suspect.json").exists()
            else "running"
            if (d / ".lock").exists()
            else "todo"
        )
        cells = [d.name, state]
        cells += [
            f"{values[key]:.3f}" if key in values else "" for _, key in SUMMARY_COLUMNS
        ]
        lines.append("\t".join(cells))
    return "\n".join(lines) + "\n"


def infra_problems(metrics: Mapping[str, float], cfg: EvalConfig) -> list[str]:
    """Sets whose tool calls failed in transport too often to trust scores."""
    return [
        f"{key}={value:.2f}"
        for key, value in sorted(metrics.items())
        if key.endswith("/tools/transport_failed") and value > cfg.max_mcp_failed_share
    ]


def _log_step(
    step_dir: Path,
    metrics: Mapping[str, float],
    label: str,
    identity: tuple[str, str] | None,
) -> None:
    """W&B point + marker ``.wandb_<label>`` (``log`` skips marked steps)."""
    if identity is None:
        logger.info("%s %s: no W&B run yet (log later)", label, step_dir.name)
        return
    if log_wandb(
        metrics,
        step=step_of(step_dir),
        run_id=identity[0],
        group=identity[1],
        label=label,
    ):
        (step_dir / f".wandb_{label}").touch()


def log_existing(args: argparse.Namespace, identity: tuple[str, str] | None) -> int:
    """W&B points for results written before the SFT run's W&B identity
    existed (the base model, step 0, is evaluated before training)."""
    if identity is None:
        logger.error("log: no wandb_run.json in --sft-output-dir")
        return 1
    if args.step_dir is not None:
        steps = [args.step_dir]
    elif args.eval_root is not None:
        steps = sorted(args.eval_root.glob("step-*"), key=step_of)
    else:
        logger.error("log needs --step-dir or --eval-root")
        return 1
    for step_dir in steps:
        for name, label in (("metrics.json", "eval"), ("graded.json", "graded")):
            path = step_dir / name
            if path.exists() and not (step_dir / f".wandb_{label}").exists():
                metrics = json.loads(path.read_text(encoding="utf-8"))
                _log_step(step_dir, metrics, label, identity)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
