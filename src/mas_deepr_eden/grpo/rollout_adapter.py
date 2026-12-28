"""Engine-agnostic multi-role GRPO rollout adapter & step diagnostics (Milestone 3.3).

Decouples ``mas-deepr`` multi-agent execution, credit weighting, and per-role
observability from whichever RL trainer wins Gate A (``open-instruct``, ``TRL``,
or ``veRL``):

1. ``MasRolloutAdapter`` runs ``mas_deepr.agents.topology.run_pipeline``
   (Manager -> Browser* [folding] -> Synthesizer) over ``TokenBridgeTransport``
   so every LLM turn across every role returns exact token IDs, sampler
   logprobs, role tags, and shown URLs.
2. ``build_training_examples`` computes **token-level loss weights** across
   the step batch so short Manager turns do not receive 10x higher per-token
   gradient weight than long Browser/Synthesizer turns.
3. ``StepDiagnostics`` aggregates per-role & rollout health metrics every step,
   appends to ``progress.tsv``, atomically writes ``status.json``, runs
   ``GrpoHealthGuard`` (NaN / collapse / tool-failure watch), and pushes to W&B.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import statistics
import time
import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from mas_deepr_eden.grpo.bridge import (
    ChatTokenizer,
    Sampler,
    TokenBridgeTransport,
    Turn,
    collect_rollout_trace,
)
from mas_deepr_eden.grpo.rewards import (
    GroupRewardResult,
    PhasedRewardEngine,
    RolloutInfo,
)
from mas_deepr_eden.obs.live import LiveRun
from mas_deepr_eden.profiles import ModelProfile
from mas_deepr_eden.sft.schema import AnswerKind, PromptItem

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class RoleSequence:
    """One sampled turn attributed to its mas-deepr role."""

    role: str
    prompt_ids: list[int]
    output_ids: list[int]
    output_log_probs: list[float]
    has_reasoning: bool = False
    reasoning_chars: int = 0
    tool_calls: int = 0
    invalid_tool_calls: int = 0
    raw_tool_call_leak: bool = False
    final_turn_leak: bool = False


@dataclass
class RolloutResult:
    """Full output of one mas-deepr pipeline rollout."""

    question_id: str
    group_id: int
    answer_kind: AnswerKind
    final_answer: str
    sub_questions: int
    turns: list[Turn]
    role_sequences: list[RoleSequence]
    rollout_info: RolloutInfo
    wall_s: float
    error: str | None = None

    @property
    def total_output_tokens(self) -> int:
        return sum(len(seq.output_ids) for seq in self.role_sequences)

    @property
    def max_prompt_tokens(self) -> int:
        return max((len(seq.prompt_ids) for seq in self.role_sequences), default=0)


@dataclass
class TrainingExample:
    """One engine-agnostic GRPO sequence ready for open-instruct / TRL / veRL."""

    question_id: str
    group_id: int
    role: str
    prompt_ids: list[int]
    output_ids: list[int]
    old_log_probs: list[float]
    advantage: float
    token_loss_weight: float  # = len(output_ids) / total_active_output_tokens


@dataclass
class ScoredGroup:
    """A completed GRPO group of ``G`` rollouts + rewards + advantages."""

    item: PromptItem
    group_id: int
    rollouts: list[RolloutResult]
    reward_result: GroupRewardResult


# ---------------------------------------------------------------------------
# Token-Level Loss Averaging Across Roles
# ---------------------------------------------------------------------------


def build_training_examples(
    groups: Sequence[ScoredGroup],
    *,
    drop_zero_std_groups: bool = True,
    max_seq_tokens: int | None = None,
) -> tuple[list[TrainingExample], dict[str, float]]:
    """Flatten scored multi-agent groups into token-level-weighted sequences.

    Every sequence receives ``token_loss_weight = len(output_ids) / N_tokens``
    where ``N_tokens`` is the total sampled output tokens across all kept
    sequences in the step batch. Summing per-sequence mean losses weighted by
    ``token_loss_weight`` equals the exact token-level average across the batch,
    preventing short Manager turns from outweighing Browser/Synthesizer turns.
    """
    candidates: list[tuple[RolloutResult, RoleSequence, float]] = []
    dropped_zero_std = 0
    dropped_overlong = 0
    dropped_empty = 0

    for grp in groups:
        if drop_zero_std_groups and grp.reward_result.zero_std:
            dropped_zero_std += 1
            continue
        vmask = grp.reward_result.valid_mask
        for idx, (ro, adv) in enumerate(
            zip(grp.rollouts, grp.reward_result.advantages, strict=True)
        ):
            if ro.error:
                continue
            if vmask and idx < len(vmask) and not vmask[idx]:
                continue
            for seq in ro.role_sequences:
                if not seq.output_ids:
                    dropped_empty += 1
                    continue
                if (
                    max_seq_tokens is not None
                    and len(seq.prompt_ids) + len(seq.output_ids) > max_seq_tokens
                ):
                    dropped_overlong += 1
                    continue
                candidates.append((ro, seq, adv))

    total_output_tokens = sum(len(seq.output_ids) for _, seq, _ in candidates)
    examples: list[TrainingExample] = []
    if total_output_tokens > 0:
        for ro, seq, adv in candidates:
            examples.append(
                TrainingExample(
                    question_id=ro.question_id,
                    group_id=ro.group_id,
                    role=seq.role,
                    prompt_ids=list(seq.prompt_ids),
                    output_ids=list(seq.output_ids),
                    old_log_probs=list(seq.output_log_probs),
                    advantage=float(adv),
                    token_loss_weight=len(seq.output_ids) / total_output_tokens,
                )
            )

    stats = {
        "batch/kept_sequences": float(len(examples)),
        "batch/total_output_tokens": float(total_output_tokens),
        "batch/dropped_zero_std_groups": float(dropped_zero_std),
        "batch/dropped_overlong_seqs": float(dropped_overlong),
        "batch/dropped_empty_seqs": float(dropped_empty),
    }
    return examples, stats


# ---------------------------------------------------------------------------
# Per-Role Step Diagnostics & Health Guard
# ---------------------------------------------------------------------------


def _quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return float(ordered[min(len(ordered) - 1, int(q * len(ordered)))])


@dataclass
class HealthStatus:
    ok: bool = True
    degraded: bool = False
    reasons: list[str] = field(default_factory=list)


class GrpoHealthGuard:
    """Watches per-step GRPO metrics for NaN loss, reward collapse, or tool breakage."""

    def __init__(
        self,
        *,
        max_error_pct: float = 35.0,
        max_invalid_tool_pct: float = 25.0,
        max_zero_std_frac: float = 0.90,
        consecutive_bad_limit: int = 5,
    ) -> None:
        self.max_error_pct = max_error_pct
        self.max_invalid_tool_pct = max_invalid_tool_pct
        self.max_zero_std_frac = max_zero_std_frac
        self.consecutive_bad_limit = consecutive_bad_limit
        self._bad_streak = 0

    def check(
        self, metrics: dict[str, float], *, train_loss: float | None = None
    ) -> HealthStatus:
        fatal: list[str] = []
        warnings: list[str] = []

        if train_loss is not None and (
            math.isnan(train_loss) or math.isinf(train_loss)
        ):
            fatal.append(f"non_finite_loss={train_loss}")

        err_pct = metrics.get("rollout/error_pct", 0.0)
        if err_pct > self.max_error_pct:
            warnings.append(f"error_pct={err_pct:.1f}>{self.max_error_pct}")

        inv_pct = metrics.get("rollout/invalid_tool_call_pct", 0.0)
        if inv_pct > self.max_invalid_tool_pct:
            warnings.append(
                f"invalid_tool_call_pct={inv_pct:.1f}>{self.max_invalid_tool_pct}"
            )

        zstd = metrics.get("reward/frac_zero_std_groups", 0.0)
        if zstd > self.max_zero_std_frac:
            warnings.append(f"frac_zero_std_groups={zstd:.2f}>{self.max_zero_std_frac}")

        if warnings:
            self._bad_streak += 1
        else:
            self._bad_streak = 0

        if self._bad_streak >= self.consecutive_bad_limit:
            fatal.append(
                f"sustained_degradation({self._bad_streak} steps): "
                + "; ".join(warnings)
            )

        return HealthStatus(
            ok=len(fatal) == 0,
            degraded=bool(warnings),
            reasons=fatal or warnings,
        )


def aggregate_step_metrics(
    groups: Sequence[ScoredGroup],
    *,
    batch_stats: dict[str, float] | None = None,
    extra: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute comprehensive per-role, rollout, reward, judge, and rubric metrics."""
    all_rollouts = [r for g in groups for r in g.rollouts]
    n_ro = max(1, len(all_rollouts))
    n_grp = max(1, len(groups))

    rewards: list[float] = []
    for g in groups:
        vmask = g.reward_result.valid_mask
        if vmask and len(vmask) == len(g.reward_result.rewards):
            rewards.extend(
                r for r, ok in zip(g.reward_result.rewards, vmask, strict=True) if ok
            )
        else:
            rewards.extend(g.reward_result.rewards)
    role_tokens: dict[str, list[int]] = defaultdict(list)
    role_think_chars: dict[str, list[int]] = defaultdict(list)
    role_think_turns: dict[str, int] = defaultdict(int)
    role_turns: dict[str, int] = defaultdict(int)
    role_calls: dict[str, int] = defaultdict(int)
    role_invalid: dict[str, int] = defaultdict(int)

    total_calls = 0
    total_invalid = 0
    raw_leaks = 0
    final_leaks = 0
    errors = 0
    browser_calls: list[float] = []
    sub_qs: list[float] = []
    walls: list[float] = []
    max_prompts: list[float] = []

    for ro in all_rollouts:
        walls.append(ro.wall_s)
        sub_qs.append(float(ro.sub_questions))
        browser_calls.append(float(ro.rollout_info.browser_tool_calls))
        max_prompts.append(float(ro.max_prompt_tokens))
        if ro.error:
            errors += 1
        if ro.rollout_info.raw_tool_call_leaks > 0:
            raw_leaks += 1
        if ro.rollout_info.final_turn_leaks > 0:
            final_leaks += 1
        for seq in ro.role_sequences:
            role_turns[seq.role] += 1
            role_tokens[seq.role].append(len(seq.output_ids))
            if seq.has_reasoning:
                role_think_turns[seq.role] += 1
                role_think_chars[seq.role].append(seq.reasoning_chars)
            role_calls[seq.role] += seq.tool_calls
            role_invalid[seq.role] += seq.invalid_tool_calls
            total_calls += seq.tool_calls
            total_invalid += seq.invalid_tool_calls

    metrics: dict[str, float] = {
        "rollout/count": float(len(all_rollouts)),
        "rollout/groups": float(len(groups)),
        "rollout/error_pct": round(100.0 * errors / n_ro, 2),
        "rollout/browser_tool_calls_mean": round(sum(browser_calls) / n_ro, 3),
        "rollout/sub_questions_mean": round(sum(sub_qs) / n_ro, 3),
        "rollout/max_prompt_tokens_p90": round(_quantile(max_prompts, 0.9), 1),
        "rollout/max_prompt_tokens_max": round(max(max_prompts, default=0.0), 1),
        "rollout/wall_s_p50": round(_quantile(walls, 0.5), 2),
        "rollout/wall_s_p90": round(_quantile(walls, 0.9), 2),
        "rollout/invalid_tool_call_pct": round(100.0 * total_invalid / total_calls, 2)
        if total_calls
        else 0.0,
        "rollout/raw_tool_leak_pct": round(100.0 * raw_leaks / n_ro, 2),
        "rollout/final_turn_leak_pct": round(100.0 * final_leaks / n_ro, 2),
        "reward/mean": round(statistics.fmean(rewards), 4) if rewards else 0.0,
        "reward/std": round(statistics.pstdev(rewards), 4)
        if len(rewards) >= 2
        else 0.0,
        "reward/frac_zero_std_groups": round(
            sum(g.reward_result.zero_std for g in groups) / n_grp, 4
        ),
        "reward/frac_all_zero_groups": round(
            sum(g.reward_result.all_zero for g in groups) / n_grp, 4
        ),
    }

    for role in sorted(role_turns):
        n_t = role_turns[role]
        toks = role_tokens[role]
        tchars = role_think_chars[role]
        rcalls = role_calls[role]
        metrics[f"role/{role}/turns_per_rollout"] = round(n_t / n_ro, 3)
        metrics[f"role/{role}/output_tokens_mean"] = round(sum(toks) / len(toks), 2)
        metrics[f"role/{role}/think_turn_pct"] = round(
            100.0 * role_think_turns[role] / n_t, 2
        )
        metrics[f"role/{role}/think_chars_mean"] = (
            round(sum(tchars) / len(tchars), 1) if tchars else 0.0
        )
        if rcalls:
            metrics[f"role/{role}/invalid_call_pct"] = round(
                100.0 * role_invalid[role] / rcalls, 2
            )

    # Aggregate per-group rubric, reward-breakdown, and judge metrics across ALL groups.
    new_pos = sum(g.reward_result.new_pos_rubrics for g in groups)
    new_neg = sum(g.reward_result.new_neg_rubrics for g in groups)
    pruned = sum(g.reward_result.pruned_rubrics for g in groups)
    metrics["rubrics/new_pos_step"] = float(new_pos)
    metrics["rubrics/new_neg_step"] = float(new_neg)
    metrics["rubrics/pruned_step"] = float(pruned)

    _sum_keys = ("rubrics/new_pos", "rubrics/new_neg", "rubrics/pruned")
    _mean_keys = (
        "rubrics/kept_evolving",
        "reward/base_mean",
        "reward/penalty_mean",
        "reward/short_em",
        "reward/short_f1",
        "reward/persistent_mean",
        "reward/evolving_mean",
        "reward/unseen_url_rate",
    )
    _judge_monotonic_keys = (
        "judge/calls",
        "judge/cache_hits",
        "judge/errors",
        "judge/parse_failures",
        "judge/input_tokens",
        "judge/cached_input_tokens",
        "judge/output_tokens",
        "judge/cost_usd",
    )
    _buffer_snapshot_keys = (
        "rubrics/queries",
        "rubrics/persistent_total",
        "rubrics/active_total",
        "rubrics/active_mean",
        "rubrics/inactive_total",
    )

    for key in _sum_keys:
        vals = [
            float(g.reward_result.metrics[key])
            for g in groups
            if key in g.reward_result.metrics
        ]
        if vals:
            metrics[key] = round(sum(vals), 4)

    for key in _mean_keys:
        vals = [
            float(g.reward_result.metrics[key])
            for g in groups
            if key in g.reward_result.metrics
        ]
        if vals:
            metrics[key] = round(statistics.fmean(vals), 4)

    # Latest cumulative RubricBuffer snapshot across all groups (handles mixed
    # steps whose last group is short_form and carries no rubric buffer stats).
    buf_groups = [
        g.reward_result.metrics
        for g in groups
        if any(k in g.reward_result.metrics for k in _buffer_snapshot_keys)
    ]
    if buf_groups:
        latest_buf = max(
            buf_groups,
            key=lambda m: (
                float(m.get("rubrics/queries", 0.0)),
                float(m.get("rubrics/active_total", 0.0))
                + float(m.get("rubrics/inactive_total", 0.0)),
            ),
        )
        for key in _buffer_snapshot_keys:
            if key in latest_buf:
                metrics[key] = float(latest_buf[key])

    # Monotonic cumulative JudgeTelemetry counters: take max across all groups
    # (immune to out-of-order async completion and last-group omission without
    # double-counting a shared JudgeTelemetry).
    for key in _judge_monotonic_keys:
        vals = [
            float(g.reward_result.metrics[key])
            for g in groups
            if key in g.reward_result.metrics
        ]
        if vals:
            metrics[key] = max(vals)

    if "judge/calls" in metrics or "judge/cache_hits" in metrics:
        j_calls = metrics.get("judge/calls", 0.0)
        j_hits = metrics.get("judge/cache_hits", 0.0)
        tot = j_calls + j_hits
        metrics["judge/cache_hit_pct"] = (
            round(100.0 * j_hits / tot, 2) if tot > 0 else 0.0
        )
    else:
        pct_vals = [
            float(g.reward_result.metrics["judge/cache_hit_pct"])
            for g in groups
            if "judge/cache_hit_pct" in g.reward_result.metrics
        ]
        if pct_vals:
            metrics["judge/cache_hit_pct"] = round(statistics.fmean(pct_vals), 2)

    lat_vals = [
        float(g.reward_result.metrics["judge/latency_s_mean"])
        for g in groups
        if "judge/latency_s_mean" in g.reward_result.metrics
    ]
    if lat_vals:
        pos_lat = [v for v in lat_vals if v > 0.0]
        metrics["judge/latency_s_mean"] = round(
            statistics.fmean(pos_lat or lat_vals), 3
        )

    if batch_stats:
        metrics.update(batch_stats)
    if extra:
        metrics.update(extra)
    return metrics


class StepDiagnostics:
    """Persists step metrics to progress.tsv, status.json, step_metrics.jsonl & W&B."""

    _TSV_COLS = (
        "time",
        "step",
        "reward/mean",
        "reward/std",
        "reward/frac_zero_std_groups",
        "rollout/browser_tool_calls_mean",
        "rollout/invalid_tool_call_pct",
        "rollout/error_pct",
        "rollout/wall_s_p50",
        "judge/cost_usd",
        "rubrics/active_mean",
    )

    def __init__(
        self,
        state_dir: Path,
        *,
        live_run: LiveRun | None = None,
        guard: GrpoHealthGuard | None = None,
    ) -> None:
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.live_run = live_run
        self.guard = guard or GrpoHealthGuard()

    def record_step(
        self,
        step: int,
        metrics: dict[str, float],
        *,
        train_loss: float | None = None,
    ) -> HealthStatus:
        ts = time.strftime("%F %T")
        row: dict[str, Any] = {"time": ts, "step": step, **metrics}
        if train_loss is not None:
            row["train/loss"] = train_loss
            metrics = {**metrics, "train/loss": train_loss}

        health = self.guard.check(metrics, train_loss=train_loss)
        row["health_ok"] = health.ok
        row["health_degraded"] = health.degraded
        row["health_reasons"] = health.reasons

        with (self.state_dir / "step_metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        status_tmp = self.state_dir / "status.json.tmp"
        status_tmp.write_text(json.dumps(row, indent=1) + "\n", encoding="utf-8")
        status_tmp.replace(self.state_dir / "status.json")

        tsv = self.state_dir / "progress.tsv"
        write_hdr = not tsv.is_file()
        with tsv.open("a", encoding="utf-8") as f:
            if write_hdr:
                f.write("\t".join(self._TSV_COLS) + "\n")
            vals = [str(row.get(c, "")) for c in self._TSV_COLS]
            f.write("\t".join(vals) + "\n")

        if self.live_run is not None:
            self.live_run.log({"train/global_step": float(step), **metrics})
        return health


# ---------------------------------------------------------------------------
# Multi-Agent Pipeline Rollout Adapter
# ---------------------------------------------------------------------------


class MasRolloutAdapter:
    """Runs ``mas-deepr`` pipelines over any token-in/token-out GRPO ``Sampler``."""

    def __init__(
        self,
        *,
        profile: ModelProfile,
        tokenizer: ChatTokenizer,
        sampler: Sampler,
        reward_engine: PhasedRewardEngine,
        state_dir: Path,
        repo_root: Path | None = None,
        max_concurrent_rollouts: int = 16,
        memory: str | None = None,
        rollout_timeout_s: float = 300.0,
        http_timeout_s: float = 180.0,
    ) -> None:
        from mas_deepr.agents.topology import (  # type: ignore[import-untyped, unused-ignore]
            build_pipeline,
        )
        from mas_deepr.config import Settings  # type: ignore[import-untyped, unused-ignore]
        from mas_deepr.config.models import (  # type: ignore[import-untyped, unused-ignore]
            ModelSpec,
        )
        from mas_deepr.llm import factory  # type: ignore[import-untyped, unused-ignore]
        from mas_deepr.memory import (  # type: ignore[import-untyped, unused-ignore]
            get_memory_strategy,
        )
        from mas_deepr.telemetry import (  # type: ignore[import-untyped, unused-ignore]
            TelemetryTracker,
        )
        from openai import AsyncOpenAI

        from mas_deepr_eden.sft import mcp_patch

        # Isolate MCP sessions per tool call before any rollout (jobs 2068687/88).
        mcp_patch.apply()

        self.profile = profile
        self.reward_engine = reward_engine
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._sem = asyncio.Semaphore(max(1, max_concurrent_rollouts))
        self.rollout_timeout_s = float(rollout_timeout_s)
        self.http_timeout_s = float(http_timeout_s)
        self.memory = memory or profile.memory
        get_memory_strategy(self.memory)  # fail fast on unknown memory key

        self._requests_fp = (self.state_dir / "requests.jsonl").open(
            "a", encoding="utf-8"
        )
        self._rollouts_fp = (self.state_dir / "rollouts.jsonl").open(
            "a", encoding="utf-8"
        )

        chat_template: str | None = None
        if profile.chat_template:
            tpl_path = Path(profile.chat_template)
            if not tpl_path.is_absolute() and repo_root is not None:
                tpl_path = repo_root / tpl_path
            chat_template = tpl_path.read_text(encoding="utf-8")

        def _log_req(row: dict[str, Any]) -> None:
            self._requests_fp.write(json.dumps(row) + "\n")

        self.transport = TokenBridgeTransport(
            tokenizer,
            sampler,
            _log_req,
            enable_thinking=profile.thinking,
            chat_template=chat_template,
        )

        http_timeout = httpx.Timeout(self.http_timeout_s)

        def _bridged_client(
            *, api_key: str, base_url: str | None, settings: Any
        ) -> Any:
            return AsyncOpenAI(
                api_key="bridge",
                base_url="http://bridge/v1",
                max_retries=0,
                http_client=httpx.AsyncClient(
                    transport=self.transport, timeout=http_timeout
                ),
            )

        factory._build_async_client = _bridged_client
        settings = Settings(context_window_tokens=profile.max_model_len)
        spec = ModelSpec(
            key="policy",
            model_id=profile.model_id,
            family=profile.family,
            self_hosted=True,
            supports_code_exec=profile.supports_code_exec,
            final_turn_keeps_tools=profile.final_turn_keeps_tools,
        )
        tracker = TelemetryTracker(
            self.state_dir / "telemetry.jsonl", run_id="grpo", phase="rl"
        )
        self.pipeline = build_pipeline(spec=spec, settings=settings, tracker=tracker)
        self.settings = settings
        self.max_tool_calls = settings.max_tool_calls_per_query

    def close(self) -> None:
        self._requests_fp.close()
        self._rollouts_fp.close()

    async def run_one(self, item: PromptItem, *, group_id: int = 0) -> RolloutResult:
        """Execute one full multi-agent rollout for ``item``."""
        from mas_deepr.agents.topology import (  # type: ignore[import-untyped, unused-ignore]
            run_pipeline,
        )
        from mas_deepr.memory import (  # type: ignore[import-untyped, unused-ignore]
            get_memory_strategy,
        )

        qid = f"g{group_id}-{item.question_id}-{uuid.uuid4().hex[:6]}"
        t0 = time.monotonic()
        final_answer = ""
        sub_qs = 0
        err_msg: str | None = None

        async with self._sem:
            with collect_rollout_trace() as trace:
                try:
                    async with asyncio.timeout(self.rollout_timeout_s):
                        result = await run_pipeline(
                            self.pipeline,
                            item.prompt,
                            question_id=qid,
                            max_tool_calls_per_query=self.max_tool_calls,
                            memory=get_memory_strategy(self.memory),
                            answer_mode=item.kind,
                        )
                    final_answer = str(result.final_answer or "")
                    sub_qs = len(result.sub_questions)
                except TimeoutError:
                    err_msg = (
                        f"TimeoutError: rollout exceeded {self.rollout_timeout_s:g}s"
                    )
                    logger.warning("rollout %s timed out: %s", qid, err_msg)
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    logger.warning("rollout %s failed: %s", qid, err_msg)

        wall_s = round(time.monotonic() - t0, 2)
        role_seqs: list[RoleSequence] = []
        browser_calls = 0
        invalid_calls = 0
        raw_leaks = 0
        final_leaks = 0

        for idx, turn in enumerate(trace.turns):
            rec = trace.records[idx] if idx < len(trace.records) else {}
            role = str(rec.get("role") or "unknown")
            n_calls = len(rec.get("tool_calls") or [])
            n_inv = len(rec.get("invalid_tool_calls") or [])
            r_leak = bool(rec.get("raw_tool_call_leak"))
            f_leak = bool(rec.get("final_turn_leak"))
            if role == "browser":
                browser_calls += n_calls
            invalid_calls += n_inv
            raw_leaks += int(r_leak)
            final_leaks += int(f_leak)
            role_seqs.append(
                RoleSequence(
                    role=role,
                    prompt_ids=list(turn.prompt_ids),
                    output_ids=list(turn.output_ids),
                    output_log_probs=list(turn.output_log_probs),
                    has_reasoning=bool(rec.get("has_reasoning")),
                    reasoning_chars=int(rec.get("reasoning_chars") or 0),
                    tool_calls=n_calls,
                    invalid_tool_calls=n_inv,
                    raw_tool_call_leak=r_leak,
                    final_turn_leak=f_leak,
                )
            )

        info = RolloutInfo(
            final_answer=final_answer,
            shown_urls=set(trace.shown_urls),
            invalid_tool_calls=invalid_calls,
            raw_tool_call_leaks=raw_leaks,
            final_turn_leaks=final_leaks,
            browser_tool_calls=browser_calls,
            error=err_msg,
        )
        rollout_res = RolloutResult(
            question_id=item.question_id,
            group_id=group_id,
            answer_kind=item.kind,
            final_answer=final_answer,
            sub_questions=sub_qs,
            turns=list(trace.turns),
            role_sequences=role_seqs,
            rollout_info=info,
            wall_s=wall_s,
            error=err_msg,
        )
        # Numeric/structural rollout log (no prompt/answer text).
        self._rollouts_fp.write(
            json.dumps(
                {
                    "group": group_id,
                    "question_id": item.question_id,
                    "kind": item.kind,
                    "turns": len(trace.turns),
                    "sampled_tokens": rollout_res.total_output_tokens,
                    "max_prompt_tokens": rollout_res.max_prompt_tokens,
                    "sub_questions": sub_qs,
                    "browser_tool_calls": browser_calls,
                    "invalid_tool_calls": invalid_calls,
                    "shown_urls": len(trace.shown_urls),
                    "memory": self.memory,
                    "seconds": wall_s,
                    "has_error": err_msg is not None,
                }
            )
            + "\n"
        )
        self._rollouts_fp.flush()
        self._requests_fp.flush()
        return rollout_res

    async def run_group(
        self,
        item: PromptItem,
        *,
        group_size: int = 8,
        group_id: int = 0,
        step: int = 0,
    ) -> ScoredGroup:
        """Sample ``group_size`` rollouts in parallel and score with reward engine."""
        rollouts = list(
            await asyncio.gather(
                *[self.run_one(item, group_id=group_id) for _ in range(group_size)]
            )
        )
        reward_res = await self.reward_engine.score_group(
            item, [r.rollout_info for r in rollouts], step=step
        )
        return ScoredGroup(
            item=item,
            group_id=group_id,
            rollouts=rollouts,
            reward_result=reward_res,
        )
