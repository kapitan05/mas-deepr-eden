"""Engine-free core of the production GRPO runner (Milestone 3.4).

``mas_deepr_eden.grpo.trl_train`` wires these pieces into TRL's
``AsyncGRPOTrainer``; everything here imports without TRL / torch so it is
unit-tested on any machine:

- ``RunnerConfig``: every knob of a run, read from ``GRPO_*`` env vars (the
  worker task wrapper ``jobs/grpo/train_grpo.sh`` sets them) and validated.
- ``item_to_row`` / ``row_item``: RL-pool ``PromptItem`` <-> TRL dataset row.
  TRL hands ``generate_one`` only the prompt messages, so the item rides
  along inside the user message under ``ITEM_KEY``.
- ``judge_rollout`` / ``completion_message``: turn one multi-agent rollout
  into TRL's view. Errored rollouts and (by default) rollouts with a turn cut
  at ``max_tokens`` are not trained on: their tokens are masked and their
  reward is ``None`` (TRL leaves NaN rewards out of the group mean/std).
- ``MasReward``: picklable async reward function (TRL runs it in the spawned
  rollout process) around ``PhasedRewardEngine``; appends ``groups.jsonl``.
- ``RolloutHealth``: stop the run when rollouts break for good (MCP down,
  vLLM unreachable, runaway loops) instead of training on garbage for hours.
- ``async_grpo_kwargs``: ``AsyncGRPOConfig`` kwargs; an unknown field is an
  error, never silently dropped.
- ``resumable_checkpoints``: TRL checkpoints a resume can trust.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import time
from collections import deque
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mas_deepr_eden.grpo.rewards import (
    JudgeConfig,
    OpenAIJudgeClient,
    PhasedRewardEngine,
    RewardConfig,
    RolloutInfo,
)
from mas_deepr_eden.profiles import ModelProfile
from mas_deepr_eden.sft.schema import PromptItem

ITEM_KEY = "mas_item"  # PromptItem JSON inside the TRL prompt's user message
INFO_KEY = "mas"  # rollout observation JSON inside the completion message
EXIT_STOPPED = 75  # worker protocol: stopped early, resume later (no attempt used)

MemoryMode = Literal["fsdp2", "fsdp2_offload", "bnb8bit", "lora"]
CutPolicy = Literal["mask", "zero"]


class RunnerConfig(BaseModel):
    """One GRPO run. Env ``GRPO_<FIELD>`` (upper case) sets ``<field>``."""

    model_config = ConfigDict(extra="forbid")

    run: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
    profile: str = "qwen3-8b-think"
    model: str = Field(min_length=1)  # start weights: HF id or local dir
    prompts: Path
    out_dir: Path  # node-local: checkpoints + jsonl state (NODE_OUT)
    vllm_url: str = Field(min_length=1)
    stage: Literal["stage1", "stage2"] = "stage1"
    max_steps: int = Field(ge=1)
    prompt_limit: int | None = Field(default=None, ge=1)  # first N pool items
    # GRPO
    num_generations: int = Field(default=8, ge=2)
    learning_rate: float = Field(default=1e-6, gt=0.0, le=1e-3)
    epsilon: float = Field(default=0.2, gt=0.0)
    epsilon_high: float | None = Field(default=0.28, gt=0.0)
    max_staleness: int = Field(default=2, ge=0)
    weight_sync_steps: int = Field(default=1, ge=1)
    per_device_train_batch_size: int = Field(default=1, ge=1)
    gradient_accumulation_steps: int = Field(default=4, ge=1)
    token_budget: int | None = Field(default=None, ge=1024)
    max_concurrent_rollouts: int = Field(default=32, ge=1)
    # start of TRL's KV-driven rollout cap (TRL: KV tokens / max_model_len = a
    # full 32k context per rollout -> 14 on one GPU; pilot s1 12-29: KV 11% at
    # 23 rollouts, learner waited 69%). TRL still cuts 30% above KV 0.8.
    initial_concurrency: int | None = Field(default=32, ge=1)
    # sampling: None = the profile's value (evals use the same); GRPO never
    # sends presence_penalty: the trainer's log-probs would not carry it
    temperature: float | None = Field(default=None, gt=0.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    max_completion_length: int | None = Field(default=None, ge=256)  # per turn
    # memory / parallelism (Gate A picks; see jobs/grpo/spikes)
    memory_mode: MemoryMode = "fsdp2"
    n_learners: int = Field(default=2, ge=1)
    # master weights; None = float32 (full-weight modes: bf16 updates at lr 1e-6
    # round away), bfloat16 for lora (frozen base; PEFT keeps adapters fp32)
    dtype: Literal["bfloat16", "float32"] | None = None
    gradient_checkpointing: bool = True
    # rollouts
    # whole pipeline run / one LLM call through the bridge (waits on vLLM)
    rollout_timeout_s: float = Field(default=1800.0, gt=0.0)
    http_timeout_s: float = Field(default=900.0, gt=0.0)
    cut_policy: CutPolicy = "mask"
    memory: str | None = None  # mas-deepr memory strategy (None: profile's)
    # checkpoints
    save_steps: int = Field(default=10, ge=1)
    save_total_limit: int = Field(default=2, ge=1)
    save_on_stop: bool = True
    # every N steps (at a save) write an evaluable bf16 snapshot to
    # out_dir/eval-export/step-N (the wrapper copies it home); 0 = final only
    eval_every: int = Field(default=0, ge=0)
    stop_file: Path | None = None  # created by the wrapper on USR1
    # every checkpoint lost (no node copy, no home copy): the wrapper restarts
    # from the newest export evals/step-N (weights only; optimizer state fresh)
    # and the trainer keeps step N + the prompt position (its rollout_state.json)
    segment_from: Path | None = None
    # judge spend cap over the whole run (all jobs): past it the run stops at
    # the next step end and finishes there (final export + done). Ledger: a
    # home file (the wrapper sets GRPO_COST_LEDGER), so node switches keep it.
    max_judge_cost_usd: float | None = Field(default=None, gt=0.0)
    cost_ledger: Path | None = None
    # health (sliding window over finished rollouts)
    health_window: int = Field(default=64, ge=4)
    health_min_rollouts: int = Field(default=32, ge=1)
    max_error_frac: float = Field(default=0.5, gt=0.0, le=1.0)
    max_cut_frac: float = Field(default=0.5, gt=0.0, le=1.0)
    # Stage 2 judge (OpenAI-compatible; e.g. our own gpt-oss-120b vLLM)
    judge_model: str | None = None
    judge_base_url: str | None = None
    judge_api_key_env: str = "OPENAI_API_KEY"
    # rubric reward (rewards.RewardConfig): batch = one judge call per answer
    # (ours, cost); per_criterion = DR-Tulu. pooled = DR-Tulu sum; split = 50/50
    rubric_scoring: Literal["batch", "per_criterion"] = "batch"
    rubric_combine: Literal["pooled", "split"] = "pooled"
    # observability
    report_to: Literal["none", "wandb"] = "none"
    seed: int = 1

    @model_validator(mode="after")
    def _check(self) -> RunnerConfig:
        if self.health_min_rollouts > self.health_window:
            raise ValueError("health_min_rollouts must be <= health_window")
        if self.memory_mode == "lora" and self.n_learners != 1:
            raise ValueError("memory_mode lora runs one learner (W2 layout)")
        if self.eval_every and self.eval_every % self.save_steps:
            raise ValueError("eval_every must be a multiple of save_steps")
        if self.http_timeout_s >= self.rollout_timeout_s:
            raise ValueError("http_timeout_s must be < rollout_timeout_s")
        if self.stage == "stage2" and not self.judge_model:
            raise ValueError("stage2 needs a judge: set GRPO_JUDGE_MODEL")
        return self

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> RunnerConfig:
        """Fields from ``GRPO_<FIELD>``; an unknown ``GRPO_*`` var is an error
        (a typo would otherwise silently fall back to the default)."""
        src = os.environ if env is None else env
        names = set(cls.model_fields)
        raw: dict[str, str] = {}
        unknown: list[str] = []
        for key, value in src.items():
            if not key.startswith("GRPO_"):
                continue
            name = key[len("GRPO_") :].lower()
            if name in names:
                if value != "":
                    raw[name] = value
            elif key not in _WRAPPER_ONLY_VARS:
                unknown.append(key)
        if unknown:
            raise ValueError(f"unknown GRPO_* settings: {', '.join(sorted(unknown))}")
        return cls.model_validate(raw)

    def model_dtype(self) -> str:
        if self.dtype is not None:
            return self.dtype
        return "bfloat16" if self.memory_mode == "lora" else "float32"

    def sampling(self, profile: ModelProfile) -> dict[str, Any]:
        """Per-turn sampling for TRL (profile values unless overridden)."""
        top_p = self.top_p if self.top_p is not None else profile.top_p
        top_k = self.top_k if self.top_k is not None else profile.top_k
        min_p = self.min_p if self.min_p is not None else profile.min_p
        out: dict[str, Any] = {
            "temperature": (
                self.temperature
                if self.temperature is not None
                else profile.temperature
            ),
            "top_p": 1.0 if top_p is None else top_p,
            "top_k": 0 if top_k is None else top_k,
            "min_p": min_p,
            "max_completion_length": (
                self.max_completion_length
                if self.max_completion_length is not None
                else profile.max_completion_len
            ),
        }
        if (out["top_p"] < 1.0 or (out["min_p"] or 0.0) > 0.0) and out["top_k"] == 0:
            raise ValueError("top_p < 1 or min_p > 0 needs top_k (TRL replay bound)")
        return out


# Read by the shell wrapper only (never by RunnerConfig).
_WRAPPER_ONLY_VARS = frozenset(
    {
        "GRPO_MODEL_FILE",
        "GRPO_HF_HOME",
        "GRPO_MIRROR_S",
        "GRPO_MIRROR_MODE",
        "GRPO_VLLM_GPU_UTIL",
        "GRPO_MAX_MODEL_LEN",
        "GRPO_TRL_SPEC",
        "GRPO_FAKE",
        # task env / wrapper state (pilot s1 12-29 died on GRPO_HF_PUSH)
        "GRPO_HF_PUSH",
        "GRPO_ALLOC_CONF",
        "GRPO_TMP_NEED_GB",
        "GRPO_TMP_EVICT_HF",
        "GRPO_CKPT_GB",
        "GRPO_NODE_BASE",
        "GRPO_SFT_NODE_BASE",
        "GRPO_SEGMENT_RESTART",
        "GRPO_EXPORT_MB",
        "GRPO_HOME_LIMIT_GB",
        "GRPO_HOME_FS",
        "GRPO_FAKE_HOME_FREE_MB",
        "GRPO_MIRROR_MARGIN_MB",
        "GRPO_ACC",
        "GRPO_FAILED",
        "GRPO_LOCK_HB",
        "GRPO_LOCK_HELD",
        "GRPO_PY",
        "GRPO_WATCHDOG_PID",
        "GRPO_WATCHDOG_POLL_S",
        "GRPO_MCP_BOOT_S",
        "GRPO_MCP_DIR",
        "GRPO_MCP_LOG",
        "GRPO_MCP_PID",
        "GRPO_MCP_PID_FILE",
        "GRPO_MCP_PORT",
        "GRPO_MCP_PROBE_TIMEOUT_S",
        "GRPO_MCP_PY",
        "GRPO_MCP_STACK_LOG",
        "GRPO_MCP_STALL_DUMP_S",
        "GRPO_MCP_STALL_RESTART_S",
    }
)


# -- dataset rows ---------------------------------------------------------------


def item_to_row(item: PromptItem) -> dict[str, Any]:
    """One TRL dataset row; the full item rides inside the user message."""
    return {
        "prompt": [
            {"role": "user", "content": item.prompt, ITEM_KEY: item.model_dump_json()}
        ],
        "question_id": item.question_id,
        "kind": item.kind,
        "source": item.source,
    }


def row_item(prompt: Sequence[Mapping[str, Any]]) -> PromptItem:
    """The ``PromptItem`` a TRL prompt was built from (see ``item_to_row``)."""
    for msg in reversed(prompt):
        raw = msg.get(ITEM_KEY)
        if raw:
            return PromptItem.model_validate_json(str(raw))
    raise ValueError(f"prompt carries no {ITEM_KEY!r} (not built by item_to_row?)")


def load_rows(path: Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """RL pool JSONL -> TRL rows, in pool order (the pool is pre-interleaved)."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            item = PromptItem.model_validate_json(line)
            if item.question_id in seen:
                raise ValueError(
                    f"{path}:{n}: duplicate question_id {item.question_id}"
                )
            if item.kind == "short_form" and not (item.answer or "").strip():
                raise ValueError(f"{path}:{n}: short_form item without answer")
            seen.add(item.question_id)
            rows.append(item_to_row(item))
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"{path}: no prompts")
    return rows


# -- rollouts -------------------------------------------------------------------


def turn_ended(output_ids: Sequence[int], stop_ids: Collection[int]) -> bool:
    """A turn ended on its own (stop token) rather than at ``max_tokens``."""
    return bool(output_ids) and output_ids[-1] in stop_ids


@dataclasses.dataclass(frozen=True)
class RolloutVerdict:
    """Whether a rollout is trained on, and why not."""

    trainable: bool
    reason: str | None  # None | "error" | "cut" | "no_turns"
    cut_turns: int
    turns: int


def judge_rollout(
    *,
    error: str | None,
    turn_outputs: Sequence[Sequence[int]],
    stop_ids: Collection[int],
    cut_policy: CutPolicy,
) -> RolloutVerdict:
    """Errored rollouts are never trained on. A rollout with a turn cut at
    ``max_tokens`` is masked (``cut_policy="mask"``, the default: no training
    on unfinished thinking) or trained with reward 0 (``"zero"``)."""
    cut = sum(1 for ids in turn_outputs if not turn_ended(ids, stop_ids))
    n = len(turn_outputs)
    if error:
        return RolloutVerdict(False, "error", cut, n)
    if n == 0:
        return RolloutVerdict(False, "no_turns", cut, n)
    if cut and cut_policy == "mask":
        return RolloutVerdict(False, "cut", cut, n)
    return RolloutVerdict(True, "cut" if cut else None, cut, n)


def masked_turn(turn: Any) -> Any:
    """Copy of a TRL ``TurnRecord`` (any dataclass) trained on nowhere."""
    return dataclasses.replace(turn, output_mask=[0] * len(turn.output_ids))


def info_to_json(info: RolloutInfo, verdict: RolloutVerdict) -> str:
    return json.dumps(
        {
            "final_answer": info.final_answer,
            "shown_urls": sorted(info.shown_urls),
            "invalid_tool_calls": info.invalid_tool_calls,
            "raw_tool_call_leaks": info.raw_tool_call_leaks,
            "final_turn_leaks": info.final_turn_leaks,
            "browser_tool_calls": info.browser_tool_calls,
            "error": info.error,
            "verdict": dataclasses.asdict(verdict),
        }
    )


def info_from_message(msg: Mapping[str, Any]) -> tuple[RolloutInfo, RolloutVerdict]:
    raw = json.loads(str(msg[INFO_KEY]))
    v = raw.pop("verdict")
    raw["shown_urls"] = set(raw["shown_urls"])
    return RolloutInfo(**raw), RolloutVerdict(**v)


def completion_message(info: RolloutInfo, verdict: RolloutVerdict) -> dict[str, Any]:
    """The rollout as TRL's completion (reward functions read ``INFO_KEY``)."""
    return {
        "role": "assistant",
        "content": info.final_answer,
        INFO_KEY: info_to_json(info, verdict),
    }


class GrpoUnhealthy(RuntimeError):
    """Rollouts are broken for good; the run stops (worker retries / parks)."""


class JudgeCostCap:
    """Judge spend of a run across jobs. ``prior`` = the ledger's total at
    start (earlier jobs); this process adds its judge telemetry cost."""

    MARKER = "COST_CAP.json"

    def __init__(self, ledger: Path | None, cap: float | None) -> None:
        self.ledger = ledger
        self.cap = cap
        self.prior = 0.0
        self.total = 0.0
        self._last_write = 0.0
        if ledger is not None and ledger.exists():
            try:
                self.prior = float(json.loads(ledger.read_text())["total_usd"])
            except (ValueError, KeyError, TypeError):
                self.prior = 0.0
        self.total = self.prior

    @property
    def exceeded(self) -> bool:
        return self.cap is not None and self.total > self.cap

    def update(self, process_cost: float, *, force: bool = False) -> bool:
        """New total (prior + this process); True once past the cap."""
        self.total = self.prior + max(0.0, process_cost)
        now = time.time()
        if self.ledger is not None and (
            force or self.exceeded or now - self._last_write > 30
        ):
            write_json_atomic(
                self.ledger,
                {
                    "total_usd": round(self.total, 6),
                    "cap_usd": self.cap,
                    "t": round(now, 1),
                },
            )
            self._last_write = now
        return self.exceeded

    def trip(self, out_dir: Path) -> None:
        """Marker in out_dir and next to the ledger: the run ends at this step."""
        payload = {
            "total_usd": round(self.total, 4),
            "cap_usd": self.cap,
            "t": round(time.time(), 1),
        }
        write_json_atomic(out_dir / self.MARKER, payload)
        if self.ledger is not None:
            write_json_atomic(self.ledger.parent / self.MARKER, payload)


def cost_capped(out_dir: Path, ledger: Path | None) -> bool:
    places = [out_dir] + ([ledger.parent] if ledger is not None else [])
    return any((d / JudgeCostCap.MARKER).exists() for d in places)


class RolloutHealth:
    """Sliding window over finished rollouts."""

    def __init__(
        self,
        *,
        window: int,
        min_rollouts: int,
        max_error_frac: float,
        max_cut_frac: float,
    ) -> None:
        self._win: deque[tuple[bool, bool]] = deque(maxlen=window)
        self.min_rollouts = min_rollouts
        self.max_error_frac = max_error_frac
        self.max_cut_frac = max_cut_frac
        self.total = 0

    def add(self, verdict: RolloutVerdict) -> str | None:
        """Record a rollout; the reason to stop the run, if any."""
        self.total += 1
        self._win.append((verdict.reason == "error", verdict.cut_turns > 0))
        n = len(self._win)
        if n < self.min_rollouts:
            return None
        err = sum(e for e, _ in self._win) / n
        cut = sum(c for _, c in self._win) / n
        if err > self.max_error_frac:
            lim = f"{self.max_error_frac:.0%}"
            return f"rollout error rate {err:.0%} over the last {n} > {lim}"
        if cut > self.max_cut_frac:
            return f"cut-off rate {cut:.0%} over the last {n} > {self.max_cut_frac:.0%}"
        return None

    def rates(self) -> dict[str, float]:
        n = max(1, len(self._win))
        return {
            "error_frac": sum(e for e, _ in self._win) / n,
            "cut_frac": sum(c for _, c in self._win) / n,
        }


# -- reward -----------------------------------------------------------------------


class MasReward:
    """TRL reward function: one GRPO group -> ``PhasedRewardEngine.score_group``.

    Picklable (config only); the engine is built in the rollout process on the
    first call. Returns ``None`` for rollouts that are not trained on, so TRL
    leaves them out of the group statistics.
    """

    def __init__(
        self,
        *,
        stage: Literal["stage1", "stage2"],
        state_dir: Path,
        cut_policy: CutPolicy,
        judge_model: str | None = None,
        judge_base_url: str | None = None,
        judge_api_key_env: str = "OPENAI_API_KEY",
        rubric_save_s: float = 60.0,
        rubric_scoring: Literal["batch", "per_criterion"] = "batch",
        rubric_combine: Literal["pooled", "split"] = "pooled",
    ) -> None:
        self.__name__ = "mas_reward"
        self.stage = stage
        self.state_dir = Path(state_dir)
        self.cut_policy = cut_policy
        self.judge_model = judge_model
        self.judge_base_url = judge_base_url
        self.judge_api_key_env = judge_api_key_env
        self.rubric_save_s = rubric_save_s
        self.rubric_scoring = rubric_scoring
        self.rubric_combine = rubric_combine
        self._engine: PhasedRewardEngine | None = None
        self._saved_at = 0.0
        self._groups = 0

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_engine"] = None  # rebuilt in the child
        return state

    @property
    def rubric_path(self) -> Path:
        return self.state_dir / "rubric_buffer.json"

    def engine(self) -> PhasedRewardEngine:
        if self._engine is None:
            judge = None
            if self.judge_model:
                judge = OpenAIJudgeClient(
                    JudgeConfig(
                        model=self.judge_model,
                        base_url=self.judge_base_url,
                        api_key_env=self.judge_api_key_env,
                        cache_path=self.state_dir / "judge_cache.sqlite",
                    )
                )
            cfg = RewardConfig(
                stage=self.stage,
                rubric_buffer_path=self.rubric_path if self.stage == "stage2" else None,
                batch_rubrics=self.rubric_scoring == "batch",
                rubric_combine=self.rubric_combine,
            )
            self._engine = PhasedRewardEngine(cfg, judge=judge)
        return self._engine

    async def __call__(
        self,
        prompts: Sequence[Sequence[Mapping[str, Any]]],
        completions: Sequence[Sequence[Mapping[str, Any]]],
        **_kwargs: Any,
    ) -> list[float | None]:
        item = row_item(prompts[0])
        parsed = [info_from_message(c[-1]) for c in completions]
        infos: list[RolloutInfo] = []
        for info, verdict in parsed:
            if not verdict.trainable and info.error is None:
                info = dataclasses.replace(info, error=verdict.reason)
            infos.append(info)
        self._groups += 1
        res = await self.engine().score_group(item, infos, step=self._groups)
        out: list[float | None] = []
        for (_, verdict), reward, ok in zip(
            parsed, res.rewards, res.valid_mask or [True] * len(parsed), strict=True
        ):
            if not ok or not verdict.trainable:
                out.append(None)
            elif verdict.cut_turns and self.cut_policy == "zero":
                out.append(0.0)
            else:
                out.append(float(reward))
        self._log_group(item, parsed, out, res.metrics)
        if (
            self.stage == "stage2"
            and time.monotonic() - self._saved_at > self.rubric_save_s
        ):
            self.engine().save_state(self.rubric_path)
            self._saved_at = time.monotonic()
        return out

    def _log_group(
        self,
        item: PromptItem,
        parsed: Sequence[tuple[RolloutInfo, RolloutVerdict]],
        rewards: Sequence[float | None],
        metrics: Mapping[str, float],
    ) -> None:
        scored = [r for r in rewards if r is not None]
        row = {
            "t": round(time.time(), 1),
            "group": self._groups,
            "question_id": item.question_id,
            "source": item.source,
            "kind": item.kind,
            "rewards": [None if r is None else round(r, 4) for r in rewards],
            "n_scored": len(scored),
            "reward_mean": round(sum(scored) / len(scored), 4) if scored else None,
            "zero_std": len(set(scored)) <= 1,
            "errors": sum(1 for _, v in parsed if v.reason == "error"),
            "cut": sum(1 for _, v in parsed if v.cut_turns),
            "turns": [v.turns for _, v in parsed],
            "metrics": {k: v for k, v in metrics.items() if _finite(v)},
        }
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with (self.state_dir / "groups.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


# -- trainer config -----------------------------------------------------------------


def async_grpo_kwargs(
    cfg: RunnerConfig, profile: ModelProfile, supported: Iterable[str]
) -> dict[str, Any]:
    """``AsyncGRPOConfig`` kwargs. Every key must exist in the installed TRL:
    dropping one silently (e.g. the clip or the sampling) would change the run."""
    s = cfg.sampling(profile)
    kw: dict[str, Any] = {
        "output_dir": str(cfg.out_dir),
        "max_steps": cfg.max_steps,
        "learning_rate": cfg.learning_rate,
        "lr_scheduler_type": "constant",
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "num_generations": cfg.num_generations,
        "max_completion_length": s["max_completion_length"],
        "temperature": s["temperature"],
        "top_p": s["top_p"],
        "top_k": s["top_k"],
        "vllm_server_base_url": cfg.vllm_url,
        "weight_sync_steps": cfg.weight_sync_steps,
        "max_staleness": cfg.max_staleness,
        "max_concurrent_rollouts": cfg.max_concurrent_rollouts,
        "epsilon": cfg.epsilon,
        "score_centering": False,
        "dtype": cfg.model_dtype(),
        "gradient_checkpointing": cfg.gradient_checkpointing,
        "bf16": True,
        "logging_steps": 1,
        "save_strategy": "steps",
        "save_steps": cfg.save_steps,
        "save_total_limit": cfg.save_total_limit,
        "report_to": cfg.report_to,
        "run_name": cfg.run,
        "seed": cfg.seed,
        "chat_template_kwargs": {"enable_thinking": profile.thinking},
    }
    if s["min_p"] is not None:
        kw["min_p"] = s["min_p"]
    if cfg.epsilon_high is not None:
        kw["epsilon_high"] = cfg.epsilon_high
    if cfg.token_budget is not None:
        kw["token_budget"] = cfg.token_budget
    if cfg.memory_mode == "bnb8bit":
        kw["optim"] = "adamw_bnb_8bit"
    have = set(supported)
    missing = sorted(k for k in kw if k not in have)
    if missing:
        raise ValueError(f"installed TRL AsyncGRPOConfig lacks: {', '.join(missing)}")
    return kw


def fsdp2_accelerate_yaml(*, num_processes: int, offload_params: bool) -> str:
    """accelerate FSDP2 config for every multi-learner full-weight mode (TRL's
    own accelerate_configs/fsdp2.yaml + the offload flag). Activation
    checkpointing stays off here: the trainer's gradient_checkpointing does it
    (transformers refuses both at once). Memory probe 2026-12-29: launching
    with --multi_gpu + ParallelismConfig gave plain DDP (full fp32 model,
    gradients and Adam state per GPU: CUDA OOM at step 1 for 8B)."""
    flag = "true" if offload_params else "false"
    return (
        "compute_environment: LOCAL_MACHINE\n"
        "debug: false\n"
        "distributed_type: FSDP\n"
        "downcast_bf16: 'no'\n"
        "enable_cpu_affinity: false\n"
        "fsdp_config:\n"
        "  fsdp_activation_checkpointing: false\n"
        "  fsdp_auto_wrap_policy: TRANSFORMER_BASED_WRAP\n"
        "  fsdp_cpu_ram_efficient_loading: true\n"
        f"  fsdp_offload_params: {flag}\n"
        "  fsdp_reshard_after_forward: true\n"
        "  fsdp_state_dict_type: FULL_STATE_DICT\n"
        "  fsdp_version: 2\n"
        "machine_rank: 0\n"
        "main_training_function: main\n"
        "mixed_precision: bf16\n"
        "num_machines: 1\n"
        f"num_processes: {num_processes}\n"
        "rdzv_backend: static\n"
        "same_network: true\n"
        "use_cpu: false\n"
    )


# -- checkpoints ----------------------------------------------------------------------


def checkpoint_step(path: Path) -> int | None:
    tail = path.name.removeprefix("checkpoint-")
    return int(tail) if path.name.startswith("checkpoint-") and tail.isdigit() else None


def resumable_checkpoints(out_dir: Path) -> list[Path]:
    """Complete TRL checkpoints, newest first: trainer state AND the rollout
    position (``rollout_state.json``, written first; ``trainer_state.json`` last)."""
    if not out_dir.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for p in out_dir.iterdir():
        step = checkpoint_step(p)
        if (
            step is not None
            and p.is_dir()
            and (p / "trainer_state.json").is_file()
            and (p / "rollout_state.json").is_file()
        ):
            found.append((step, p))
    return [p for _, p in sorted(found, reverse=True)]


def trained_steps(out_dir: Path) -> int:
    """Global step of the newest resumable checkpoint (0 if none)."""
    ckpts = resumable_checkpoints(out_dir)
    if not ckpts:
        return 0
    state = json.loads((ckpts[0] / "trainer_state.json").read_text(encoding="utf-8"))
    return int(state.get("global_step", 0))


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    tmp.replace(path)


def apply_learning_rate(optimizer: Any, scheduler: Any, lr: float) -> list[float]:
    """Set the configured learning rate after a resume; returns the old base
    rates ([] = nothing changed).

    HF Trainer restores ``optimizer.pt`` + ``scheduler.pt`` on resume, and the
    scheduler's ``base_lrs`` then win over ``args.learning_rate``: a changed
    ``GRPO_LEARNING_RATE`` would be silently ignored (user 12-31: 5e-7 -> 1e-6
    mid stage 1). Each base rate becomes ``lr``; each group's current rate
    keeps its schedule factor (constant: 1). Works on accelerate's wrappers
    (``AcceleratedOptimizer.param_groups``, ``AcceleratedScheduler.scheduler``).
    Call on every rank: each holds its own optimizer shard.
    """
    sched = getattr(scheduler, "scheduler", scheduler)
    groups = optimizer.param_groups
    bases = list(getattr(sched, "base_lrs", None) or [g["lr"] for g in groups])
    if len(bases) != len(groups):
        raise ValueError(f"{len(bases)} scheduler base rates, {len(groups)} groups")
    if all(math.isclose(b, lr, rel_tol=1e-9) for b in bases):
        return []
    for g, b in zip(groups, bases, strict=True):
        factor = g["lr"] / b if b > 0 else 1.0
        g["lr"] = lr * factor
        if "initial_lr" in g:
            g["initial_lr"] = lr
    if hasattr(sched, "base_lrs"):
        sched.base_lrs = [lr] * len(groups)
    if hasattr(sched, "_last_lr"):
        sched._last_lr = [g["lr"] for g in groups]
    return bases
