"""GRPO runs for the thesis: one row per training step from the run's own logs.

Input: ``<grpo_root>/<run>/{step_metrics.jsonl, groups.jsonl, run_config.json,
status.json, judge_cost.json, DONE}`` as ``jobs/grpo/train_grpo.sh`` mirrors
them. Read-only; every file is optional (results arrive over days).

``groups.jsonl`` (one row per question: the rewards of its answers) has no step
field. A group belongs to the first step logged after it was scored, so "reward
at step N" = answers scored between the updates N-1 and N. Generation is
asynchronous: those answers can come from a model a few versions older.
"""

import json
import statistics
from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

Row = dict[str, Any]
DEFAULT_RUNS = ("grpo-stage1-8b-think", "grpo-stage2-8b-think")
_CONFIG_KEYS = (
    "model",
    "num_generations",
    "learning_rate",
    "epsilon",
    "epsilon_high",
    "max_staleness",
    "memory_mode",
    "judge_model",
)


def _rows(path: Path) -> list[Row]:
    """JSONL rows; a half-written last line (live copy) is skipped."""
    out: list[Row] = []
    if not path.is_file():
        return out
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                out.append(row)
    return out


def _obj(path: Path) -> Row:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _num(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _mean(values: Iterable[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(statistics.fmean(vals), 4) if vals else None


def training_steps(rows: Sequence[Row]) -> list[Row]:
    """Log rows of real updates, one per step, in order. A job that resumes from
    a checkpoint repeats steps: the repeated ones replace the lost ones."""
    out: list[Row] = []
    for row in rows:
        step, t = row.get("step"), _num(row.get("t"))
        if not isinstance(step, int) or t is None or _num(row.get("loss")) is None:
            continue
        while out and out[-1]["step"] >= step:
            out.pop()
        out.append(row)
    return out


def _kind_mean(groups: Sequence[Row], kind: str) -> float | None:
    return _mean(_num(g.get("reward_mean")) for g in groups if _kind(g) == kind)


def _kind(group: Mapping[str, Any]) -> str:
    return "short" if group.get("kind") == "short_form" else "long"


def _scored(group: Mapping[str, Any]) -> bool:
    n = _num(group.get("n_scored"))
    return n is None or n > 0


def step_row(row: Row, groups: Sequence[Row]) -> Row:
    """One step: trainer values + the groups scored since the last update."""
    answers = [_num(r) for g in groups for r in g.get("rewards") or []]
    scored = [g for g in groups if _scored(g)]
    long = [g.get("metrics") or {} for g in scored if _kind(g) == "long"]
    lost = sum(r is None for r in answers)
    return {
        "step": row["step"],
        "loss": _num(row.get("loss")),
        "grad_norm": _num(row.get("grad_norm")),
        "entropy": _num(row.get("entropy")),
        "step_s": _num(row.get("perf/step_s")),
        "staleness": _num(row.get("sample/staleness_mean")),
        "groups": len(groups),
        "answers": len(answers),
        "answers_lost": lost,
        "reward_short": _kind_mean(scored, "short"),
        "reward_long": _kind_mean(scored, "long"),
        "rubrics_fixed": _mean(_num(m.get("reward/persistent_mean")) for m in long),
        "rubrics_new": _mean(_num(m.get("reward/evolving_mean")) for m in long),
        "no_signal": _mean(float(bool(g.get("zero_std"))) for g in groups),
        "lost": round(lost / len(answers), 4) if answers else None,
        "turns": _mean(
            float(t) for g in groups for t in g.get("turns") or [] if isinstance(t, int)
        ),
    }


def _edge_means(steps: Sequence[Row], key: str) -> list[float | None]:
    """Mean of the first and the last tenth of the steps (at least 1 step)."""
    vals = [s[key] for s in steps if s.get(key) is not None]
    if not vals:
        return [None, None]
    n = max(1, len(vals) // 10)
    return [_mean(vals[:n]), _mean(vals[-n:])]


def run_section(run_dir: Path) -> Row | None:
    """One GRPO run, or None when it has no finished update yet."""
    logged = training_steps(_rows(run_dir / "step_metrics.jsonl"))
    if not logged:
        return None
    times = [float(r["t"]) for r in logged]
    by_step: list[list[Row]] = [[] for _ in logged]
    for group in _rows(run_dir / "groups.jsonl"):
        t = _num(group.get("t"))
        if t is None:
            continue
        i = bisect_left(times, t)
        if i < len(times):  # later: scored, but not part of an update yet
            by_step[i].append(group)
    steps = [step_row(r, g) for r, g in zip(logged, by_step, strict=True)]
    config = _obj(run_dir / "run_config.json").get("config") or {}
    groups = [g for gs in by_step for g in gs]
    answers = sum(s["answers"] for s in steps)
    seconds = [s["step_s"] for s in steps if s["step_s"] is not None]
    return {
        "run": run_dir.name,
        "stage": config.get("stage"),
        "done": (run_dir / "DONE").is_file(),
        "max_steps": config.get("max_steps")
        or _obj(run_dir / "status.json").get("max_steps"),
        "config": {k: config[k] for k in _CONFIG_KEYS if k in config},
        "steps": steps,
        "summary": {
            "steps": steps[-1]["step"],
            "questions": len({g.get("question_id") for g in groups}),
            "answers": answers,
            "reward_short": _edge_means(steps, "reward_short"),
            "reward_long": _edge_means(steps, "reward_long"),
            "no_signal": _mean(float(bool(g.get("zero_std"))) for g in groups),
            "lost": round(sum(s["answers_lost"] for s in steps) / answers, 4)
            if answers
            else None,
            "step_s_median": round(statistics.median(seconds), 1) if seconds else None,
            "hours": round(sum(seconds) / 3600, 2) if seconds else None,
            "judge_usd": _num(_obj(run_dir / "judge_cost.json").get("total_usd")),
        },
    }


def grpo_section(grpo_root: Path, runs: Sequence[str] = DEFAULT_RUNS) -> list[Row]:
    """The given runs in training order (stage 1, then stage 2)."""
    return [s for run in runs if (s := run_section(grpo_root / run)) is not None]
