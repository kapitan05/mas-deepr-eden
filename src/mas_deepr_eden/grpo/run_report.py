"""Summarize a GRPO run directory (smoke or production) from its own logs.

Reads ``runs/grpo/<run>/`` as ``jobs/grpo/train_grpo.sh`` mirrors it:
``step_metrics.jsonl`` (TRL log rows + peak GPU memory), ``groups.jsonl``
(one row per scored group, ``MasReward``), ``health.jsonl`` (fatal health
stops), ``status.json``, ``run_config.json``, ``DONE``, ``evals/step-*``.

Prints one JSON object: step time, peak learner memory, reward and its
spread, the share of groups with zero reward variance (no gradient), errors
and cut rollouts, and the projected hours for ``--project-steps`` steps at the
measured median step time. Stdlib only (runs on the Eden login node).

    python -m mas_deepr_eden.grpo.run_report runs/grpo/grpo-smoke-8b-think-w2 \\
        --project-steps 300
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any


def _rows(path: Path) -> Iterator[dict[str, Any]]:
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                yield row


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else None


def _median(xs: Sequence[float]) -> float | None:
    return round(statistics.median(xs), 3) if xs else None


def _mean(xs: Sequence[float]) -> float | None:
    return round(statistics.fmean(xs), 4) if xs else None


def step_times(rows: Sequence[dict[str, Any]]) -> list[float]:
    """Seconds between consecutive logged optimizer steps. Step 1's own
    time (vLLM warm-up, first rollouts) has no earlier log row, so it is
    never counted."""
    last: dict[int, float] = {}
    for r in rows:
        s, t = r.get("step"), _num(r.get("t"))
        if isinstance(s, int) and t is not None:
            last[s] = max(t, last.get(s, t))
    steps = sorted(last)
    return [
        last[b] - last[a] for a, b in itertools.pairwise(steps) if b == a + 1 and a > 0
    ]


def summarize(run_dir: Path, project_steps: int | None = None) -> dict[str, Any]:
    metrics = list(_rows(run_dir / "step_metrics.jsonl"))
    groups = list(_rows(run_dir / "groups.jsonl"))
    health = list(_rows(run_dir / "health.jsonl"))
    status: dict[str, Any] = {}
    if (run_dir / "status.json").is_file():
        status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))

    dts = step_times(metrics)
    peaks = [
        p for p in (_num(r.get("gpu/peak_alloc_gib")) for r in metrics) if p is not None
    ]
    losses = [x for x in (_num(r.get("loss")) for r in metrics) if x is not None]
    rewards = [
        x
        for g in groups
        for x in (_num(v) for v in g.get("rewards") or [])
        if x is not None
    ]
    means = [m for m in (_num(g.get("reward_mean")) for g in groups) if m is not None]
    n_roll = sum(len(g.get("rewards") or []) for g in groups)
    n_none = sum(1 for g in groups for v in g.get("rewards") or [] if v is None)
    turns = [t for g in groups for t in g.get("turns") or [] if isinstance(t, int)]
    sources = Counter(str(g.get("source")) for g in groups)
    by_source: dict[str, Any] = {}
    for src in sources:
        ms = [
            m
            for g in groups
            if str(g.get("source")) == src
            for m in [_num(g.get("reward_mean"))]
            if m is not None
        ]
        by_source[src] = {"groups": sources[src], "reward_mean": _mean(ms)}

    step_med = _median(dts)
    out: dict[str, Any] = {
        "run_dir": str(run_dir),
        "done": (run_dir / "DONE").is_file(),
        "step": status.get("step"),
        "max_steps": status.get("max_steps"),
        "step_s_median": step_med,
        "step_s_max": round(max(dts), 1) if dts else None,
        "steps_timed": len(dts),
        "peak_alloc_gib_max": round(max(peaks), 2) if peaks else None,
        "loss_last": losses[-1] if losses else None,
        "groups": len(groups),
        "rollouts": n_roll,
        "rollouts_untrained": n_none,
        "untrained_frac": round(n_none / n_roll, 3) if n_roll else None,
        "errors": sum(int(g.get("errors") or 0) for g in groups),
        "cut": sum(int(g.get("cut") or 0) for g in groups),
        "zero_std_frac": (
            round(sum(1 for g in groups if g.get("zero_std")) / len(groups), 3)
            if groups
            else None
        ),
        "reward_mean": _mean(rewards),
        "group_reward_mean_first_last": (
            [
                _mean(means[: max(1, len(means) // 4)]),
                _mean(means[-max(1, len(means) // 4) :]),
            ]
            if means
            else None
        ),
        "turns_median": _median([float(t) for t in turns]),
        "by_source": by_source,
        "health_stops": [h.get("fatal") for h in health if h.get("fatal")],
        "evals": sorted(
            p.name
            for p in (run_dir / "evals").glob("step-*")
            if (p / "READY").is_file()
        )
        if (run_dir / "evals").is_dir()
        else [],
    }
    if project_steps and step_med:
        out["projected_hours"] = round(project_steps * step_med / 3600.0, 1)
        out["projected_steps"] = project_steps
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--project-steps", type=int, default=None)
    a = ap.parse_args(argv)
    if not a.run_dir.is_dir():
        print(f"no run dir {a.run_dir}", file=sys.stderr)
        return 2
    print(json.dumps(summarize(a.run_dir, a.project_steps), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
