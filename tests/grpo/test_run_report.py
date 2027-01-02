"""run_report: GRPO run directory summary."""

from __future__ import annotations

import json
from pathlib import Path

from mas_deepr_eden.grpo.run_report import main, step_times, summarize


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + "broken\n")


def test_step_times_skip_first_step_and_gaps() -> None:
    rows = [
        {"step": 1, "t": 100.0},
        {"step": 2, "t": 160.0},
        {"step": 2, "t": 165.0},  # later log row of the same step wins
        {"step": 3, "t": 225.0},
        {"step": 5, "t": 400.0},  # gap: not a step interval
    ]
    assert step_times(rows) == [65.0, 60.0]


def test_summarize_smoke_dir(tmp_path: Path) -> None:
    _write(
        tmp_path / "step_metrics.jsonl",
        [
            {"step": s, "t": 100.0 * s, "loss": 0.1 * s, "gpu/peak_alloc_gib": 40.0 + s}
            for s in range(1, 5)
        ],
    )
    _write(
        tmp_path / "groups.jsonl",
        [
            {
                "source": "2wiki",
                "rewards": [1.0, 0.0, None, 1.0],
                "reward_mean": 0.6667,
                "zero_std": False,
                "errors": 1,
                "cut": 0,
                "turns": [5, 6, 2, 5],
            },
            {
                "source": "hotpotqa",
                "rewards": [0.0, 0.0, 0.0, 0.0],
                "reward_mean": 0.0,
                "zero_std": True,
                "errors": 0,
                "cut": 0,
                "turns": [4, 4, 4, 4],
            },
        ],
    )
    (tmp_path / "status.json").write_text(json.dumps({"step": 4, "max_steps": 4}))
    (tmp_path / "DONE").write_text("step=4\n")
    (tmp_path / "evals" / "step-4").mkdir(parents=True)
    (tmp_path / "evals" / "step-4" / "READY").touch()
    out = summarize(tmp_path, project_steps=300)
    assert out["done"] and out["step"] == 4
    assert out["step_s_median"] == 100.0 and out["steps_timed"] == 3
    assert out["projected_hours"] == round(300 * 100.0 / 3600, 1)
    assert out["peak_alloc_gib_max"] == 44.0
    assert out["rollouts"] == 8 and out["rollouts_untrained"] == 1
    assert out["errors"] == 1 and out["zero_std_frac"] == 0.5
    assert out["by_source"]["2wiki"]["groups"] == 1
    assert out["evals"] == ["step-4"]


def test_main_missing_dir(tmp_path: Path) -> None:
    assert main([str(tmp_path / "nope")]) == 2
