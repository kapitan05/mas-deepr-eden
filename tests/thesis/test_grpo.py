import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from mas_deepr_eden.thesis.collect import collect
from mas_deepr_eden.thesis.final import bootstrap_ci
from mas_deepr_eden.thesis.grpo import run_section, training_steps


def _figures() -> ModuleType:
    path = Path(__file__).resolve().parents[2] / "tools" / "thesis" / "figures.py"
    spec = importlib.util.spec_from_file_location("thesis_figures", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["thesis_figures"] = module
    spec.loader.exec_module(module)
    return module


def _group(t: float, rewards: list[float | None], kind: str = "short_form") -> str:
    ok = [r for r in rewards if r is not None]
    row = {
        "t": t,
        "question_id": f"q{t}",
        "kind": kind,
        "rewards": rewards,
        "n_scored": len(ok),
        "reward_mean": sum(ok) / len(ok) if ok else None,
        "zero_std": len(set(ok)) < 2,
        "turns": [6, 8],
        "metrics": {"reward/persistent_mean": 0.6, "reward/evolving_mean": 0.2}
        if kind == "long_form"
        else {},
    }
    return json.dumps(row)


def _run(root: Path, name: str, stage: str, groups: list[str]) -> Path:
    d = root / "grpo" / name
    d.mkdir(parents=True)
    steps = [
        {"step": 1, "t": 100.0, "loss": 0.1},
        {"step": 2, "t": 200.0, "loss": 0.2, "perf/step_s": 100.0},
        {"step": 2, "t": 201.0, "train_loss": 0.15},  # TRL's closing summary row
    ]
    (d / "step_metrics.jsonl").write_text("\n".join(map(json.dumps, steps)) + "\n")
    (d / "groups.jsonl").write_text("\n".join(groups) + "\n")
    (d / "run_config.json").write_text(
        json.dumps({"config": {"stage": stage, "max_steps": 2}})
    )
    return d


def test_groups_go_to_the_next_update(tmp_path: Path) -> None:
    d = _run(
        tmp_path,
        "r",
        "stage2",
        [
            _group(50, [1.0, 0.0]),
            _group(100, [1.0, 1.0]),  # scored exactly at the update: still step 1
            _group(150, [0.5, 0.0], "long_form"),
            _group(160, [None, None]),  # both runs failed: no reward, still lost
            _group(250, [1.0, 1.0]),  # after the last update: not counted
            '{"t": 260, "rew',  # half-written line of a live copy
        ],
    )
    run = run_section(d)
    assert run is not None
    one, two = run["steps"]
    assert (one["groups"], one["reward_short"], one["reward_long"]) == (2, 0.75, None)
    assert one["no_signal"] == 0.5
    assert (two["groups"], two["reward_short"], two["reward_long"]) == (2, None, 0.25)
    assert (two["rubrics_fixed"], two["rubrics_new"]) == (0.6, 0.2)
    assert (two["answers"], two["answers_lost"], two["lost"]) == (4, 2, 0.5)
    assert run["summary"]["answers"] == 8
    assert run["summary"]["steps"] == 2


def test_resumed_job_replaces_repeated_steps() -> None:
    def row(step: int, t: float) -> dict[str, float]:
        return {"step": step, "t": t, "loss": 0.0}

    # stopped after step 4, resumed from the step-2 checkpoint, now at step 3
    logged = [row(1, 10), row(2, 20), row(3, 30), row(4, 40), row(3, 90)]
    kept = training_steps(logged)
    assert [(r["step"], r["t"]) for r in kept] == [(1, 10), (2, 20), (3, 90)]


def test_no_run_yet(tmp_path: Path) -> None:
    assert run_section(tmp_path / "missing") is None
    assert collect(tmp_path)["grpo"] == {
        "start_eval": None,
        "start_tracking": None,
        "runs": [],
    }


def test_stage_order_eval_start_and_figures(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    _run(tmp_path, "grpo-stage1-8b-think", "stage1", [_group(50, [1.0, 0.0])])
    s2 = _run(
        tmp_path,
        "grpo-stage2-8b-think",
        "stage2",
        [_group(50, [1.0, 0.0]), _group(60, [0.5, 0.0], "long_form")],
    )
    (s2 / "judge_cost.json").write_text(json.dumps({"total_usd": 1.5}))
    sft = tmp_path / "sft" / "qwen3-8b-think"
    for d, acc in ((sft / "evals/step-90", 0.3), (s2 / "evals/step-2", 0.4)):
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({"eval/frames/short/acc": acc}))
    (sft / "FINAL_MODEL.json").write_text(json.dumps({"step": 90}))

    data = collect(tmp_path)
    assert [r["stage"] for r in data["grpo"]["runs"]] == ["stage1", "stage2"]
    fig = _figures()
    # stage 2 step 2 comes after the 2 steps of stage 1; step 0 is the SFT model
    assert [(x, e["frames_acc"]) for x, _n, e in fig.grpo_eval_rows(data)] == [
        (0, 0.3),
        (4, 0.4),
    ]
    out = tmp_path / "fig"
    out.mkdir()
    for name in ("grpo_reward", "grpo_rubrics", "grpo_health", "grpo_eval"):
        assert dict(fig.FIGURES)[name](data, out)
        assert (out / f"{name}.pdf").stat().st_size > 0
    text = "\n".join(fig.grpo_tables_md(data))
    assert "1.50" in text and "stage 2, step 2" in text


def test_bootstrap_interval() -> None:
    ci = bootstrap_ci([0.0, 1.0] * 200)  # mean 0.5, standard error 0.025
    assert ci is not None
    assert ci[0] == pytest.approx(0.451, abs=0.01)
    assert ci[1] == pytest.approx(0.549, abs=0.01)
    assert bootstrap_ci([0.0, 1.0] * 200) == ci  # fixed seed
    assert bootstrap_ci([1.0]) is None
