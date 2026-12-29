import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from mas_deepr_eden.thesis.collect import collect
from mas_deepr_eden.thesis.final import BENCHES
from mas_deepr_eden.thesis.tracking import tracking_rows

BASE = "base-qwen3-8b-think"


def _figures() -> ModuleType:
    path = Path(__file__).resolve().parents[2] / "tools" / "thesis" / "figures.py"
    spec = importlib.util.spec_from_file_location("thesis_figures", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["thesis_figures"] = module
    spec.loader.exec_module(module)
    return module


def _bench(place: Path, scores: list[float], done: bool = True) -> None:
    place.mkdir(parents=True)
    rows = [{"question_id": f"q{i}", "score": s} for i, s in enumerate(scores)]
    (place / "per_question.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    if done:
        mean = sum(scores) / len(scores)
        (place / "results.json").write_text(json.dumps({"headline": mean}))


def _tree(root: Path) -> None:
    sft, grpo = root / "sft" / "qwen3-8b-think", root / "grpo" / "grpo-stage1-8b-think"
    for bench in BENCHES:
        # the full benchmark has more questions than the small test (q0, q1)
        _bench(root / "eval_final" / BASE / bench, [0.0, 0.5, 1.0, 1.0])
        _bench(root / "eval_final" / "sft-qwen3-8b-think-e1" / bench, [0.5] * 4)
        _bench(sft / "evals" / "step-65" / "track" / bench, [0.5, 0.5])
        _bench(grpo / "evals" / "step-50" / "track" / bench, [1.0, 0.5])
    _bench(sft / "evals" / "step-159" / "track" / "frames", [1.0, 1.0])
    _bench(sft / "evals" / "step-159" / "track" / "simpleqa", [1.0], done=False)
    (sft / "FINAL_MODEL.json").write_text(json.dumps({"step": 65}))
    (grpo / "step_metrics.jsonl").write_text(
        json.dumps({"step": 1, "t": 1.0, "loss": 0.1}) + "\n"
    )
    group = {"t": 0.5, "question_id": "q", "kind": "short_form", "rewards": [0, 1]}
    (grpo / "groups.jsonl").write_text(json.dumps(group) + "\n")


def test_base_is_scored_on_the_same_questions(tmp_path: Path) -> None:
    _tree(tmp_path)
    run, base = tmp_path / "sft" / "qwen3-8b-think", tmp_path / "eval_final" / BASE
    rows = tracking_rows(run, base, {65: 1.2})
    assert [r["step"] for r in rows] == [0, 65, 159]
    assert rows[0]["benches"]["frames"]["score"] == 0.25  # q0, q1 only, not 0.625
    assert rows[1]["epoch"] == 1.2 and rows[1]["benches"]["sqav2"]["n"] == 2
    assert set(rows[2]["benches"]) == {"frames"}  # simpleqa is not finished
    assert tracking_rows(tmp_path / "none", base, {}) == []


def test_plots_tables_and_epoch_1_is_not_the_final_model(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    _tree(tmp_path)
    data = collect(tmp_path)
    fig, out = _figures(), tmp_path / "out"
    out.mkdir()
    assert fig.fig_eval(data, out) and (out / "eval_by_checkpoint.png").exists()
    assert [x for x, _n, _b in fig.grpo_tracking(data)] == [0, 50]
    assert fig.fig_grpo_eval(data, out) and (out / "grpo_eval.png").exists()
    text = "\n".join(fig.tracking_tables_md(data))
    assert "| Base | 25.0 |" in text and "| GRPO stage 1, step 50 | 75.0 |" in text
    e1, final = "sft-qwen3-8b-think-e1", "sft-qwen3-8b-think"
    assert fig.model_order([final, e1, BASE]) == [BASE, e1, final]
    assert fig.model_name(e1) == "SFT Qwen3-8B, epoch 1"
    assert fig.our_steps(data["final"]["models"]) == [BASE, None, None]
    assert fig.our_steps({BASE: {}, e1: {}, final: {}}) == [BASE, final, None]


def test_example_plots_until_the_data_comes(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    fig = _figures()
    names = sorted(fig.WITH_EXAMPLE)
    assert sorted(fig.draw_examples(names, tmp_path)) == names
    assert len(list((tmp_path / "examples").glob("*.png"))) == len(names)
    assert not list(tmp_path.rglob("*.pdf"))  # nothing to put into the thesis
    fig.draw_examples([n for n in names if n != "grpo_reward"], tmp_path)
    assert not (tmp_path / "examples" / "grpo_reward.png").exists()
