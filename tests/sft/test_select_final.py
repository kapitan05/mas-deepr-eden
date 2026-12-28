"""select_final: FINAL_MODEL = better of epoch 3 and the final step."""

import json
from pathlib import Path

from mas_deepr_eden.sft.select_final import main


def _step(
    root: Path, step: int, metrics: dict[str, float], graded: dict[str, float]
) -> None:
    d = root / f"step-{step}"
    d.mkdir(parents=True)
    (d / "READY").touch()
    (d / "metrics.json").write_text(json.dumps(metrics))
    (d / "graded.json").write_text(json.dumps(graded))


def _run(tmp_path: Path, e3: float, e5: float) -> Path:
    run = tmp_path / "runs/sft/r"
    ev = run / "evals"
    _step(ev, 0, {"eval/frames/short/acc": 0.9}, {"graded/research_qa/long/score": 0.9})
    _step(
        ev,
        120,
        {"eval/frames/short/acc": e3, "eval/indomain/short/acc": 0.5},
        {"graded/research_qa/long/score": 0.5},
    )
    _step(
        ev,
        200,
        {"eval/frames/short/acc": e5, "eval/indomain/short/acc": 0.5},
        {"graded/research_qa/long/score": 0.5, "graded/indomain/long/score": 0.9},
    )
    (ev / "epoch-3").write_text("120\n")
    return run


def test_picks_better_epoch_and_never_overwrites(tmp_path: Path) -> None:
    run = _run(tmp_path, e3=0.6, e5=0.4)
    assert main(["--run-dir", "runs/sft/r", "--repo", str(tmp_path)]) == 0
    assert (run / "FINAL_MODEL").read_text() == "runs/sft/r/evals/step-120\n"
    rep = json.loads((run / "FINAL_MODEL.json").read_text())
    assert rep["chosen"] == "epoch-3" and rep["metrics_compared"] == [
        "frames_acc", "rqa_score", "indomain_short",
    ]  # fmt: skip
    assert (run / "evals/step-120/KEEP").exists()
    (run / "FINAL_MODEL").write_text("human/choice\n")
    assert main(["--run-dir", "runs/sft/r", "--repo", str(tmp_path)]) == 0
    assert (run / "FINAL_MODEL").read_text() == "human/choice\n"


def test_tie_keeps_final_step(tmp_path: Path) -> None:
    run = _run(tmp_path, e3=0.5, e5=0.5)
    assert main(["--run-dir", str(run), "--repo", str(tmp_path)]) == 0
    assert (run / "FINAL_MODEL").read_text() == "runs/sft/r/evals/step-200\n"


def test_missing_metrics_or_marker(tmp_path: Path) -> None:
    run = _run(tmp_path, e3=0.5, e5=0.5)
    (run / "evals/step-120/metrics.json").unlink()
    (run / "evals/step-120/graded.json").unlink()
    assert main(["--run-dir", str(run), "--repo", str(tmp_path)]) == 2
    (run / "evals/epoch-3").unlink()
    assert main(["--run-dir", str(run), "--repo", str(tmp_path)]) == 2
    assert not (run / "FINAL_MODEL").exists()
