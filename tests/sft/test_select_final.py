"""select_final: FINAL_MODEL = better of epoch 3 and the final step, scored on
the tracking subsets of the final benchmarks (track_final.py)."""

import json
from pathlib import Path

from mas_deepr_eden.sft.select_final import main
from mas_deepr_eden.sft.track_final import BENCHES

IDS = {b: [f"{b}-0", f"{b}-1"] for b in BENCHES}


def _sets(repo: Path) -> None:
    d = repo / "runs/data/eval_final/track"
    d.mkdir(parents=True, exist_ok=True)
    benches = {b: {"n": 2, "ids": ids} for b, ids in IDS.items()}
    (d / "manifest.json").write_text(json.dumps({"benches": benches}))


def _step(root: Path, step: int, scores: dict[str, float]) -> None:
    d = root / f"step-{step}"
    d.mkdir(parents=True)
    (d / "READY").touch()
    for bench, s in scores.items():
        bd = d / "track" / bench
        bd.mkdir(parents=True)
        rows = [{"question_id": q, "score": s} for q in IDS[bench]]
        (bd / "per_question.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )


def _run(tmp_path: Path, e3: float, e5: float) -> Path:
    _sets(tmp_path)
    run = tmp_path / "runs/sft/r"
    ev = run / "evals"
    _step(ev, 120, {"frames": e3, "research_qa": 0.5, "healthbench": 0.5})
    _step(ev, 200, {"frames": e5, "research_qa": 0.5, "healthbench": 0.5, "sqav2": 0.9})
    (ev / "epoch-3").write_text("120\n")
    return run


def test_picks_better_epoch_and_never_overwrites(tmp_path: Path) -> None:
    run = _run(tmp_path, e3=0.6, e5=0.4)
    assert main(["--run-dir", "runs/sft/r", "--repo", str(tmp_path)]) == 0
    assert (run / "FINAL_MODEL").read_text() == "runs/sft/r/evals/step-120\n"
    rep = json.loads((run / "FINAL_MODEL.json").read_text())
    # sqav2 only graded for the final step: compared on the common benches
    assert rep["chosen"] == "epoch-3" and rep["metrics_compared"] == [
        "frames", "research_qa", "healthbench",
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
    (run / "evals/epoch-3").unlink()
    assert main(["--run-dir", str(run), "--repo", str(tmp_path)]) == 2
    (run / "evals/epoch-3").write_text("120\n")
    for bench in ("frames", "research_qa", "healthbench"):  # step-120 ungraded
        (run / f"evals/step-120/track/{bench}/per_question.jsonl").unlink()
    assert main(["--run-dir", str(run), "--repo", str(tmp_path)]) == 2
    assert not (run / "FINAL_MODEL").exists()


def _full(tmp_path: Path, e3: float, e5: float) -> Path:
    _sets(tmp_path)
    run = tmp_path / "runs/sft/r"
    ev = run / "evals"
    _step(ev, 120, {b: e3 for b in BENCHES})
    _step(ev, 200, {b: e5 for b in BENCHES})
    (ev / "epoch-3").write_text("120\n")
    return run


def test_fallback_compares_when_all_five_graded(tmp_path: Path) -> None:
    run = _full(tmp_path, e3=0.7, e5=0.4)
    assert main(["--run-dir", str(run), "--repo", str(tmp_path), "--fallback"]) == 0
    rep = json.loads((run / "FINAL_MODEL.json").read_text())
    assert rep["chosen"] == "epoch-3" and "fallback" not in rep
    assert (run / "FINAL_MODEL").read_text() == "runs/sft/r/evals/step-120\n"


def test_fallback_final_step_when_tracking_incomplete(tmp_path: Path) -> None:
    """User 12-30: never wait for a human. Partial grading (sqav2 missing for
    epoch 3) or no metrics at all -> epoch 5, with the reason recorded."""
    run = _run(tmp_path, e3=0.9, e5=0.1)  # epoch 3 better on the common benches
    args = ["--run-dir", str(run), "--repo", str(tmp_path), "--fallback"]
    assert main([*args, "--reason", "task parked"]) == 0
    assert (run / "FINAL_MODEL").read_text() == "runs/sft/r/evals/step-200\n"
    rep = json.loads((run / "FINAL_MODEL.json").read_text())
    assert rep["chosen"] == "final" and rep["fallback"] == "incomplete tracking"
    assert rep["reason"] == "task parked" and "graded" in rep["problem"]
    assert (run / "evals/step-200/KEEP").exists()


def test_fallback_without_marker_or_final(tmp_path: Path) -> None:
    run = _full(tmp_path, e3=0.5, e5=0.5)
    (run / "evals/epoch-3").unlink()
    args = ["--run-dir", str(run), "--repo", str(tmp_path), "--fallback"]
    assert main(args) == 0  # no epoch-3 marker: final step
    assert (run / "FINAL_MODEL").read_text() == "runs/sft/r/evals/step-200\n"
    (run / "FINAL_MODEL").unlink()
    (run / "evals/epoch-3").write_text("120\n")
    (run / "evals/step-200/READY").unlink()  # final export not ready: epoch 3
    assert main(args) == 0
    assert (run / "FINAL_MODEL").read_text() == "runs/sft/r/evals/step-120\n"
    (run / "FINAL_MODEL").unlink()
    (run / "evals/step-120/READY").unlink()  # nothing exported: exit 2
    assert main(args) == 2 and not (run / "FINAL_MODEL").exists()
