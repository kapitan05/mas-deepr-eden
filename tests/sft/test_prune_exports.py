"""prune_exports: unchosen SFT exports lose their weights only when finished,
final chosen, on HF, tracked and named by no open board task (user OK 12-29)."""

from __future__ import annotations

import json
from pathlib import Path

from mas_deepr_eden.queue.board import Board
from mas_deepr_eden.sft import prune_exports, track_final


def _export(run: Path, step: int, *, hf: bool = True, tracked: bool = True) -> Path:
    d = run / "evals" / f"step-{step}"
    d.mkdir(parents=True)
    (d / "model-00001-of-00002.safetensors").write_bytes(b"w" * 10)
    (d / "model-00002-of-00002.safetensors").write_bytes(b"w" * 10)
    (d / "config.json").write_text("{}")
    (d / "READY").touch()
    if hf:
        (d / "ON_HF").touch()
    if tracked:
        (d / "track").mkdir()
        (d / "track" / "DONE").touch()
    return d


def _setup(tmp_path: Path) -> tuple[Path, Path, Board]:
    repo = tmp_path / "repo"
    run = repo / "runs/sft/r"
    run.mkdir(parents=True)
    (run / "TRAIN_DONE").touch()
    board = Board(repo / "runs/queue", repo)
    return repo, run, board


def _task(board: Board, tid: str, **kw: object) -> None:
    d = {"id": tid, "cmd": "true", "shape": "W1", **kw}
    (board.root / "tasks" / f"{tid}.json").write_text(json.dumps(d))


def test_prunes_unchosen_keeps_final_and_rows(tmp_path: Path) -> None:
    repo, run, board = _setup(tmp_path)
    e1, e3, fin = _export(run, 65), _export(run, 196), _export(run, 265)
    (run / "FINAL_MODEL").write_text("runs/sft/r/evals/step-265\n")
    (run / "evals" / "EPOCH1_MODEL").write_text("runs/sft/r/evals/step-65\n")
    # done task naming epoch 1 through a marker: no longer blocks
    _task(
        board,
        "e1-done",
        env={"MODEL_FILE": "runs/sft/r/evals/EPOCH1_MODEL"},
        done_marker="out/e1",
    )
    (repo / "out").mkdir()
    (repo / "out" / "e1").touch()
    # open task naming the final model: final is kept anyway
    _task(board, "final-eval", env={"MODEL_FILE": "runs/sft/r/FINAL_MODEL"})
    assert prune_exports.main(["--run-dir", "runs/sft/r", "--repo", str(repo)]) == 0
    for d in (e1, e3):
        assert not list(d.glob("*.safetensors"))
        assert not (d / "READY").exists()
        rec = json.loads((d / "WEIGHTS_PRUNED").read_text())
        assert rec["hf_path"] == d.name and len(rec["files"]) == 2
        assert (d / "config.json").exists() and (d / "track/DONE").exists()
    assert len(list(fin.glob("*.safetensors"))) == 2 and (fin / "READY").exists()
    assert "step-65 weights deleted" in (run / "events.log").read_text()
    # tracking rows survive; pending ignores them
    assert track_final.exports(run) == [fin]
    assert track_final.exports(run, with_pruned=True) == [e1, e3, fin]


def test_keeps_when_a_guard_fails(tmp_path: Path) -> None:
    repo, run, board = _setup(tmp_path)
    no_hf = _export(run, 13, hf=False)
    untracked = _export(run, 26, tracked=False)
    named = _export(run, 65)
    _export(run, 265)
    (run / "FINAL_MODEL").write_text(str(run / "evals/step-265") + "\n")
    (run / "evals" / "EPOCH1_MODEL").write_text("runs/sft/r/evals/step-65\n")
    _task(board, "e1-open", env={"MODEL_FILE": "runs/sft/r/evals/EPOCH1_MODEL"})
    prune, keep = prune_exports.plan(run, repo, board)
    assert prune == []
    why = {d.name: w for d, w in keep}
    assert why[no_hf.name] == "not on HF"
    assert why[untracked.name] == "tracking eval not done"
    assert why[named.name] == "open tasks: e1-open"
    assert why["step-265"] == "final model"
    # a cancelled task no longer blocks
    st = board.root / "state" / "e1-open.json"
    st.write_text(json.dumps({"status": "cancelled"}))
    prune, _ = prune_exports.plan(run, repo, board)
    assert prune == [named]


def test_nothing_before_final_model(tmp_path: Path) -> None:
    repo, run, board = _setup(tmp_path)
    _export(run, 65)
    assert prune_exports.plan(run, repo, board) == ([], [(run, "no READY FINAL_MODEL")])
    (run / "TRAIN_DONE").unlink()
    assert prune_exports.plan(run, repo, board) == ([], [(run, "no TRAIN_DONE")])
