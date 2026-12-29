"""qctl add / list / release / cancel / edit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mas_deepr_eden.queue import cli
from mas_deepr_eden.queue.board import Board


def run(board: Board, *args: str) -> int:
    return cli.main(["--board", str(board.root), *args])


def test_add_validate_list(
    board: Board, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = tmp_path / "g.json"
    good.write_text(
        json.dumps(
            {
                "id": "probe-8b",
                "cmd": "true",
                "shape": "W1",
                "profile": "qwen3-8b-think",
            }
        )
    )
    bad = tmp_path / "b.json"
    bad.write_text(json.dumps({"id": "bad", "cmd": "true", "shape": "W5"}))
    assert run(board, "add", str(good)) == 0
    assert run(board, "add", str(good)) == 1  # exists
    assert run(board, "add", str(good), "--replace") == 0
    assert run(board, "add", str(bad)) == 1
    assert not (board.root / "tasks" / "bad.json").exists()
    capsys.readouterr()
    assert run(board, "list") == 0
    out = capsys.readouterr().out
    assert "probe-8b" in out and "ready" in out and "qwen3-8b-think" in out


def test_release_cancel_edit(board: Board, tmp_path: Path) -> None:
    f = tmp_path / "t.json"
    f.write_text(json.dumps({"id": "t", "cmd": "false", "shape": "W1", "retries": 0}))
    assert run(board, "add", str(f)) == 0
    t = board.load_tasks()[0]["t"]
    board.record(t, 1, interrupted=False, ran_s=1, who={})
    assert board.status_of(t)[0] == "parked"
    assert run(board, "release", "t") == 0
    assert board.status_of(t)[0] == "ready" and board.state("t").attempts == 0
    assert (
        run(board, "edit", "t", "priority=7", 'env={"A": "1"}', "cmd=echo fixed") == 0
    )
    t2 = board.load_tasks()[0]["t"]
    assert t2.priority == 7 and t2.env == {"A": "1"} and t2.cmd == "echo fixed"
    assert run(board, "edit", "t", "shape=W9") == 1
    assert run(board, "cancel", "t") == 0
    assert board.status_of(t2)[0] == "cancelled"
    ev = "\n".join(board.tail_events(10))
    assert "released t" in ev and "cancelled t" in ev
