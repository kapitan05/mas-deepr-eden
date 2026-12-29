"""Fixtures for the Eden task-board tests: a temp repo with a board."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mas_deepr_eden.queue.board import Board

SRC_ROOT = Path(__file__).resolve().parents[2]

FAST = {
    "POLL_S": "1",
    "GRACE_MIN": "0.1",
    "IDLE_EXIT_MIN": "0.05",
    "RETRY_DELAY_S": "0",
    "LOCK_STALE_S": "5",
    "LAUNCH_TIMEOUT_S": "30",
    "REEXEC_CHECK_S": "100000",
    "MIN_TMP_GB": "0",
    "NET_IFACE": "lo",
}


def write_config(b: Board, **kv: str) -> None:
    cfg = {**FAST, **kv}
    (b.root / "config.env").write_text("".join(f"{k}={v}\n" for k, v in cfg.items()))


def add_task(b: Board, **kw: Any) -> dict[str, Any]:
    d = {"shape": "W1", "min_left_min": 0, **kw}
    (b.root / "tasks" / f"{d['id']}.json").write_text(json.dumps(d))
    return d


@pytest.fixture
def board(tmp_path: Path) -> Board:
    repo = tmp_path / "repo"
    (repo / "out").mkdir(parents=True)
    b = Board(repo / "runs" / "queue", repo)
    write_config(b)
    return b
