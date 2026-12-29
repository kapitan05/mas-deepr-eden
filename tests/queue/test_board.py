"""Task parsing, picking, status, locks and outcomes of the board."""

from __future__ import annotations

import os
import time
from typing import Any

import pytest

from mas_deepr_eden.queue.board import (
    Board,
    LaneCtx,
    Task,
    expand_nodelist,
    parse_config,
    parse_task,
    pick,
)
from tests.queue.conftest import add_task


def t(**kw: Any) -> Task:
    return parse_task({"id": "x", "cmd": "true", "shape": "W1", **kw})


def ctx(kind: str = "W2", free: int = 2, total: int = 2, **kw: object) -> LaneCtx:
    d: dict[str, object] = {"node": "stud-2", "left_s": 1e6, "tmp_free_gb": 1e6, **kw}
    return LaneCtx(kind, free, total, **d)  # type: ignore[arg-type]


def test_parse_strict() -> None:
    assert t().retries == 1 and t().profile is None
    assert t(profile="qwen3-8b-think").profile == "qwen3-8b-think"
    bad: list[dict[str, Any]] = [
        {"id": "X"},
        {"shape": "W3"},
        {"cmd": "  "},
        {"priority": "5"},
        {"priority": True},
        {"filler": 1},
        {"retries": 9},
        {"requires": ["/abs"]},
        {"requires": ["a/../b"]},
        {"done_marker": "../x"},
        {"env": {"1BAD": "v"}},
        {"env": {"OK": 1}},
        {"profile": "Qwen 8B"},
        {"typo_field": 1},
    ]
    for kw in bad:
        with pytest.raises(ValueError):
            t(**kw)
    with pytest.raises(ValueError):
        parse_task({"id": "x", "shape": "W1"})


def test_pick_priority_filler_drain() -> None:
    hi = t(id="hi", shape="W2", priority=10)
    lo = t(id="lo", shape="W1", priority=1)
    fill = t(id="fill", shape="W1", priority=99, filler=True)
    assert pick([lo, hi, fill], ctx()) == hi
    # best task needs 2 GPUs, only 1 free: drain (start nothing, not even fillers)
    assert pick([lo, hi, fill], ctx(free=1)) is None
    assert pick([lo, fill], ctx(free=1)) == lo
    assert pick([fill], ctx(free=1)) == fill
    # shapes: W4 only on a W4 coordinator, CPU only on CPU lanes, W2 not on W1
    w4, cpu = t(id="w4", shape="W4"), t(id="cpu", shape="CPU")
    assert pick([w4, cpu], ctx()) is None
    assert pick([w4, hi], ctx("W4")) == w4
    assert pick([cpu, lo], ctx("CPU", 0, 0)) == cpu
    assert pick([hi], ctx("W1", 1, 1)) is None


def test_pick_constraints() -> None:
    a = t(id="a", node="stud-3")
    assert pick([a], ctx()) is None and pick([a], ctx(node="stud-3")) == a
    b = t(id="b", min_left_min=60)
    assert pick([b], ctx(left_s=3000)) is None and pick([b], ctx(left_s=4000)) == b
    c = t(id="c", min_tmp_gb=200)
    assert pick([c], ctx(tmp_free_gb=150)) is None


def test_nodelist_and_config() -> None:
    assert expand_nodelist("stud-[2-3]") == ["stud-2", "stud-3"]
    assert expand_nodelist("stud-2,stud-3") == ["stud-2", "stud-3"]
    assert expand_nodelist("n[01-02],x") == ["n01", "n02", "x"]
    assert expand_nodelist("a-[1,3-4]") == ["a-1", "a-3", "a-4"]
    assert parse_config("# c\nA=1\nexport B='x y'\nbad line\nC=\"z\"\n") == {
        "A": "1",
        "B": "x y",
        "C": "z",
    }
    # bash semantics: ` #` after a value starts a comment; not inside quotes
    assert parse_config("A=60   # temp\nB='x # y' # c\nC=u#v\nD=\n") == {
        "A": "60",
        "B": "x # y",
        "C": "u#v",
        "D": "",
    }


def test_bad_number_config_keeps_default(board: Board) -> None:
    (board.root / "config.env").write_text(
        "IDLE_EXIT_MIN=sixty\nPOLL_S=7  # fast\nCODE_REV=main # pinned\n"
    )
    for _ in range(3):
        cfg = board.config()
        assert cfg["IDLE_EXIT_MIN"] == "5"  # default, not a crash
        assert cfg["POLL_S"] == "7"
        assert cfg["CODE_REV"] == "main"
    ev = (board.root / "events.log").read_text()
    assert ev.count("IDLE_EXIT_MIN='sixty' is not a number; using 5") == 1


def test_status_flow(board: Board) -> None:
    add_task(board, id="a", cmd="true", requires=["out/ready"], done_marker="out/done")
    tasks, err = board.load_tasks()
    assert not err
    a = tasks["a"]
    assert board.status_of(a)[0] == "blocked"
    (board.repo / "out/ready").touch()
    assert board.status_of(a)[0] == "ready"
    tok = board.acquire("a", {"job": "1"}, 900)
    assert tok and board.status_of(a)[0] == "running"
    assert board.acquire("a", {"job": "2"}, 900) is None
    board.release("a", "wrong-token")
    assert board.status_of(a)[0] == "running"
    board.release("a", tok)
    # exit 0 but done_marker missing -> partial with cooldown
    assert board.record(a, 0, interrupted=False, ran_s=10, who={}) == "partial"
    assert board.status_of(a)[0] == "cooldown"
    (board.repo / "out/done").touch()
    assert board.status_of(a)[0] == "done"


def test_retry_park_release_cancel(board: Board) -> None:
    add_task(board, id="b", cmd="false", retries=1)
    b = board.load_tasks()[0]["b"]
    log = board.root / "logs" / "b.log"
    log.write_text("line1\nboom\n")
    assert (
        board.record(b, 3, interrupted=False, ran_s=1, who={}, log=str(log)) == "retry"
    )
    assert (
        board.record(b, 3, interrupted=False, ran_s=1, who={}, log=str(log)) == "parked"
    )
    assert board.status_of(b)[0] == "parked"
    txt = (board.root / "failed" / "b.txt").read_text()
    assert "rc=3" in txt and "boom" in txt
    # interrupted attempts (deadline) never count
    add_task(board, id="c", cmd="x", retries=0)
    c = board.load_tasks()[0]["c"]
    assert board.record(c, 143, interrupted=True, ran_s=999, who={}) == "interrupted"
    assert board.state("c").attempts == 0 and board.status_of(c)[0] == "ready"
    assert board.record(c, 75, interrupted=False, ran_s=999, who={}) == "partial"
    assert board.state("c").attempts == 0
    st = board.state("c")
    st.status = "cancelled"
    board.save_state("c", st)
    assert board.record(c, 0, interrupted=False, ran_s=1, who={}) == "cancelled"
    assert board.status_of(c)[0] == "cancelled"


def test_stale_lock_takeover(board: Board) -> None:
    tok = board.acquire("s", {"job": "old"}, 900)
    assert tok
    old = time.time() - 3600
    d = board.lock_dir("s")
    for p in (d / "heartbeat", d / "owner.json", d):
        os.utime(p, (old, old))
    assert board.acquire("s", {"job": "new"}, 900) is not None
    info = board.lock_info("s")
    assert info and info[0]["job"] == "new"
    assert any("stale lock" in e for e in board.tail_events(5))


def test_invalid_task_file_reported(board: Board) -> None:
    (board.root / "tasks" / "bad.json").write_text(
        '{"id": "bad", "shape": "W9", "cmd": "x"}'
    )
    (board.root / "tasks" / "other.json").write_text(
        '{"id": "mismatch", "shape": "W1", "cmd": "x"}'
    )
    tasks, errors = board.load_tasks()
    assert not tasks and set(errors) == {"bad.json", "other.json"}
