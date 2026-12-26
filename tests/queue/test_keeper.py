"""Keeper: launch requests, pool top-up with squeue-blip guard, BOARD.txt."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from mas_deepr_eden.queue import keeper
from mas_deepr_eden.queue.board import Board
from tests.queue.conftest import add_task, write_config


class FakeSlurm:
    def __init__(
        self, squeue: dict[str, str], sacct: str = "", user_q: str = ""
    ) -> None:
        self.squeue, self.sacct, self.user_q = squeue, sacct, user_q
        self.calls: list[list[str]] = []
        self.fail_squeue = False

    def __call__(self, argv: list[str], timeout: float) -> tuple[int, str]:
        self.calls.append(argv)
        if argv[0] == "squeue":
            if self.fail_squeue:
                return 1, ""
            if "-j" in argv:
                return 0, self.squeue.get(argv[argv.index("-j") + 1], "")
            return 0, self.user_q
        if argv[0] == "sacct":
            return 0, self.sacct
        if argv[0] == "bash" and argv[1].endswith("submit.sh"):
            return 0, "777\n"
        return 1, ""


def req(b: Board, job: str, kind: str = "lane", **kw: object) -> Path:
    d = {
        "job": job,
        "kind": kind,
        "nodes": ["stud-3"],
        "gpus": 2,
        "cpus": 32,
        "mem_mb": 204800,
        "created": time.time(),
        "rev": "abc123",
        "lane": 1,
        **kw,
    }
    p = b.root / "launch" / f"{job}-{kind}-1.json"
    p.write_text(json.dumps(d))
    return p


def test_srun_argv() -> None:
    a = keeper.srun_argv(
        {
            "job": "9",
            "kind": "multi",
            "nodes": ["stud-2", "stud-3"],
            "gpus": 2,
            "cpus": 32,
            "mem_mb": 1000,
            "task": "g",
            "run_dir": "/r",
            "master_ip": "1.2.3.4",
        },
        "/w.sh",
    )
    assert a[:4] == ["srun", "--jobid=9", "--overlap", "-N2"]
    assert "--gres=gpu:rtx6000:2" in a and "--ntasks-per-node=1" in a
    assert a[a.index("-w") + 1] == "stud-2,stud-3"
    assert (
        a[-10:]
        == [
            "bash",
            "/w.sh",
            "multi",
            "--task",
            "g",
            "--run-dir",
            "/r",
            "--master-ip",
            "1.2.3.4",
            "--nodes",
            "stud-2,stud-3",
        ][-10:]
    )
    cpu = keeper.srun_argv(
        {
            "job": "9",
            "kind": "lane",
            "nodes": ["n"],
            "gpus": 0,
            "cpus": 1,
            "mem_mb": 10,
        },
        "/w.sh",
    )
    assert not any(x.startswith("--gres") for x in cpu)
    with pytest.raises(ValueError):
        keeper.srun_argv(
            {
                "job": "9",
                "kind": "rm",
                "nodes": ["n"],
                "gpus": 0,
                "cpus": 1,
                "mem_mb": 1,
            },
            "/w.sh",
        )


def test_launch_lifecycle(board: Board, monkeypatch: pytest.MonkeyPatch) -> None:
    launched: list[list[str]] = []

    def fake_launch(argv: list[str], log: Path, rc: Path, env: dict[str, str]) -> int:
        launched.append(argv)
        return 4242

    monkeypatch.setattr(keeper, "launch_detached", fake_launch)
    p_run = req(board, "1")
    p_pend = req(board, "2")
    p_done = req(board, "3")
    p_old = req(board, "4", created=time.time() - 3600)
    fake = FakeSlurm({"1": "RUNNING", "2": "PENDING", "3": ""}, sacct="COMPLETED\n")
    # job 3: squeue empty, sacct says COMPLETED -> expired; 4: too old -> expired
    fake.squeue["4"] = "PENDING"
    keeper.process_launches(board, fake)
    assert len(launched) == 1 and launched[0][1] == "--jobid=1"
    assert p_run.with_suffix(".started").exists()
    assert (
        not p_pend.with_suffix(".started").exists()
        and not p_pend.with_suffix(".expired").exists()
    )
    assert (
        p_done.with_suffix(".expired").exists()
        and p_old.with_suffix(".expired").exists()
    )
    keeper.process_launches(board, fake)  # idempotent
    assert len(launched) == 1
    p_pend.with_suffix(".cancel").touch()
    fake.squeue["2"] = "RUNNING"
    keeper.process_launches(board, fake)
    assert len(launched) == 1  # cancelled by the worker: never launched


def test_squeue_blip_never_expires_a_running_job(
    board: Board, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(keeper, "launch_detached", lambda *a: 1)
    p = req(board, "5")
    fake = FakeSlurm({"5": ""}, sacct="")  # both empty: no answer
    keeper.process_launches(board, fake)
    assert (
        not p.with_suffix(".expired").exists()
        and not p.with_suffix(".started").exists()
    )


def test_top_up(board: Board) -> None:
    write_config(board, POOL_W4="2", POOL_W2="1")
    fake = FakeSlurm(
        {}, user_q="11|wk-w4-a|PENDING\n12|wk-w2-b|RUNNING\n13|wk-test-x|PENDING\n"
    )
    assert keeper.top_up(board, fake) == ["W4", "W2"]  # one per shape per tick
    # squeue lost job 14 (blip) but sacct still lists it pending: no extra submit
    fake2 = FakeSlurm(
        {},
        user_q="11|wk-w4-a|PENDING\n",
        sacct="14|wk-w4-c|PENDING\n15|wk-w2-d|PENDING\n",
    )
    assert keeper.top_up(board, fake2) == []
    fake3 = FakeSlurm({})
    fake3.fail_squeue = True
    assert keeper.top_up(board, fake3) == []
    write_config(board)  # pools 0 -> no Slurm calls at all
    fake4 = FakeSlurm({})
    assert keeper.top_up(board, fake4) == [] and fake4.calls == []


def test_board_file(board: Board) -> None:
    add_task(board, id="eval-8b", cmd="true", shape="W1", priority=3)
    (board.root / "tasks" / "broken.json").write_text("{")
    board.event("hello", job="1")
    fake = FakeSlurm({}, user_q="21|wk-w2-x|PENDING||170000|1-00:00:00|(Priority)\n")
    keeper.write_board(board, fake)
    txt = (board.root / "BOARD.txt").read_text()
    assert "wk-w2-x" in txt and "eval-8b" in txt and "ready" in txt
    assert "INVALID broken.json" in txt and "hello" in txt


def test_tick_serves_all_boards(board: Board, monkeypatch: pytest.MonkeyPatch) -> None:
    launched: list[str] = []

    def fake_launch(argv: list[str], log: Path, rc: Path, env: dict[str, str]) -> int:
        launched.append(env["BOARD"])
        return 1

    monkeypatch.setattr(keeper, "launch_detached", fake_launch)
    test_b = Board(board.repo / "runs" / "queue-test-w4", board.repo)
    req(board, "31")
    req(test_b, "32")
    (board.repo / "runs" / "queue-junk").mkdir()  # no tasks/: not a board
    keeper.tick(board.repo, FakeSlurm({"31": "RUNNING", "32": "RUNNING"}))
    assert sorted(launched) == sorted([str(board.root), str(test_b.root)])
