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


class ArmSlurm(FakeSlurm):
    """squeue -o %i|%j|%T|%y|%L answers from self.rows; scontrol calls recorded."""

    def __init__(self, rows: list[str]) -> None:
        super().__init__({})
        self.rows = rows
        self.updates: list[str] = []

    def __call__(self, argv: list[str], timeout: float) -> tuple[int, str]:
        self.calls.append(argv)
        if argv[0] == "squeue":
            return (1, "") if self.fail_squeue else (0, "\n".join(self.rows) + "\n")
        if argv[0] == "scontrol" and argv[1] == "update":
            job = argv[2].split("=")[1]
            self.updates.append(job)
            self.rows = [
                "|".join([*r.split("|")[:3], "0", r.split("|")[4]])
                if r.startswith(job + "|")
                else r
                for r in self.rows
            ]
            return 0, ""
        return 1, ""


def _lock(b: Board, tid: str, job: str) -> None:
    assert b.acquire(tid, {"job": job, "node": "stud-3", "end": 0}, 900)


def test_left_s() -> None:
    assert keeper.left_s("1-02:03:04") == 93784
    assert keeper.left_s("23:50:00") == 85800
    assert keeper.left_s("45:00") == 2700
    assert keeper.left_s("UNLIMITED") is None


def test_arm_continuity_after_confirm(board: Board) -> None:
    write_config(board, ARM_ENABLE="1", ARM_CONTINUE="sft", ARM_LEAD_MIN="180")
    add_task(board, id="sft", shape="W2", cmd="true")
    _lock(board, "sft", "100")
    rows = [
        "100|wk-w2-a|RUNNING|0|2:00:00",
        "102|wk-w2-c|PENDING|150000|23:50:00",
        "101|wk-w2-b|PENDING|150000|23:50:00",
        "103|wk-w4-a|PENDING|150000|23:50:00",
    ]
    fake = ArmSlurm(rows)
    now = time.time()
    assert keeper.arm_jobs(board, fake, now) == []  # rule must hold ARM_CONFIRM_S
    assert keeper.arm_jobs(board, fake, now + 130) == ["101"]  # oldest parked W2
    assert keeper.arm_jobs(board, fake, now + 200) == []  # 101 armed: covered
    assert fake.updates == ["101"]
    assert "armed 101" in (board.root / "events.log").read_text()
    assert not (board.root / "W4_WAITING").exists()


def test_arm_skips_when_covered_disabled_or_blip(board: Board) -> None:
    write_config(board, ARM_ENABLE="1", ARM_CONTINUE="sft")
    add_task(board, id="sft", shape="W2", cmd="true")
    _lock(board, "sft", "100")
    covered = ArmSlurm(
        [
            "100|wk-w2-a|RUNNING|0|1:00:00",
            "104|wk-w2-d|RUNNING|0|20:00:00",  # outlives 100: takes over
            "101|wk-w2-b|PENDING|150000|23:50:00",
        ]
    )
    now = time.time()
    for dt in (0, 300):
        assert keeper.arm_jobs(board, covered, now + dt) == []
    blip = ArmSlurm([])
    assert keeper.arm_jobs(board, blip, now + 600) == []
    blip.fail_squeue = True
    assert keeper.arm_jobs(board, blip, now + 900) == []
    write_config(board, ARM_ENABLE="0", ARM_CONTINUE="sft")
    (board.root / "W4_WAITING").touch()
    off = ArmSlurm(["100|wk-w2-a|RUNNING|0|1:00:00"])
    assert keeper.arm_jobs(board, off, now) == [] and off.calls == []
    assert not (board.root / "W4_WAITING").exists()


def test_arm_w4_on_train_done_sets_flag(board: Board) -> None:
    write_config(board, ARM_ENABLE="1", ARM_W4_WHEN="out/TRAIN_DONE")
    add_task(board, id="grpo", shape="W4", requires=["out/FINAL_MODEL"], cmd="true")
    rows = [
        "201|wk-w4-a|PENDING|150000|23:50:00",
        "202|wk-w4-b|PENDING|150000|23:50:00",
    ]
    fake = ArmSlurm(rows)
    now = time.time()
    assert keeper.arm_jobs(board, fake, now) == []  # no TRAIN_DONE yet
    (board.repo / "out" / "TRAIN_DONE").touch()
    keeper.arm_jobs(board, fake, now + 10)
    assert keeper.arm_jobs(board, fake, now + 200) == ["201"]
    assert (board.root / "W4_WAITING").exists()  # idle lanes elsewhere release
    assert keeper.arm_jobs(board, fake, now + 400) == []  # one armed is enough


def test_arm_w1_for_ready_final_evals(board: Board) -> None:
    write_config(board, ARM_ENABLE="1", ARM_W1_MAX="1", ARM_READY_S="600")
    add_task(board, id="final-a", shape="W1", priority=66, cmd="true")
    add_task(board, id="low", shape="W1", priority=52, cmd="true")
    fake = ArmSlurm(
        ["301|wk-w1-a|PENDING|150000|12:00:00", "302|wk-w1-b|PENDING|150000|12:00:00"]
    )
    now = time.time()
    assert keeper.arm_jobs(board, fake, now) == []
    assert keeper.arm_jobs(board, fake, now + 300) == []  # ARM_READY_S not reached
    assert keeper.arm_jobs(board, fake, now + 700) == ["301"]
    assert keeper.arm_jobs(board, fake, now + 1500) == []  # ARM_W1_MAX=1
    # only the low-priority task ready: never arms
    (board.root / "tasks" / "final-a.json").unlink()
    fake2 = ArmSlurm(["303|wk-w1-c|PENDING|150000|12:00:00"])
    (board.root / ".arm-intent.json").unlink()
    for dt in (0, 700, 1400):
        assert keeper.arm_jobs(board, fake2, now + dt) == []


def _sft_run(board: Board) -> Path:
    """An SFT run with epoch-3 and final exports (READY), no tracking results."""
    run = board.repo / "runs/sft/r"
    for step in (120, 200):
        d = run / "evals" / f"step-{step}"
        d.mkdir(parents=True)
        (d / "READY").touch()
    (run / "evals/epoch-3").write_text("120\n")
    return run


def test_final_fallback_after_deadline(board: Board) -> None:
    """User 12-30: no FINAL_MODEL `minutes` after TRAIN_DONE -> select_final
    --fallback writes the final step (epoch 5); never before, never twice."""
    write_config(board, FINAL_FALLBACK="runs/sft/r:track:60")
    add_task(
        board, id="track", shape="W2", requires=["runs/sft/r/TRAIN_DONE"], cmd="true"
    )
    run = _sft_run(board)
    now = time.time()
    assert keeper.final_fallback(board, now) == []  # no TRAIN_DONE
    (run / "TRAIN_DONE").touch()
    assert keeper.final_fallback(board, now + 30 * 60) == []  # before the deadline
    assert keeper.final_fallback(board, now + 61 * 60) == ["runs/sft/r"]
    assert (run / "FINAL_MODEL").read_text() == "runs/sft/r/evals/step-200\n"
    rep = json.loads((run / "FINAL_MODEL.json").read_text())
    assert rep["fallback"] == "incomplete tracking" and "keeper" in rep["reason"]
    ev = "\n".join(board.tail_events(10))
    assert "keeper: FINAL_MODEL fallback for runs/sft/r (no FINAL_MODEL 61 min" in ev
    assert keeper.final_fallback(board, now + 120 * 60) == []  # already there


def test_final_fallback_when_task_cancelled_or_parked(board: Board) -> None:
    write_config(board, FINAL_FALLBACK="runs/sft/r:track:600")
    add_task(
        board, id="track", shape="W2", requires=["runs/sft/r/TRAIN_DONE"], cmd="true"
    )
    run = _sft_run(board)
    (run / "TRAIN_DONE").touch()
    now = time.time()
    assert keeper.final_fallback(board, now) == []  # task ready, deadline far
    st = board.state("track")
    st.status = "parked"
    board.save_state("track", st)
    assert keeper.final_fallback(board, now + 1) == ["runs/sft/r"]
    assert "(track parked)" in "\n".join(board.tail_events(5))


def test_final_fallback_retries_every_30_min_without_exports(board: Board) -> None:
    write_config(board, FINAL_FALLBACK="runs/sft/r:track:0")
    run = board.repo / "runs/sft/r"
    run.mkdir(parents=True)
    (run / "TRAIN_DONE").touch()  # no exports, task not on the board
    now = time.time()
    assert keeper.final_fallback(board, now) == []
    assert "rc=2" in "\n".join(board.tail_events(5))
    n = len(board.tail_events(50))
    assert keeper.final_fallback(board, now + 60) == []
    assert len(board.tail_events(50)) == n  # no event spam
    _sft_run(board)
    assert keeper.final_fallback(board, now + 1900) == ["runs/sft/r"]
