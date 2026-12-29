"""Worker flaws found in the 2026-12-27 audit, one test each (in-process worker,
fake board, fake GPUs): leftovers of a task, home I/O errors, stop pacing, W4
fetch failures / exit codes / a dead peer rank."""

from __future__ import annotations

import errno
import json
import os
import signal
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

import mas_deepr_eden.queue.worker as W
from mas_deepr_eden.queue.board import Board, State, Task
from tests.queue.conftest import SRC_ROOT, add_task, write_config

IGNORE_TERM = (
    "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
)


@pytest.fixture
def make(
    board: Board, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[..., W.Worker]]:
    old = {s: signal.getsignal(s) for s in (signal.SIGUSR1, signal.SIGTERM)}
    for k, v in {
        "FAKE_GPUS": "0,1",
        "WK_NO_FETCH": "1",
        "WLOCAL": str(board.repo.parent / "wl"),
        "SLURM_JOB_ID": "77",
        "SLURM_JOB_END_TIME": str(int(time.time()) + 86400),
        "SLURM_JOB_NODELIST": "n-[1-2]",
        "SLURM_NODEID": "0",
    }.items():
        monkeypatch.setenv(k, v)

    def _make(role: str = "main", **cfg: str) -> W.Worker:
        write_config(board, **{"POLL_S": "0.2", "REAP_S": "1", **cfg})
        return W.Worker(board, SRC_ROOT, role, [])

    yield _make
    for s, h in old.items():
        signal.signal(s, h)


def gone(pid: int) -> bool:
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    os.kill(pid, signal.SIGKILL)
    return False


@pytest.mark.parametrize("own_session", [False, True])
def test_leftovers_are_killed(
    board: Board, make: Callable[..., W.Worker], own_session: bool
) -> None:
    if own_session and not Path("/proc/self/stat").exists():
        pytest.skip("strays outside the process group: Linux only")
    pid = board.repo / "out" / "pid"
    pre = "import os; os.setsid(); " if own_session else ""
    add_task(
        board,
        id="t",
        cmd=f"{sys.executable} -c '{pre}{IGNORE_TERM}' & echo $! > {pid}; sleep 1",
    )
    make().run_lane("W1", ["0"], allow_reexec=False)
    assert board.last_outcome("t") == "done"
    assert gone(int(pid.read_text()))


def test_home_errors_do_not_end_the_worker(
    board: Board, make: Callable[..., W.Worker], monkeypatch: pytest.MonkeyPatch
) -> None:
    add_task(board, id="t", cmd="touch $REPO/out/on; sleep 2; touch $REPO/out/t")
    w = make()
    on, done = board.repo / "out" / "on", board.repo / "out" / "t"
    failed = {"config": 0, "save_state": 0, "acquire": 0}

    def flaky(name: str, times: int) -> None:
        orig = getattr(board, name)

        def f(*a: object, **k: object) -> object:
            if failed[name] < times:
                failed[name] += 1
                raise OSError(errno.EDQUOT, "Disk quota exceeded")
            return orig(*a, **k)

        monkeypatch.setattr(board, name, f)

    for name in failed:
        flaky(name, 3)
    load, while_running = w.load, 0

    def load_flaky() -> dict[str, Task]:  # home down while the task runs
        nonlocal while_running
        if on.exists() and not done.exists() and while_running < 3:
            while_running += 1
            raise OSError(errno.EIO, "Input/output error")
        return load()

    monkeypatch.setattr(w, "load", load_flaky)
    w.run_lane("W1", ["0"], allow_reexec=False)
    assert failed == {"config": 3, "save_state": 3, "acquire": 3}
    assert while_running == 3 and done.exists()
    assert board.state("t").status == "done"
    assert len(board.state("t").history) == 1
    assert board.lock_info("t") is None


def test_state_read_error_is_not_an_open_task(
    board: Board, monkeypatch: pytest.MonkeyPatch
) -> None:
    board.save_state("t", State(status="done"))
    orig = Path.read_text

    def eio(self: Path, *a: object, **k: object) -> str:
        if self.parent.name == "state":
            raise OSError(errno.EIO, "Input/output error")
        return orig(self, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "read_text", eio)
    with pytest.raises(OSError, match="Input/output"):
        board.state("t")
    monkeypatch.setattr(Path, "read_text", orig)
    assert board.state("t").status == "done"
    assert board.state("never-ran").status == "open"


def test_no_busy_loop_while_stopping(
    board: Board, make: Callable[..., W.Worker], monkeypatch: pytest.MonkeyPatch
) -> None:
    add_task(board, id="t", cmd="trap '' USR1; for i in 1 2 3 4 5; do sleep 1; done")
    w = make(POLL_S="1")
    steps, orig, t0 = 0, board.config, time.time()

    def config() -> dict[str, str]:
        nonlocal steps
        steps += 1
        if time.time() - t0 > 2 and not w.stopping:
            w.stopping, w.stop_reason = True, "slurm-usr1"
        return orig()

    monkeypatch.setattr(board, "config", config)
    w.run_lane("W1", ["0"], allow_reexec=False)
    assert board.last_outcome("t") == "interrupted"
    assert steps < 40


def test_w4_fetch_failure_falls_back_to_lanes(
    board: Board, make: Callable[..., W.Worker], monkeypatch: pytest.MonkeyPatch
) -> None:
    add_task(board, id="w4", shape="W4", cmd="true")
    w = make()
    fetched: list[str] = []
    lanes: list[str] = []
    monkeypatch.setattr(w, "fetch", lambda rev: fetched.append(rev))
    monkeypatch.setattr(w, "wait_started", lambda req: False)
    monkeypatch.setattr(w, "run_lane", lambda kind, *a, **k: lanes.append(kind))
    w.run_w4(["0", "1"])
    assert len(fetched) == 1 and lanes == ["W2"]
    assert board.state("w4").not_before > time.time() + 300
    assert board.lock_info("w4") is None


@pytest.mark.parametrize(
    ("rcs", "outcome", "attempts"),
    [
        (["0", "0"], "done", 0),
        (["0", "-9"], "retry", 1),
        (["75", "1"], "retry", 1),
        (["75", "0"], "partial", 0),
    ],
)
def test_w4_exit_codes(
    board: Board,
    make: Callable[..., W.Worker],
    monkeypatch: pytest.MonkeyPatch,
    rcs: list[str],
    outcome: str,
    attempts: int,
) -> None:
    add_task(board, id="w4", shape="W4", cmd="true")
    # 20 = the history cap: the attempt number no longer changes after it
    board.save_state("w4", State(history=[{"outcome": "partial"}] * 20))
    w = make()
    dirs: list[Path] = []

    def started(req: Path) -> bool:
        dirs.append(Path(json.loads(req.read_text())["run_dir"]))
        assert not list(dirs[-1].iterdir())
        for i, rc in enumerate(rcs):
            (dirs[-1] / f"rc.{i}").write_text(rc + "\n")
        return True

    monkeypatch.setattr(w, "wait_started", started)
    t = board.load_tasks()[0]["w4"]
    assert w.run_multi_task(t, ["n-1", "n-2"], ["0"])
    st = board.state("w4")
    assert (st.history[-1]["outcome"], st.attempts) == (outcome, attempts)
    w.run_multi_task(t, ["n-1", "n-2"], ["0"])
    assert dirs[0] != dirs[1]


def test_w4_rank_stops_after_its_peer_failed(
    board: Board, make: Callable[..., W.Worker]
) -> None:
    add_task(board, id="w4", shape="W4", cmd="sleep 60")
    rd = board.repo / "rd"
    rd.mkdir()
    (rd / "rc.1").write_text("1\n")
    t0 = time.time()
    make("multi", PEER_FAIL_GRACE_S="1").run_multi("w4", rd, "127.0.0.1", ["a", "b"])
    assert time.time() - t0 < 30
    assert int((rd / "rc.0").read_text()) == 143
    assert not (rd / "interrupted.0").exists()
