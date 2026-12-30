"""Real worker processes on a temp board with fake tasks and fake GPUs.

Covers: parallel W1 on a W2 lane, fail -> retry -> park while other tasks run,
live fix + release during the grace wait, deadline USR1 / SIGTERM escalation,
cancel, cooldown, lock contention, stale locks, W4 task on two "nodes" and the
W4 -> 2 x W2 split through the real keeper with a fake srun.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from mas_deepr_eden.queue import cli, keeper
from mas_deepr_eden.queue.board import Board
from tests.queue.conftest import SRC_ROOT, add_task, write_config

WORKER = SRC_ROOT / "src" / "mas_deepr_eden" / "queue" / "worker.py"
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="posix signals")


def worker_env(
    b: Board,
    job: str,
    *,
    gpus: str = "0,1",
    end_in: float = 7200,
    nodes: int = 1,
    nodelist: str = "n-0",
    role: str = "main",
) -> dict[str, str]:
    return {
        "PATH": os.environ["PATH"],
        "HOME": str(b.repo.parent),
        "USER": os.environ.get("USER", "t"),
        "SLURM_JOB_ID": job,
        "SLURM_JOB_END_TIME": str(int(time.time() + end_in)),
        "SLURM_JOB_NUM_NODES": str(nodes),
        "SLURM_JOB_NODELIST": nodelist,
        "SLURM_CPUS_ON_NODE": "2",
        "SLURM_MEM_PER_NODE": "1024",
        "FAKE_GPUS": gpus,
        "BOARD": str(b.root),
        "REPO": str(b.repo),
        "WLOCAL": str(b.repo.parent / "wl" / f"{job}-{role}"),
        "WK_NO_FETCH": "1",
        "WK_CODE": str(SRC_ROOT),
    }


def start(b: Board, job: str, **kw: object) -> subprocess.Popen[bytes]:
    env = worker_env(b, job, **kw)  # type: ignore[arg-type]
    log = open(b.repo.parent / f"worker-{job}.log", "ab")  # noqa: SIM115
    return subprocess.Popen(
        [sys.executable, "-I", str(WORKER), "main", "--code", str(SRC_ROOT)],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )


def wait(p: subprocess.Popen[bytes], b: Board, timeout: float = 90) -> None:
    try:
        p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        logs = "\n".join(
            x.read_text()[-3000:] for x in b.repo.parent.glob("worker-*.log")
        )
        pytest.fail(f"worker did not exit\n{logs}")


def until(cond, timeout: float = 60) -> None:  # type: ignore[no-untyped-def]
    t_end = time.time() + timeout
    while time.time() < t_end:
        if cond():
            return
        time.sleep(0.2)
    pytest.fail("condition not met")


def status(b: Board, tid: str) -> str:
    return b.status_of(b.load_tasks()[0][tid])[0]


def test_parallel_w1_then_w2(board: Board) -> None:
    o = board.repo / "out"
    for tid, prio in (("a", 10), ("b", 9)):
        add_task(
            board,
            id=tid,
            priority=prio,
            cmd=f"echo $CUDA_VISIBLE_DEVICES > {o}/{tid}; sleep 2; touch {o}/{tid}.end",
        )
    add_task(
        board,
        id="c",
        shape="W2",
        priority=5,
        cmd=f"test -f {o}/a.end && test -f {o}/b.end && "
        f"echo $CUDA_VISIBLE_DEVICES > {o}/c",
    )
    p = start(board, "101")
    wait(p, board)
    ga, gb = (o / "a").read_text().strip(), (o / "b").read_text().strip()
    assert {ga, gb} == {"0", "1"}
    assert sorted((o / "c").read_text().strip().split(",")) == ["0", "1"]
    assert all(status(board, x) == "done" for x in "abc")
    assert any("idle" in e and "lane exits" in e for e in board.tail_events(5))


def test_fail_retry_park_others_continue(board: Board) -> None:
    o = board.repo / "out"
    add_task(board, id="bad", priority=10, retries=1, cmd="echo trying; exit 3")
    add_task(board, id="good", priority=1, cmd=f"sleep 1; touch {o}/good")
    p = start(board, "102")
    wait(p, board)
    assert status(board, "bad") == "parked" and board.state("bad").attempts == 2
    txt = (board.root / "failed" / "bad.txt").read_text()
    assert "rc=3" in txt and "trying" in txt
    assert status(board, "good") == "done" and (o / "good").exists()


def test_live_fix_release_in_grace(board: Board) -> None:
    write_config(board, GRACE_MIN="1", IDLE_EXIT_MIN="0.05")
    o = board.repo / "out"
    add_task(
        board, id="fix", retries=0, cmd=f"test -f {o}/fixed || exit 1; touch {o}/fix-ok"
    )
    p = start(board, "103")
    until(lambda: board.state("fix").status == "parked")
    time.sleep(3)
    assert p.poll() is None  # parked task -> long grace wait, not exit
    (o / "fixed").touch()
    assert cli.main(["--board", str(board.root), "release", "fix"]) == 0
    wait(p, board)
    assert (o / "fix-ok").exists() and status(board, "fix") == "done"


def test_deadline_usr1_then_term(board: Board) -> None:
    write_config(
        board,
        STOP_MARGIN_S="12",
        TERM_BEFORE_END_S="7",
        KILL_BEFORE_END_S="3",
        STOP_GRACE_S="2",
    )
    o = board.repo / "out"
    add_task(
        board,
        id="ckpt",
        priority=2,
        done_marker="out/never",
        cmd=f"trap 'echo saved > {o}/ckpt; exit 0' USR1; "
        "while true; do sleep 0.2; done",
    )
    add_task(
        board,
        id="deaf",
        priority=1,
        done_marker="out/never",
        cmd="trap '' USR1; sleep 100",
    )
    t0 = time.time()
    p = start(board, "104", end_in=20)
    wait(p, board, timeout=40)
    assert time.time() - t0 < 20  # exits before the job's end
    assert (o / "ckpt").read_text().strip() == "saved"
    for tid in ("ckpt", "deaf"):
        st = board.state(tid)
        assert st.attempts == 0 and st.history[-1]["outcome"] == "interrupted", st
    ev = "\n".join(board.tail_events(30))
    assert "stop deaf (deadline): USR1" in ev and "stop deaf: SIGTERM" in ev


def test_cancel_running_and_cooldown(board: Board) -> None:
    o = board.repo / "out"
    add_task(board, id="long", cmd="sleep 60")
    add_task(board, id="once", done_marker="out/never", cmd=f"echo run >> {o}/runs")
    p = start(board, "105")
    until(lambda: status(board, "long") == "running")
    assert cli.main(["--board", str(board.root), "cancel", "long"]) == 0
    wait(p, board)
    assert status(board, "long") == "cancelled"
    assert board.state("long").history[-1]["outcome"] == "cancelled"
    assert (o / "runs").read_text().count("run") == 1  # exit 0, no marker: cooldown
    assert status(board, "once") == "cooldown"


def test_two_workers_one_task(board: Board) -> None:
    o = board.repo / "out"
    add_task(board, id="solo", cmd=f"echo x >> {o}/count; sleep 3")
    ps = [start(board, j) for j in ("201", "202")]
    for p in ps:
        wait(p, board)
    assert (o / "count").read_text().count("x") == 1
    assert status(board, "solo") == "done"


def test_stale_lock_taken_over(board: Board) -> None:
    o = board.repo / "out"
    add_task(board, id="stuck", cmd=f"touch {o}/ran")
    assert board.acquire("stuck", {"job": "dead"}, 5)
    old = time.time() - 3600
    d = board.lock_dir("stuck")
    for f in (d / "heartbeat", d / "owner.json", d):
        os.utime(f, (old, old))
    p = start(board, "106")
    wait(p, board)
    assert (o / "ran").exists() and status(board, "stuck") == "done"


def fake_slurm_bin(tmp: Path) -> Path:
    """srun: the command once per node (SLURM_NODEID), in parallel; squeue: RUNNING."""
    bin_ = tmp / "fakebin"
    bin_.mkdir()
    (bin_ / "squeue").write_text("#!/bin/bash\necho RUNNING\n")
    (bin_ / "sacct").write_text("#!/bin/bash\nexit 0\n")
    (bin_ / "srun").write_text(r"""#!/bin/bash
n=1; nodes=; job=
while [ $# -gt 0 ]; do
  case "$1" in
    -N*) n=${1#-N} ;; -w) shift; nodes=$1 ;; --jobid=*) job=${1#--jobid=} ;;
    bash) break ;;
  esac; shift
done
pids=
for i in $(seq 0 $((n - 1))); do
  SLURM_NODEID=$i SLURM_PROCID=$i SLURM_JOB_ID=$job WLOCAL=$FAKE_WL/$job-n$i "$@" &
  pids="$pids $!"
done
rc=0; for p in $pids; do wait $p || rc=$?; done; exit $rc
""")
    for f in bin_.iterdir():
        f.chmod(0o755)
    return bin_


@pytest.fixture
def keeper_env(board: Board, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    wdir = board.repo / "jobs" / "worker"
    wdir.mkdir(parents=True)
    (wdir / "worker.sh").write_text((SRC_ROOT / "jobs/worker/worker.sh").read_text())
    bin_ = fake_slurm_bin(tmp_path)
    env = worker_env(board, "301", nodes=2, nodelist="n-[0-1]")
    env["PATH"] = f"{bin_}:{os.path.dirname(sys.executable)}:{env['PATH']}"
    env["FAKE_WL"] = str(tmp_path / "wl")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    stop = threading.Event()

    def loop() -> None:
        while not stop.is_set():
            keeper.process_launches(board)
            time.sleep(0.3)

    th = threading.Thread(target=loop, daemon=True)
    th.start()
    yield env
    stop.set()
    th.join(5)


def test_w4_task_then_split(board: Board, keeper_env: dict[str, str]) -> None:
    o = board.repo / "out"
    add_task(
        board,
        id="big",
        shape="W4",
        priority=10,
        cmd='echo "$TASK_NODE_RANK $TASK_NNODES $MASTER_ADDR $CUDA_VISIBLE_DEVICES"'
        f" > {o}/big.$TASK_NODE_RANK",
    )
    add_task(
        board,
        id="w2a",
        shape="W2",
        priority=5,
        cmd=f"touch {o}/w2a.started; basename $TASK_LOG > {o}/w2a.lane; sleep 6",
    )
    add_task(
        board,
        id="w2b",
        shape="W2",
        priority=5,
        requires=["out/w2a.started"],
        cmd=f"basename $TASK_LOG > {o}/w2b.lane; sleep 2",
    )
    log = open(board.repo.parent / "worker-301.log", "ab")  # noqa: SIM115
    p = subprocess.Popen(
        [sys.executable, "-I", str(WORKER), "main", "--code", str(SRC_ROOT)],
        env=keeper_env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    wait(p, board, timeout=120)
    r0 = (o / "big.0").read_text().split()
    r1 = (o / "big.1").read_text().split()
    assert r0[:2] == ["0", "2"] and r1[:2] == ["1", "2"] and r0[2] == r1[2]
    assert r0[3] == "0,1"
    assert status(board, "big") == "done"
    lanes = {(o / f"{x}.lane").read_text().split("-")[3] for x in ("w2a", "w2b")}
    assert lanes == {"l0", "l1"}  # w2b ran on the other lane while w2a's lane was busy
    assert status(board, "w2a") == "done" and status(board, "w2b") == "done"
    ev = "\n".join(board.tail_events(40))
    assert "keeper: launched" in ev and "multi big rank 1 rc=0" in ev


def test_w4_keeper_down_runs_lane0(board: Board, tmp_path: Path) -> None:
    write_config(board, LAUNCH_TIMEOUT_S="3")
    o = board.repo / "out"
    add_task(board, id="w2", shape="W2", cmd=f"touch {o}/w2")
    p = start(board, "302", nodes=2, nodelist="n-[0-1]")
    wait(p, board)
    assert (o / "w2").exists()
    ev = "\n".join(board.tail_events(20))
    assert "keeper did not start" in ev and "node 1 idle" in ev
    assert (
        json.loads((board.root / "run" / "302" / "lane0.json").read_text())["state"]
        == "exited"
    )


# backlog work: runs until the regular task is done, then completes itself
FILLER_CMD = (
    "trap 'echo y >> {o}/{id}.yielded; exit 75' USR1; "
    "echo start >> {o}/{id}.starts; "
    "while [ ! -f {o}/late.done ]; do sleep 0.2; done; touch {o}/{id}.done"
)


def test_filler_yields_to_regular_task(board: Board) -> None:
    """A W2 filler keeps the lane busy, then gives its GPUs to a regular task
    that becomes ready (no attempt used), and resumes after it."""
    o = board.repo / "out"
    add_task(
        board,
        id="fill",
        shape="W2",
        filler=True,
        priority=1,
        cooldown_min=0,
        done_marker="out/fill.done",
        cmd=FILLER_CMD.format(o=o, id="fill"),
    )
    add_task(
        board,
        id="late",
        shape="W2",
        priority=50,
        requires=["out/go"],
        done_marker="out/late.done",
        cmd=f"echo $CUDA_VISIBLE_DEVICES > {o}/late.gpus; touch {o}/late.done",
    )
    p = start(board, "301")
    until(lambda: status(board, "fill") == "running")
    time.sleep(1.5)  # several polls: nothing regular is ready, the filler stays
    assert not (o / "fill.yielded").exists()
    (o / "go").touch()
    wait(p, board)
    assert (o / "fill.yielded").read_text().count("y") == 1
    assert sorted((o / "late.gpus").read_text().strip().split(",")) == ["0", "1"]
    assert status(board, "late") == "done" and status(board, "fill") == "done"
    st = board.state("fill")
    assert st.attempts == 0, st  # yield is not a failure
    assert [h["outcome"] for h in st.history] == ["interrupted", "done"], st.history
    assert st.history[0]["reason"] == "yield"
    ev = "\n".join(board.tail_events(40))
    assert "stop fill (yield to late): USR1" in ev


def test_eval_yields_to_standby_task_only_with_yield_kinds(board: Board) -> None:
    """YIELD_KINDS: a running regular eval task (W2) gives its GPUs to a ready
    higher-priority STANDBY task (SFT continuing), no attempt used, and resumes
    after it; a ready non-standby task of higher priority does not stop it."""
    write_config(board, STANDBY_TASKS="late", YIELD_KINDS="eval")
    o = board.repo / "out"
    add_task(
        board,
        id="ev",
        shape="W2",
        kind="eval",
        priority=50,
        cooldown_min=0,
        done_marker="out/ev.done",
        cmd=FILLER_CMD.format(o=o, id="ev"),
    )
    add_task(
        board,
        id="other",
        shape="W2",
        priority=90,
        requires=["out/go_other"],
        cmd=f"touch {o}/other.ran",
    )
    add_task(
        board,
        id="late",
        shape="W2",
        priority=86,
        requires=["out/go"],
        done_marker="out/late.done",
        cmd=f"echo $CUDA_VISIBLE_DEVICES > {o}/late.gpus; touch {o}/late.done",
    )
    p = start(board, "311")
    until(lambda: status(board, "ev") == "running")
    (o / "go_other").touch()
    time.sleep(2)  # several polls: "other" is not a standby task, ev keeps going
    assert not (o / "ev.yielded").exists() and not (o / "other.ran").exists()
    (o / "go").touch()
    wait(p, board)
    assert (o / "ev.yielded").read_text().count("y") == 1
    assert sorted((o / "late.gpus").read_text().strip().split(",")) == ["0", "1"]
    assert status(board, "ev") == "done" and status(board, "late") == "done"
    st = board.state("ev")
    assert st.attempts == 0 and st.history[0]["reason"] == "yield", st.history
    assert "stop ev (yield to late): USR1" in "\n".join(board.tail_events(60))


def test_only_needed_fillers_yield(board: Board) -> None:
    """Two W1 fillers on a W2 lane, a regular W1 task arrives: one yields."""
    o = board.repo / "out"
    for tid in ("f1", "f2"):
        add_task(
            board,
            id=tid,
            filler=True,
            priority=1,
            cooldown_min=0,
            done_marker=f"out/{tid}.done",
            cmd=FILLER_CMD.format(o=o, id=tid),
        )
    add_task(
        board,
        id="late",
        priority=50,
        requires=["out/go"],
        done_marker="out/late.done",
        cmd=f"sleep 1; touch {o}/late.done",
    )
    p = start(board, "302")
    until(lambda: status(board, "f1") == "running" and status(board, "f2") == "running")
    (o / "go").touch()
    wait(p, board)
    yielded = [t for t in ("f1", "f2") if (o / f"{t}.yielded").exists()]
    assert len(yielded) == 1, yielded
    assert all(status(board, x) == "done" for x in ("f1", "f2", "late"))
    assert all(board.state(x).attempts == 0 for x in ("f1", "f2"))


# a W2 task that resumes after a yield and completes once the W4 task ran
W4_WAITER_CMD = (
    "trap 'echo y >> {o}/{id}.yielded; exit 75' USR1; "
    "echo start >> {o}/{id}.starts; basename $TASK_LOG >> {o}/{id}.lanes; "
    "while [ ! -f {o}/big.1 ]; do sleep 0.2; done; touch {o}/{id}.done"
)


def _w4_worker(board: Board, env: dict[str, str]) -> subprocess.Popen[bytes]:
    log = open(board.repo.parent / "worker-301.log", "ab")  # noqa: SIM115
    return subprocess.Popen(
        [sys.executable, "-I", str(WORKER), "main", "--code", str(SRC_ROOT)],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )


def _big(board: Board, o: Path, **kw: object) -> None:
    spec: dict[str, object] = {
        "id": "big",
        "shape": "W4",
        "cooldown_min": 0,
        "cmd": f'echo "$TASK_NODE_RANK $TASK_NNODES" > {o}/big.$TASK_NODE_RANK',
    }
    add_task(board, **{**spec, **kw})


def test_w4_merge_back_when_w4_task_becomes_ready(
    board: Board, keeper_env: dict[str, str]
) -> None:
    """Split lanes run a W2 filler and a lower-priority W2 task; the W4 task's
    prerequisite appears: both yield (no attempt used), the job runs the W4
    task on both nodes, splits again and both W2 tasks finish."""
    o = board.repo / "out"
    _big(board, o, priority=10, requires=["out/go"])
    add_task(
        board,
        id="fill",
        shape="W2",
        filler=True,
        priority=1,
        cooldown_min=0,
        done_marker="out/fill.done",
        cmd=W4_WAITER_CMD.format(o=o, id="fill"),
    )
    add_task(
        board,
        id="w2a",
        shape="W2",
        priority=5,
        cooldown_min=0,
        done_marker="out/w2a.done",
        cmd=W4_WAITER_CMD.format(o=o, id="w2a"),
    )
    p = _w4_worker(board, keeper_env)
    until(
        lambda: status(board, "fill") == "running" and status(board, "w2a") == "running"
    )
    time.sleep(2)  # several polls: big not ready, nothing yields
    assert not (o / "fill.yielded").exists() and not (o / "w2a.yielded").exists()
    (o / "go").touch()
    wait(p, board, timeout=150)
    assert (o / "big.0").read_text().split() == ["0", "2"]
    assert (o / "big.1").read_text().split() == ["1", "2"]
    for tid in ("fill", "w2a"):
        assert (o / f"{tid}.yielded").read_text().count("y") == 1, tid
        st = board.state(tid)
        assert st.attempts == 0, st  # a merge-back yield is not a failure
        assert [h["outcome"] for h in st.history] == ["interrupted", "done"]
        assert st.history[0]["reason"] == "yield"
    assert all(status(board, x) == "done" for x in ("big", "fill", "w2a"))
    ev = "\n".join(board.tail_events(80))
    assert "W4 task big ready: lanes stop 2 task(s), merge back" in ev
    assert "W4: lanes merged back, W4 again for big" in ev
    assert ev.count("W4: no W4 task ready, two W2 lanes") == 2  # split, merge, split


def test_w4_merge_waits_for_higher_priority_task(
    board: Board, keeper_env: dict[str, str]
) -> None:
    """A higher-priority W2 task is never stopped for a W4 task: the merge
    happens once it ended."""
    o = board.repo / "out"
    _big(board, o, priority=10, requires=["out/go"])
    add_task(
        board,
        id="hi",
        shape="W2",
        priority=50,
        cmd=f"trap 'echo y >> {o}/hi.yielded; exit 75' USR1; touch {o}/hi.started; "
        f"while [ ! -f {o}/hi.release ]; do sleep 0.2; done",
    )
    p = _w4_worker(board, keeper_env)
    until(lambda: status(board, "hi") == "running")
    (o / "go").touch()
    time.sleep(4)  # big ready, but hi (prio 50 > 10) keeps its lane
    assert status(board, "big") != "done" and not (o / "hi.yielded").exists()
    (o / "hi.release").touch()
    wait(p, board, timeout=150)
    assert status(board, "hi") == "done" and status(board, "big") == "done"
    assert board.state("hi").history[-1]["outcome"] == "done"
    ev = "\n".join(board.tail_events(80))
    assert "W4: lanes merged back, W4 again for big" in ev


def test_w4_parked_task_grace_then_fix_merges_back(
    board: Board, keeper_env: dict[str, str]
) -> None:
    """A W4 task fails and parks: the job splits, lane 0 waits GRACE_MIN (not
    IDLE_EXIT_MIN) for a fix; release -> merge back -> the task runs."""
    write_config(board, GRACE_MIN="1.5", IDLE_EXIT_MIN="0.05")
    o = board.repo / "out"
    _big(
        board,
        o,
        priority=10,
        retries=0,
        cmd=f"test -f {o}/fixed || exit 1; "
        f'echo "$TASK_NODE_RANK $TASK_NNODES" > {o}/big.$TASK_NODE_RANK',
    )
    p = _w4_worker(board, keeper_env)
    until(lambda: status(board, "big") == "parked", timeout=90)
    time.sleep(6)  # well past IDLE_EXIT_MIN: lane 0 must still wait
    assert p.poll() is None
    (o / "fixed").touch()
    assert cli.main(["--board", str(board.root), "release", "big"]) == 0
    wait(p, board, timeout=150)
    assert status(board, "big") == "done"
    assert (o / "big.1").read_text().split() == ["1", "2"]
    ev = "\n".join(board.tail_events(80))
    assert "W4 task big ready: lanes stop 0 task(s), merge back" in ev


def test_idle_hold_while_prerequisite_missing(board: Board) -> None:
    """IDLE_HOLD_MIN: an idle lane stays while a regular task waits on a missing
    prerequisite, runs it once the file appears, then exits (nothing pending)."""
    write_config(board, IDLE_EXIT_MIN="0.05", IDLE_HOLD_MIN="2")
    o = board.repo / "out"
    add_task(board, id="later", requires=["out/export.done"], cmd=f"touch {o}/ran")
    add_task(board, id="far", requires=["out/final.model"], cmd="true")  # no producer
    # the producer runs elsewhere (a W4-only task here = another job's lock)
    add_task(board, id="gen", shape="W4", done_marker="out/export.done", cmd="true")
    assert board.acquire("gen", {"job": "399", "node": "x", "end": 0}, 900)
    p = start(board, "401")
    time.sleep(8)  # well past IDLE_EXIT_MIN (3 s): held for the blocked task
    assert p.poll() is None
    (o / "export.done").touch()
    wait(p, board, timeout=60)
    assert (o / "ran").exists() and status(board, "later") == "done"


def test_idle_hold_ignores_other_shapes_and_fillers(board: Board) -> None:
    """Only regular tasks this lane could run count: a blocked W4 task (W2 job)
    or a blocked filler does not hold the lane; neither does a task blocked on
    a file no running/ready task produces."""
    write_config(board, IDLE_EXIT_MIN="0.05", IDLE_HOLD_MIN="-1")
    add_task(board, id="big", shape="W4", requires=["out/never"], cmd="true")
    add_task(board, id="fill", filler=True, requires=["out/never"], cmd="true")
    add_task(board, id="far", requires=["out/final.model"], cmd="true")
    t0 = time.time()
    p = start(board, "402")
    wait(p, board, timeout=40)
    assert time.time() - t0 < 30


def test_standby_lane_takes_over_at_the_other_jobs_deadline(board: Board) -> None:
    """STANDBY_TASKS: job B (nothing to run) stays while the SFT-like task runs
    in job A, which ends first; at A's deadline the task stops (75) and B
    continues it in the same allocation, then exits."""
    write_config(
        board,
        IDLE_EXIT_MIN="0.05",
        STANDBY_TASKS="sft",
        STANDBY_MARGIN_S="30",
        STOP_MARGIN_S="6",
        TERM_BEFORE_END_S="3",
        KILL_BEFORE_END_S="1",
        REAP_S="2",
    )
    o = board.repo / "out"
    add_task(
        board,
        id="sft",
        shape="W2",
        cooldown_min=0,
        cmd=(
            f"if [ -f {o}/first ]; then touch {o}/ran_b; "
            f"else touch {o}/first; trap 'exit 75' USR1; sleep 300 & wait; fi"
        ),
    )
    a = start(board, "601", end_in=25)
    until(lambda: (o / "first").exists(), timeout=30)
    t0 = time.time()
    b = start(board, "602", end_in=7200)
    time.sleep(8)  # past IDLE_EXIT_MIN (3 s): B holds as standby
    assert b.poll() is None and not (o / "ran_b").exists()
    wait(b, board, timeout=90)
    wait(a, board, timeout=60)
    assert (o / "ran_b").exists() and status(board, "sft") == "done"
    assert time.time() - t0 > 10


def test_w4_waiting_flag_releases_held_lanes(board: Board) -> None:
    """An armed W4 job of ours is pending (keeper flag W4_WAITING): a W2 lane
    held by IDLE_HOLD_MIN=-1 for a blocked task exits instead."""
    write_config(board, IDLE_EXIT_MIN="0.05", IDLE_HOLD_MIN="-1")
    add_task(board, id="later", shape="W2", requires=["out/never"], cmd="true")
    (board.root / "W4_WAITING").touch()
    t0 = time.time()
    p = start(board, "603")
    wait(p, board, timeout=40)
    assert time.time() - t0 < 30


EV_WHEN_CMD = (
    "if [ -f {o}/big.1 ]; then echo after; else echo before; fi > {o}/{id}.when"
)


def test_w4_reserved_for_grpo_lanes_run_only_allowed(
    board: Board, keeper_env: dict[str, str]
) -> None:
    """W4_ONLY_FOR (user 12-30): while the W4 task is unfinished, the split
    lanes start only W4_LANE_ALLOW tasks (the prerequisite), never other ready
    work; once the W4 task is done, the lanes take any task."""
    write_config(
        board,
        W4_ONLY_FOR="big",
        W4_LANE_ALLOW="pre",
        IDLE_EXIT_MIN="0.05",
        GRACE_MIN="0.1",
    )
    o = board.repo / "out"
    _big(board, o, priority=10, requires=["out/go"])
    add_task(board, id="pre", shape="W2", priority=20, cmd=f"sleep 3; touch {o}/go")
    add_task(
        board, id="ev", shape="W2", priority=5, cmd=EV_WHEN_CMD.format(o=o, id="ev")
    )
    add_task(
        board, id="ev1", shape="W1", priority=4, cmd=EV_WHEN_CMD.format(o=o, id="ev1")
    )
    p = _w4_worker(board, keeper_env)
    wait(p, board, timeout=150)
    assert all(status(board, x) == "done" for x in ("pre", "big", "ev", "ev1"))
    assert (o / "ev.when").read_text().strip() == "after"
    assert (o / "ev1.when").read_text().strip() == "after"
    ev = "\n".join(board.tail_events(120))
    assert "W4 reserved for GRPO: lanes start only pre" in ev
    assert "W4 reserve off" in ev


def test_w4_reserved_lanes_hold_while_w4_task_waits(
    board: Board, keeper_env: dict[str, str]
) -> None:
    """Reserved and nothing allowed to run: the lanes hold (GRACE_MIN, not
    IDLE_EXIT_MIN) and do not start other work until the W4 task can run."""
    write_config(board, W4_ONLY_FOR="big", IDLE_EXIT_MIN="0.05", GRACE_MIN="1.5")
    o = board.repo / "out"
    _big(board, o, priority=10, requires=["out/go"])
    add_task(
        board, id="ev", shape="W2", priority=5, cmd=EV_WHEN_CMD.format(o=o, id="ev")
    )
    p = _w4_worker(board, keeper_env)
    time.sleep(8)  # well past IDLE_EXIT_MIN (3 s)
    assert p.poll() is None and status(board, "ev") == "ready"
    (o / "go").touch()
    wait(p, board, timeout=150)
    assert status(board, "big") == "done" and status(board, "ev") == "done"
    assert (o / "ev.when").read_text().strip() == "after"


def test_w4_reserve_off_while_w4_task_parked_then_merge_back(
    board: Board, keeper_env: dict[str, str]
) -> None:
    """The W4 task fails and parks (fix pending): the lanes run other work so
    the job stays alive; the released task merges back over lower priority."""
    write_config(board, W4_ONLY_FOR="big", IDLE_EXIT_MIN="0.05", GRACE_MIN="1.5")
    o = board.repo / "out"
    _big(
        board,
        o,
        priority=10,
        retries=0,
        cmd=f"test -f {o}/fixed || exit 1; "
        f'echo "$TASK_NODE_RANK $TASK_NNODES" > {o}/big.$TASK_NODE_RANK',
    )
    add_task(
        board,
        id="w2a",
        shape="W2",
        priority=5,
        cooldown_min=0,
        done_marker="out/w2a.done",
        cmd=W4_WAITER_CMD.format(o=o, id="w2a"),
    )
    p = _w4_worker(board, keeper_env)
    until(lambda: status(board, "big") == "parked", timeout=90)
    until(lambda: status(board, "w2a") == "running", timeout=60)
    (o / "fixed").touch()
    assert cli.main(["--board", str(board.root), "release", "big"]) == 0
    wait(p, board, timeout=150)
    assert status(board, "big") == "done" and status(board, "w2a") == "done"
    assert (o / "w2a.yielded").read_text().count("y") == 1
    ev = "\n".join(board.tail_events(120))
    assert "W4 reserve off" in ev
    assert "W4 task big ready: lanes stop 1 task(s), merge back" in ev
