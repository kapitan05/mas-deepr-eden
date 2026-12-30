"""Eden worker: runs task-board tasks inside a Slurm allocation.

Started by jobs/worker/worker.sh (itself read when the frozen bootstrap
jobs/worker/worker.sbatch starts). Roles:
  main   batch step, node 0. W1/W2/CPU job: one lane with this node's GPUs.
         W4 job (2 nodes): runs ready W4 tasks on both nodes (each one via an
         srun the login-node keeper starts), else splits into two W2 lanes
         (lane 1 on node 1, also started by the keeper). Split lanes merge
         back as soon as a W4 task is ready (a fix released, a cooldown over,
         a prerequisite appeared) and nothing of higher priority runs: both
         lanes stop their tasks (USR1, reason "yield", no attempt used) and
         the job returns to W4; a parked W4 task keeps lane 0 in the long
         grace wait.
  lane   lane 1 of a split W4 job.
  multi  one node's part of a W4 task (keeper: srun -N2 --ntasks-per-node=1).
A lane never exits because a task failed or ended early: it takes the next
ready task; with nothing ready it waits GRACE_MIN while a parked task may get a
fix, IDLE_HOLD_MIN while a task for it waits on a cooldown or on a prerequisite
that a running/ready task produces (its done_marker)
(-1: until the job's end), else IDLE_EXIT_MIN, and while idle it re-execs
itself on newer worker code. Filler tasks (backlog work, e.g. extra data
generation) keep lanes busy when nothing regular is ready, and yield: a filler
gets USR1 (reason "yield", no attempt used) as soon as a ready regular task
needs its GPUs. Tasks get
USR1 (leader only) STOP_MARGIN_S before the job ends, then SIGTERM / SIGKILL
to their process group. GPUs are handed on only after every process of the ended
task is gone (its group, and strays found by their TASK_LOCAL). Home I/O errors
(Lustre hiccup, quota) never end a worker: the step is retried at the next poll.

Stdlib only (system python3 on the nodes).
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mas_deepr_eden.queue.board import (
    Board,
    LaneCtx,
    Task,
    expand_nodelist,
    fits,
    host,
    pick,
    write_json_atomic,
)

FINAL_REASONS = ("deadline", "slurm-usr1", "sigterm", "cancelled", "yield")


def _csv(v: str) -> list[str]:
    return [x.strip() for x in v.split(",") if x.strip()]


FETCH_TIMEOUT_S = 300  # no polling (heartbeat, stop) of other tasks meanwhile
FETCH_RETRY_S = 600
# /proc scan for leftovers of a task: argv = its process group, its TASK_LOCAL
LEFTOVERS_PY = """
import glob, os, sys
want = ("TASK_LOCAL=" + sys.argv[2]).encode()
for d in glob.glob("/proc/[0-9]*"):
    try:
        if os.stat(d).st_uid != os.getuid():
            continue
        state, _, pgrp = open(d + "/stat").read().rpartition(")")[2].split()[:3]
        if state in "ZX":
            continue
        if pgrp == sys.argv[1]:
            print(os.path.basename(d), flush=True)
        elif want in open(d + "/environ", "rb").read().split(bytes(1)):
            print(os.path.basename(d), flush=True)
    except (OSError, ValueError):
        pass
"""


def exit_code(rc: int) -> int:
    """Popen's -N (killed by signal N) as the shell's 128 + N."""
    return 128 - rc if rc < 0 else rc


def read_rc(p: Path) -> int:
    """A rank's exit code; missing (srun died) or torn = 1."""
    try:
        return exit_code(int(p.read_text().split()[0]))
    except (FileNotFoundError, ValueError, IndexError):
        return 1


def combined_rc(rcs: list[int]) -> int:
    """One code for the ranks of a W4 task: a real failure beats 75 ("not now",
    no attempt used) and 0; otherwise a failing rank would be retried forever."""
    bad = [rc for rc in rcs if rc not in (0, 75)]
    return max(bad or rcs)


def code_sha(code: Path) -> str:
    """Snapshot dirs are named code-<sha12> (worker.sh fetch); else 'home'."""
    m = re.fullmatch(r"code-([0-9a-f]{7,40})", code.name)
    return m.group(1) if m else code.name


def run_quiet(argv: list[str], timeout: float) -> tuple[int, str]:
    """Run a helper without ever blocking past timeout (a process stuck on a
    dead filesystem is left behind instead of waited for)."""
    try:
        p = subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
    except OSError as e:
        return 127, str(e)
    try:
        out, _ = p.communicate(timeout=timeout)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        p.kill()
        return 124, "timeout"


def node_ip(iface: str) -> tuple[str, bool]:
    """(IPv4, iface found). Cross-node traffic must use IPv4 on the cluster NIC."""
    rc, out = run_quiet(["ip", "-4", "-o", "addr", "show", "dev", iface], 10)
    m = re.search(r"inet (\d+\.\d+\.\d+\.\d+)/", out) if rc == 0 else None
    if m:
        return m.group(1), True
    import socket

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0], False
    except OSError:
        return "127.0.0.1", False
    finally:
        s.close()


def read_merge(closing: Path) -> str | None:
    """The W4 task a merge-back closing file names (None: plain closing)."""
    try:
        data = json.loads(closing.read_text())
    except (OSError, ValueError):
        return None
    return str(data["merge"]) if isinstance(data, dict) and data.get("merge") else None


@dataclass
class Run:
    task: Task
    proc: subprocess.Popen[bytes]
    gpus: list[str]
    token: str | None
    log: str
    tlocal: Path
    started: float = field(default_factory=time.time)
    rc: int | None = None  # set once it ended and its leftovers are gone
    usr1_at: float | None = None
    term_at: float | None = None
    kill_at: float | None = None
    reason: str = ""


@dataclass
class Lane:
    kind: str
    total: int
    free: list[str]
    allow_reexec: bool
    peer: int | None = None
    runs: list[Run] = field(default_factory=list)
    idle_since: float | None = None
    last_code_check: float = field(default_factory=time.time)
    w4: bool = False  # lane 0 of a split W4 job: may merge back for a W4 task
    merge_task: str | None = None  # the W4 task the lanes stop for


class Worker:
    def __init__(self, board: Board, code: Path, role: str, argv: list[str]) -> None:
        self.b = board
        self.cfg = board.config()
        self.code = code
        self.sha = code_sha(code)
        self.role = role
        self.argv = argv
        self.job = os.environ.get("SLURM_JOB_ID", "manual")
        self.node = host()
        end = os.environ.get("SLURM_JOB_END_TIME", "")
        self.end = float(end) if end.isdigit() else time.time() + 86400
        self.wlocal = Path(
            os.environ.get(
                "WLOCAL", f"/tmp/{os.environ.get('USER', 'u')}-wk-{self.job}"
            )
        )
        self.wlocal.mkdir(parents=True, exist_ok=True)
        self.ip, self.iface_ok = node_ip(self.cfg["NET_IFACE"])
        self.stopping = False
        self.stop_reason = ""
        self.lane_no = 0
        self.w4_job = role == "lane"  # lane 1 of a split W4 job; run_w4 sets lane 0
        self.reserved_note: str | None = None  # last W4-reserve event (no repeats)
        self.reported_errors: set[str] = set()
        signal.signal(signal.SIGUSR1, self._on_signal)
        signal.signal(signal.SIGTERM, self._on_signal)

    # -- helpers ---------------------------------------------------------------
    def f(self, key: str) -> float:
        return float(self.cfg[key])

    def _on_signal(self, signum: int, _frame: Any) -> None:
        self.stopping = True
        self.stop_reason = "sigterm" if signum == signal.SIGTERM else "slurm-usr1"

    def who(self) -> dict[str, Any]:
        return {"job": self.job, "node": self.node, "lane": self.lane_no}

    def event(self, msg: str) -> None:
        line = f"[worker {self.role} l{self.lane_no}] {msg}"
        print(time.strftime("%F %T"), line, flush=True)
        try:
            self.b.event(msg, **self.who())
        except OSError as e:
            print("cannot write event:", e, flush=True)

    def left(self) -> float:
        return self.end - time.time()

    def io_error(self, what: str, e: OSError) -> None:
        msg = f"{what}: home I/O error, retrying: {e}"
        if msg not in self.reported_errors:  # one event per kind of error
            self.reported_errors.add(msg)
            self.event(msg)

    def persist[T](self, what: str, fn: Callable[[], T]) -> T | None:
        """fn() (board I/O), retried for IO_RETRY_S while home gives errors; None
        when it kept failing."""
        t_end = time.time() + self.f("IO_RETRY_S")
        while True:
            try:
                return fn()
            except OSError as e:
                self.io_error(what, e)
                if time.time() >= t_end or self.left() < 60:
                    return None
                time.sleep(min(self.f("POLL_S"), 10.0))

    def sleep(self, s: float) -> None:
        if self.stopping:  # still pace the loops that wait for tasks to stop
            time.sleep(min(s, 2.0))
            return
        t_end = time.time() + s
        while not self.stopping and time.time() < t_end:
            time.sleep(min(1.0, max(0.0, t_end - time.time())))

    def tmp_free_gb(self) -> float:
        try:
            return shutil.disk_usage("/tmp").free / 1e9
        except OSError:
            return 0.0

    def detect_gpus(self) -> list[str]:
        fake = os.environ.get("FAKE_GPUS")
        if fake is not None:
            return [g for g in fake.split(",") if g]
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if cvd and cvd != "NoDevFiles":
            return [g for g in cvd.split(",") if g]
        n = os.environ.get("SLURM_GPUS_ON_NODE", "")
        return [str(i) for i in range(int(n))] if n.isdigit() else []

    def preflight(self, gpus: list[str]) -> None:
        probe = self.b.root / f".probe-{self.node}-{os.getpid()}"
        rc, out = run_quiet(
            ["bash", "-c", f'echo ok > "{probe}" && rm -f "{probe}"'], 120
        )
        if rc != 0:
            print(f"preflight: board on home not writable ({out.strip()}): exit")
            sys.exit(3)
        free = self.tmp_free_gb()
        if free < self.f("MIN_TMP_GB"):
            self.event(f"preflight warning: /tmp has {free:.0f} GB free")
        if gpus and os.environ.get("FAKE_GPUS") is None:
            rc, out = run_quiet(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.used,memory.total",
                    "--format=csv,noheader",
                ],
                90,
            )
            if rc != 0:
                self.event(f"preflight: nvidia-smi failed rc={rc}: exit")
                sys.exit(4)
            self.event("gpus: " + "; ".join(out.strip().splitlines()))
        iface = self.cfg["NET_IFACE"] + ("" if self.iface_ok else " MISSING")
        self.event(
            f"start code={self.sha} gpus={','.join(gpus) or '-'} tmp={free:.0f}GB "
            f"ip={self.ip} ({iface}) left={self.left() / 3600:.1f}h"
        )

    def fetch(self, rev: str) -> Path | None:
        """Code snapshot of rev (immutable per commit), via worker.sh fetch."""
        if os.environ.get("WK_NO_FETCH") == "1":
            return self.code
        sh = self.code / "jobs" / "worker" / "worker.sh"
        rc, out = run_quiet(["bash", str(sh), "fetch", rev], FETCH_TIMEOUT_S)
        lines = out.strip().splitlines()
        path = Path(lines[-1]) if rc == 0 and lines else None
        if path is None or not path.is_dir():
            self.event(f"code fetch of {rev} failed rc={rc}: {' | '.join(lines[-3:])}")
            return None
        return path

    def task_env(
        self,
        t: Task,
        gpus: list[str],
        code: Path,
        attempt: int,
        log: str,
        tlocal: Path,
    ) -> dict[str, str]:
        e = dict(os.environ)
        for k in ("FAKE_GPUS", "WK_NO_FETCH"):
            e.pop(k, None)
        e.update(
            {
                "TASK_ID": t.id,
                "TASK_KIND": t.kind,
                "TASK_SHAPE": t.shape,
                "TASK_PROFILE": t.profile or "",
                "TASK_ATTEMPT": str(attempt),
                "TASK_LOG": log,
                "TASK_LOCAL": str(tlocal),
                "CODE": str(code),
                "CODE_SHA": code_sha(code),
                "REPO": str(self.b.repo),
                "BOARD": str(self.b.root),
                "TASK_DEADLINE": str(int(self.end)),
                "TASK_STOP_AT": str(int(self.end - self.f("STOP_MARGIN_S"))),
                "CUDA_VISIBLE_DEVICES": ",".join(gpus),
                "NODE_IP": self.ip,
                "VLLM_HOST_IP": self.ip,
                "NCCL_IB_DISABLE": "1",
                "NCCL_SOCKET_FAMILY": "AF_INET",
                "PYTHONUNBUFFERED": "1",
            }
        )
        if self.iface_ok:
            e["NCCL_SOCKET_IFNAME"] = self.cfg["NET_IFACE"]
            e["GLOO_SOCKET_IFNAME"] = self.cfg["NET_IFACE"]
        e.update(t.env)
        return e

    def spawn(
        self,
        t: Task,
        gpus: list[str],
        code: Path,
        token: str | None,
        tag: str,
        extra_env: dict[str, str] | None = None,
    ) -> Run:
        attempt = len(self.b.state(t.id).history) + 1
        ts = time.strftime("%m%d-%H%M%S")
        logdir = self.b.root / "logs" / t.id
        logdir.mkdir(parents=True, exist_ok=True)
        log = str(logdir / f"{ts}-{self.job}-{tag}.log")
        tlocal = self.wlocal / f"t-{t.id}-{ts}"
        tlocal.mkdir(parents=True, exist_ok=True)
        env = self.task_env(t, gpus, code, attempt, log, tlocal)
        env.update(extra_env or {})
        with open(log, "ab") as lf:
            lf.write(
                f"# task {t.id} attempt {attempt} job {self.job} node {self.node} "
                f"gpus={','.join(gpus) or '-'} code={code_sha(code)} "
                f"start {time.strftime('%F %T')}\n# cmd: {t.cmd}\n".encode()
            )
        with open(log, "ab") as lf:
            proc = subprocess.Popen(
                ["bash", "-c", t.cmd],
                cwd=str(code),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        prof = f" {t.profile}" if t.profile else ""
        self.event(
            f"start {t.id} ({t.shape}{prof}) gpus={','.join(gpus) or '-'} "
            f"code={code_sha(code)} attempt={attempt} log={log}"
        )
        return Run(t, proc, gpus, token, log, tlocal)

    def _signal(self, r: Run, sig: int, group: bool) -> None:
        try:
            if group:
                os.killpg(r.proc.pid, sig)
            else:
                os.kill(r.proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def stop_trigger(self, r: Run) -> str:
        if self.stopping:
            return self.stop_reason
        if self.left() <= self.f("STOP_MARGIN_S"):
            return "deadline"
        if time.time() - r.started > r.task.timeout_min * 60:
            return "timeout"
        with contextlib.suppress(OSError):
            if self.b.state(r.task.id).status == "cancelled":
                return "cancelled"
        return ""

    def leftovers(self, r: Run) -> list[int]:
        """Live processes of an ended task: its group and, by TASK_LOCAL in their
        environment, those with a session of their own (train_lib's setsid)."""
        pgid = r.proc.pid
        if Path("/proc/self/stat").exists():
            # a helper: reading /proc can block on a process stuck in I/O
            argv = [sys.executable, "-I", "-c", LEFTOVERS_PY, str(pgid), str(r.tlocal)]
            rc, out = run_quiet(argv, 30)
            if rc == 0:
                return [int(x) for x in out.split() if x.isdigit()]
        try:  # not Linux, or the scan failed: the group only
            os.killpg(pgid, 0)
        except (ProcessLookupError, PermissionError):
            return []
        return [pgid]

    def reap(self, r: Run) -> None:
        """End what the task left running before its GPUs are handed on: a vLLM or
        torchrun that survives keeps its GPU memory and the next task runs OOM."""
        self._signal(r, signal.SIGTERM, group=True)
        t_end, termed = time.time() + self.f("REAP_S"), False
        while pids := self.leftovers(r):
            expired = time.time() >= t_end
            if expired or not termed:
                sig = signal.SIGKILL if expired else signal.SIGTERM
                for pid in pids:
                    with contextlib.suppress(ProcessLookupError, PermissionError):
                        os.kill(pid, sig)
                termed = True
            if expired:
                self._signal(r, signal.SIGKILL, group=True)
                self.event(f"{r.task.id}: SIGKILL to {len(pids)} leftover processes")
                time.sleep(1)
                return
            time.sleep(0.5)

    def poll(self, r: Run) -> int | None:
        """Drive one running task's stop sequence; its exit code once it ended."""
        if r.rc is not None:
            return r.rc
        rc = r.proc.poll()
        now = time.time()
        if rc is None:
            if r.token:
                self.b.heartbeat(r.task.id)
            trig = self.stop_trigger(r)
            if trig and r.usr1_at is None:
                r.usr1_at, r.reason = now, trig
                self.event(f"stop {r.task.id} ({trig}): USR1")
                self._signal(r, signal.SIGUSR1, group=False)
            if trig == "sigterm" and r.term_at is None:
                r.term_at = now
                self._signal(r, signal.SIGTERM, group=True)
            if (
                r.usr1_at is not None
                and r.term_at is None
                and (
                    now - r.usr1_at > self.f("STOP_GRACE_S")
                    or self.left() <= self.f("TERM_BEFORE_END_S")
                )
            ):
                r.term_at = now
                self.event(f"stop {r.task.id}: SIGTERM to its process group")
                self._signal(r, signal.SIGTERM, group=True)
            if (
                r.term_at is not None
                and r.kill_at is None
                and (now - r.term_at > 60 or self.left() <= self.f("KILL_BEFORE_END_S"))
            ):
                r.kill_at = now
                self.event(f"stop {r.task.id}: SIGKILL")
                self._signal(r, signal.SIGKILL, group=True)
            return None
        self.reap(r)
        r.rc = exit_code(rc)
        return r.rc

    def finish(self, r: Run, rc: int) -> str:
        t = r.task
        ran = time.time() - r.started
        interrupted = r.reason in FINAL_REASONS
        if r.reason == "timeout" and rc == 0:
            rc = 124
        outcome = self.b.record(
            t,
            rc,
            interrupted=interrupted,
            ran_s=ran,
            who=self.who(),
            log=r.log,
            reason=r.reason,
        )
        if r.token:
            self.b.release(t.id, r.token)
        if self.cfg["KEEP_TASK_LOCAL"] != "1":
            shutil.rmtree(r.tlocal, ignore_errors=True)
        self.event(f"end {t.id} rc={rc} -> {outcome} after {ran / 60:.1f} min")
        return outcome

    def idle_limit(self, tasks: dict[str, Task], ln: Lane) -> float:
        """Minutes an idle lane waits before it exits (inf: until the job end).
        An armed W4 job of ours waiting for GPUs (keeper flag W4_WAITING) ends
        the grace and hold waits of lanes outside W4 jobs: the node goes to it.
        Standby (lane_step) keeps the idle clock at zero instead."""
        kinds = [ln.kind, "W4"] if ln.w4 else [ln.kind]
        limit = self.f("IDLE_EXIT_MIN")
        release = not ln.w4 and ln.kind != "W4" and self.w4_waiting()
        if not release and any(self.expected(tasks, k) for k in kinds):
            limit = max(limit, self.f("GRACE_MIN"))
        hold = self.f("IDLE_HOLD_MIN")
        if not release and hold != 0 and any(self.waiting(tasks, k) for k in kinds):
            limit = float("inf") if hold < 0 else max(limit, hold)
        if self.w4_reserved(tasks) is not None:  # GRPO W4 work goes on: hold
            if hold < 0:
                limit = float("inf")
            else:
                limit = max(limit, hold or self.f("GRACE_MIN"))
        return limit

    def w4_reserved(self, tasks: dict[str, Task]) -> list[str] | None:
        """Patterns the lanes of this W4 job may start now; None: any task.
        See W4_ONLY_FOR in board.DEFAULT_CONFIG."""
        only = _csv(self.cfg.get("W4_ONLY_FOR", ""))
        if not self.w4_job or not only:
            return None
        allow = _csv(self.cfg.get("W4_LANE_ALLOW", ""))

        def match(tid: str, pats: list[str]) -> bool:
            return any(fnmatch.fnmatchcase(tid, p) for p in pats)

        st = self.b.statuses(tasks)
        mine = [st[i][0] for i in tasks if match(i, only)]
        guard = [st[i][0] for i in tasks if match(i, only) or match(i, allow)]
        if all(s in ("done", "cancelled") for s in mine) or "parked" in guard:
            note = "W4 reserve off: GRPO tasks done or one parked, lanes take any task"
            out = None
        else:
            note = f"W4 reserved for GRPO: lanes start only {','.join(allow) or '-'}"
            out = allow
        if note != self.reserved_note:
            self.reserved_note = note
            self.event(note)
        return out

    def w4_waiting(self) -> bool:
        try:
            age = time.time() - (self.b.root / "W4_WAITING").stat().st_mtime
        except OSError:
            return False
        return age <= self.f("W4_WAITING_FRESH_S")

    def standby(self, tasks: dict[str, Task], kinds: list[str]) -> bool:
        """Does a STANDBY_TASKS task run in another job that ends at least
        STANDBY_MARGIN_S before ours (owner.json "end"), on a lane like ours?"""
        ids = [x.strip() for x in self.cfg.get("STANDBY_TASKS", "").split(",")]
        ids = [x for x in ids if x]
        if not ids:
            return False
        st = self.b.statuses(tasks)
        margin = self.f("STANDBY_MARGIN_S")
        probes = [
            LaneCtx(k, 0, 2 if k in ("W2", "W4") else 1, self.node, 1e9, 1e9)
            for k in kinds
        ]
        for tid in ids:
            t = tasks.get(tid)
            if t is None or t.filler or st[tid][0] not in ("running", "cooldown"):
                continue
            if t.node is not None and t.node != self.node:
                continue
            if not any(fits(t, p) for p in probes):
                continue
            if st[tid][0] == "cooldown":  # stopped at its job's end: needs a home
                if self.b.last_outcome(tid) == "interrupted":
                    return True
                continue
            info = self.b.lock_info(tid)
            if info is None or str(info[0].get("job")) == str(self.job):
                continue
            end = info[0].get("end")
            if isinstance(end, (int, float)) and end < self.end - margin:
                return True
        return False

    def waiting(self, tasks: dict[str, Task], kind: str) -> bool:
        """Is a regular task for this lane's kind in cooldown, or blocked only on
        files that tasks running / about to run produce (their done_marker), so
        it becomes ready soon? A task blocked on anything else (e.g. GRPO evals
        on a FINAL_MODEL days away) does not hold the lane."""
        st = self.b.statuses(tasks)
        soon = {
            p.done_marker
            for p in tasks.values()
            if p.done_marker and st[p.id][0] in ("running", "ready", "cooldown")
        }
        probe = LaneCtx(kind, 0, 2 if kind in ("W2", "W4") else 1, self.node, 1e9, 1e9)
        for t in tasks.values():
            if t.filler or not fits(t, probe):
                continue
            if t.node is not None and t.node != self.node:
                continue
            s = st[t.id][0]
            if s == "cooldown":
                return True
            if s == "blocked":
                missing = [r for r in t.requires if not self.b.exists(r)]
                if missing and all(r in soon for r in missing):
                    return True
        return False

    def expected(self, tasks: dict[str, Task], kind: str) -> bool:
        """Is a fix or retry pending for this lane's kind (-> long grace wait)?"""
        st = self.b.statuses(tasks)
        probe = LaneCtx(kind, 0, 2 if kind in ("W2", "W4") else 1, self.node, 1e9, 1e9)
        for t in tasks.values():
            if not fits(t, probe) or t.filler:
                continue
            s = st[t.id][0]
            if s == "parked" or (
                s == "cooldown" and self.b.last_outcome(t.id) == "retry"
            ):
                return True
        return False

    def load(self) -> dict[str, Task]:
        tasks, errors = self.b.load_tasks()
        for name, err in errors.items():
            if name not in self.reported_errors:
                self.reported_errors.add(name)
                self.event(f"invalid task file {name}: {err}")
        return tasks

    def lane_status(self, state: str, runs: list[Run]) -> None:
        d = self.b.root / "run" / self.job
        with contextlib.suppress(OSError):
            write_json_atomic(
                d / f"lane{self.lane_no}.json",
                {
                    "state": state,
                    "node": self.node,
                    "pid": os.getpid(),
                    "ts": time.time(),
                    "code": self.sha,
                    "tasks": [r.task.id for r in runs],
                },
            )

    # -- lanes -----------------------------------------------------------------
    def run_lane(
        self,
        kind: str,
        gpus: list[str],
        *,
        allow_reexec: bool,
        peer: int | None = None,
        w4: bool = False,
    ) -> str | None:
        """Run tasks until the lane is done; the W4 task it merged back for."""
        ln = Lane(kind, len(gpus), list(gpus), allow_reexec, peer, w4=w4)
        while True:
            try:
                if self.lane_step(ln):
                    break
            except OSError as e:  # running tasks go on; the next step retries
                self.io_error("lane", e)
                self.sleep(min(self.f("POLL_S"), 10.0))
        self.lane_status("exited", [])
        return ln.merge_task

    def lane_step(self, ln: Lane) -> bool:
        """One poll of a lane; True when the lane is finished."""
        with contextlib.suppress(OSError):  # else: the settings of the last poll
            self.cfg = self.b.config()
        ended = [(r, rc) for r in ln.runs if (rc := self.poll(r)) is not None]
        for r, rc in ended:
            self.finish(r, rc)
            ln.runs.remove(r)
            ln.free += r.gpus
        stop_now = self.stopping or self.left() <= self.f("STOP_MARGIN_S")
        if stop_now and not ln.runs:
            return True
        closing = self.b.root / "run" / self.job / "closing"
        tasks = self.load()
        started = False
        no_new = stop_now or (ln.peer is None and self.lane_no > 0 and closing.exists())
        if no_new and not stop_now and self.lane_no > 0:
            merge = read_merge(closing)  # lane 1: lane 0 wants the node back
            if merge:
                self.yield_runs(ln.runs, merge)
        if ln.w4 and not no_new:
            if ln.merge_task is None:
                self.maybe_merge(ln, tasks, closing)
            if ln.merge_task is not None:
                self.yield_runs(ln.runs, ln.merge_task)
                no_new = True
        allow = self.w4_reserved(tasks)
        if not no_new and allow is None:
            self.maybe_yield(ln.runs, tasks, ln.kind, ln.free, ln.total)
        skip = {
            x.id
            for x in tasks.values()
            if allow is not None
            and not any(fnmatch.fnmatchcase(x.id, p) for p in allow)
        }
        while not no_new and not (ln.kind == "CPU" and ln.runs):
            ctx = LaneCtx(
                ln.kind,
                len(ln.free),
                ln.total,
                self.node,
                self.left(),
                self.tmp_free_gb(),
            )
            t = pick([x for x in self.b.ready(tasks) if x.id not in skip], ctx)
            if t is None:
                break
            nr = self.start(t, ln.free[: t.gpus])
            if nr is None:
                skip.add(t.id)
                continue
            ln.free = ln.free[t.gpus :]
            ln.runs.append(nr)
            started = True
        self.lane_status("running" if ln.runs else "idle", ln.runs)
        if ln.runs or started:
            ln.idle_since = None
        else:
            now = time.time()
            ln.idle_since = ln.idle_since or now
            if ln.peer is not None and self.peer_busy(ln.peer):
                ln.idle_since = now  # keep the job alive while the other lane works
            kinds = [ln.kind, "W4"] if ln.w4 else [ln.kind]
            if self.standby(tasks, kinds):
                # a STANDBY_TASKS task runs in a job ending before ours: wait,
                # with a full idle window once it is released (deadline stop)
                ln.idle_since = now
            limit = self.idle_limit(tasks, ln)
            if no_new or now - ln.idle_since >= limit * 60:
                if not no_new:
                    self.event(f"idle {limit:g} min, nothing to run: lane exits")
                return True
            if ln.allow_reexec and now - ln.last_code_check >= self.f("REEXEC_CHECK_S"):
                ln.last_code_check = now
                self.maybe_reexec()
        self.sleep(min(self.f("POLL_S"), 10.0) if ln.runs else self.f("POLL_S"))
        return False

    def yield_runs(self, runs: list[Run], to: str) -> None:
        """USR1 (reason yield: interrupted, no attempt used) to every task of the
        lane that has not been asked to stop yet."""
        now = time.time()
        for r in runs:
            if r.usr1_at is None:
                r.usr1_at, r.reason = now, "yield"
                self.event(f"stop {r.task.id} (yield to {to}, W4 merge): USR1")
                self._signal(r, signal.SIGUSR1, group=False)

    def peer_tasks(self, peer: int) -> list[str] | None:
        """Ids the peer lane runs ([] when it is gone); None when unknown."""
        p = self.b.root / "run" / self.job / f"lane{peer}.json"
        try:
            s = json.loads(p.read_text())
        except FileNotFoundError:
            return []
        except (OSError, ValueError):
            return None
        fresh = time.time() - float(s.get("ts", 0)) < max(300.0, 3 * self.f("POLL_S"))
        if not fresh or s.get("state") == "exited":
            return []
        return [str(x) for x in s.get("tasks", [])]

    def maybe_merge(self, ln: Lane, tasks: dict[str, Task], closing: Path) -> None:
        """Lane 0 of a split W4 job: ask both lanes to stop for a ready W4 task
        when every task they run may yield to it (fillers, lower priority; a
        W4 filler only takes idle lanes)."""
        ctx = LaneCtx(
            "W4", ln.total, ln.total, self.node, self.left(), self.tmp_free_gb()
        )
        t = pick(self.b.ready(tasks), ctx)
        if t is None:
            return
        peer_ids = self.peer_tasks(ln.peer) if ln.peer is not None else []
        if peer_ids is None or any(i not in tasks for i in peer_ids):
            return  # unknown work on node 1: never stop it blind
        running = [r.task for r in ln.runs] + [tasks[i] for i in peer_ids]
        blockers = [
            x
            for x in running
            if t.filler or (not x.filler and x.priority >= t.priority)
        ]
        if blockers:
            return
        closing.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(closing, {"merge": t.id, "ts": time.time()})
        ln.merge_task = t.id
        self.event(
            f"W4 task {t.id} ready: lanes stop {len(running)} task(s), merge back"
        )

    def maybe_yield(
        self,
        runs: list[Run],
        tasks: dict[str, Task],
        kind: str,
        free: list[str],
        total: int,
    ) -> None:
        """USR1 to just enough running fillers when the best ready regular task
        cannot start on the free GPUs but could on the fillers' ones. With
        YIELD_KINDS (e.g. "eval,eval-final": resumable work), running regular
        tasks of those kinds also yield to a ready STANDBY_TASKS task of higher
        priority (SFT/GRPO continuing from a job that ended), as a W4 merge
        stops lower-priority tasks."""
        regular = [t for t in self.b.ready(tasks) if not t.filler]
        if not regular:
            return
        if self._yield_for(runs, regular, kind, free, total, lambda r, t: r.filler):
            return
        ykinds = set(_csv(self.cfg.get("YIELD_KINDS", "")))
        standby = set(_csv(self.cfg.get("STANDBY_TASKS", "")))
        cont = [t for t in regular if t.id in standby]
        if ykinds and cont:
            self._yield_for(
                runs,
                cont,
                kind,
                free,
                total,
                lambda r, t: r.filler or (r.kind in ykinds and r.priority < t.priority),
            )

    def _yield_for(
        self,
        runs: list[Run],
        regular: list[Task],
        kind: str,
        free: list[str],
        total: int,
        can: Callable[[Task, Task], bool],
    ) -> bool:
        """Stop the fewest runs that may yield (can(run task, ready task)) so
        the best of `regular` starts; True when it starts or stops were sent."""
        left, tmp = self.left(), self.tmp_free_gb()
        # GPUs of runs already yielding count as free: they are on their way
        soon = len(free) + sum(len(r.gpus) for r in runs if r.reason == "yield")
        if pick(regular, LaneCtx(kind, soon, total, self.node, left, tmp)):
            return True  # it starts (or will once those exit) without more stops
        cands = [r for r in runs if r.usr1_at is None]
        n_free = soon + sum(
            len(r.gpus) for r in cands if any(can(r.task, x) for x in regular)
        )
        t = pick(regular, LaneCtx(kind, n_free, total, self.node, left, tmp))
        if t is None:
            return False
        ys = [r for r in cands if can(r.task, t)]
        need, now = t.gpus - soon, time.time()
        if sum(len(r.gpus) for r in ys) < need:
            return False
        for r in sorted(ys, key=lambda r: (not r.task.filler, -r.started)):
            if need <= 0:
                break
            r.usr1_at, r.reason = now, "yield"
            self.event(f"stop {r.task.id} (yield to {t.id}): USR1")
            self._signal(r, signal.SIGUSR1, group=False)
            need -= len(r.gpus)
        return True

    def start(self, t: Task, gpus: list[str]) -> Run | None:
        owner = {
            **self.who(),
            "pid": os.getpid(),
            "gpus": gpus,
            "since": time.time(),
            "end": self.end,  # job deadline (standby lanes: STANDBY_TASKS)
        }
        token = self.b.acquire(t.id, owner, self.f("LOCK_STALE_S"))
        if token is None:
            return None
        tag = f"l{self.lane_no}-{'-'.join(gpus) or 'cpu'}"
        try:
            code = self.fetch(t.code_rev or self.cfg["CODE_REV"])
            if code is not None:
                return self.spawn(t, gpus, code, token, tag)
            self.b.defer(t.id, FETCH_RETRY_S)
        except OSError:
            self.b.release(t.id, token)
            raise
        self.b.release(t.id, token)
        return None

    def maybe_reexec(self) -> None:
        if os.environ.get("WK_NO_FETCH") == "1":
            return
        new = self.fetch(self.cfg["CODE_REV"])
        if new is None or code_sha(new) == self.sha:
            return
        self.event(f"worker code {self.sha} -> {code_sha(new)}: re-exec")
        args = list(self.argv)
        i = args.index("--code")
        args[i + 1] = str(new)
        py = str(new / "src" / "mas_deepr_eden" / "queue" / "worker.py")
        os.execv(sys.executable, [sys.executable, "-I", py, *args])

    def peer_busy(self, peer: int) -> bool:
        p = self.b.root / "run" / self.job / f"lane{peer}.json"
        try:
            s = json.loads(p.read_text())
        except (OSError, ValueError):
            return False
        fresh = time.time() - float(s.get("ts", 0)) < max(300.0, 3 * self.f("POLL_S"))
        return fresh and s.get("state") == "running"

    def peer_alive(self, peer: int) -> bool:
        p = self.b.root / "run" / self.job / f"lane{peer}.json"
        try:
            s = json.loads(p.read_text())
        except (OSError, ValueError):
            return False
        fresh = time.time() - float(s.get("ts", 0)) < max(300.0, 3 * self.f("POLL_S"))
        return fresh and s.get("state") != "exited"

    # -- W4 --------------------------------------------------------------------
    def request_launch(
        self, kind: str, nodes: list[str], extra: dict[str, Any]
    ) -> Path:
        # fake GPUs (wk-test jobs without GPUs): the srun must not ask for any
        gpus = [] if os.environ.get("FAKE_GPUS") is not None else self.detect_gpus()
        req = {
            "job": self.job,
            "kind": kind,
            "nodes": nodes,
            "gpus": len(gpus),
            "cpus": int(os.environ.get("SLURM_CPUS_ON_NODE", "2") or 2),
            "mem_mb": int(os.environ.get("SLURM_MEM_PER_NODE", "4096") or 4096),
            "created": time.time(),
            "board": str(self.b.root),
            "repo": str(self.b.repo),
            "rev": self.sha,
            **extra,
        }
        if os.environ.get("FAKE_GPUS") is not None:
            req["fake_gpus"] = os.environ["FAKE_GPUS"]
        p = self.b.root / "launch" / f"{self.job}-{kind}-{int(time.time() * 1000)}.json"
        write_json_atomic(p, req)
        self.event(f"launch request {p.name}: {kind} on {','.join(nodes)}")
        return p

    def wait_started(self, req: Path) -> bool:
        started = req.with_suffix(".started")
        t_end = time.time() + self.f("LAUNCH_TIMEOUT_S")
        while time.time() < t_end and not self.stopping:
            if started.exists():
                return True
            if req.with_suffix(".expired").exists():
                break
            self.sleep(5)
        if not started.exists():
            req.with_suffix(".cancel").touch()
            self.event(f"keeper did not start {req.name}: is the cron keeper running?")
            return False
        return True

    def run_w4(self, gpus: list[str]) -> None:
        self.w4_job = True
        nodes = expand_nodelist(os.environ.get("SLURM_JOB_NODELIST", self.node))
        if len(nodes) < 2:
            self.event(f"W4 job but nodelist {nodes}: single lane")
            self.run_lane("W2", gpus, allow_reexec=False)
            return
        keeper_ok = True
        closing = self.b.root / "run" / self.job / "closing"

        def close() -> None:
            closing.parent.mkdir(parents=True, exist_ok=True)
            closing.touch()

        while True:
            while not self.stopping and keeper_ok:
                ctx = LaneCtx(
                    "W4",
                    len(gpus),
                    len(gpus),
                    self.node,
                    self.left(),
                    self.tmp_free_gb(),
                )

                def choose(ctx: LaneCtx = ctx) -> Task | None:
                    return pick(self.b.ready(self.load()), ctx)

                t = self.persist("w4", choose)
                if t is None:
                    break
                keeper_ok = self.run_multi_task(t, nodes, gpus)
            if self.stopping or self.left() <= self.f("STOP_MARGIN_S"):
                return
            if keeper_ok:  # a closing file of an earlier split must not stop lane 1
                self.persist("closing", lambda: closing.unlink(missing_ok=True))
                req = self.request_launch("lane", [nodes[1]], {"lane": 1})
                keeper_ok = self.wait_started(req)
            if not keeper_ok:
                self.event("W4 split without lane 1 (keeper down): node 1 idle")
            self.event("W4: no W4 task ready, two W2 lanes")
            merge = self.run_lane(
                "W2",
                gpus,
                allow_reexec=False,
                peer=1 if keeper_ok else None,
                w4=keeper_ok,
            )
            if merge is None:
                self.persist("closing", close)
            while keeper_ok and self.peer_alive(1) and self.left() > 60:
                self.sleep(10)
            if merge is None or self.stopping:
                return
            self.event(f"W4: lanes merged back, W4 again for {merge}")

    def run_multi_task(self, t: Task, nodes: list[str], gpus: list[str]) -> bool:
        """Run a W4 task on both nodes; False when the keeper never launched it."""
        owner = {
            **self.who(),
            "pid": os.getpid(),
            "gpus": gpus,
            "since": time.time(),
            "end": self.end,  # job deadline (standby lanes: STANDBY_TASKS)
        }
        token = self.persist(
            "lock", lambda: self.b.acquire(t.id, owner, self.f("LOCK_STALE_S"))
        )
        if token is None:
            self.sleep(5)  # someone else has it: not ready at the next look
            return True
        code = self.fetch(t.code_rev or self.cfg["CODE_REV"])
        if code is None:
            self.persist("defer", lambda: self.b.defer(t.id, FETCH_RETRY_S))
            self.b.release(t.id, token)
            return True
        # one directory per attempt: old rc files must never answer for a new one
        run_dir = self.b.root / "run" / self.job / f"{t.id}-{token}"

        def launch() -> Path:
            run_dir.mkdir(parents=True, exist_ok=True)
            return self.request_launch(
                "multi",
                nodes,
                {
                    "task": t.id,
                    "run_dir": str(run_dir),
                    "master_ip": self.ip,
                    "rev": code_sha(code),
                },
            )

        req = self.persist("launch", launch)
        if req is None:
            self.b.release(t.id, token)
            return False
        started_at = time.time()
        if not self.wait_started(req):
            self.b.release(t.id, token)
            return False
        self.event(f"start {t.id} (W4) on {','.join(nodes)} code={code_sha(code)}")
        rc_files = [run_dir / f"rc.{i}" for i in range(len(nodes))]
        srun_rc = req.with_suffix(".rc")
        while self.left() >= 30:
            try:
                if all(p.exists() for p in rc_files) or srun_rc.exists():
                    break
            except OSError as e:
                self.io_error("w4 wait", e)
            self.b.heartbeat(t.id)
            self.sleep(10)
        ran_s = time.time() - started_at
        rcs: list[int] = []

        def result() -> str:
            rcs[:] = [read_rc(p) for p in rc_files]
            log0 = run_dir / "log.0"
            return self.b.record(
                t,
                combined_rc(rcs),
                interrupted=any(run_dir.glob("interrupted.*")),
                ran_s=ran_s,
                who=self.who(),
                log=log0.read_text().strip() if log0.exists() else "",
                reason="per-node rc " + ",".join(map(str, rcs)),
            )

        outcome = self.persist("record", result)
        self.b.release(t.id, token)
        self.event(f"end {t.id} (nodes {rcs}) -> {outcome}")
        return True

    def run_multi(
        self, task_id: str, run_dir: Path, master_ip: str, nodes: list[str]
    ) -> None:
        rank = int(os.environ.get("SLURM_NODEID", os.environ.get("SLURM_PROCID", "0")))
        self.lane_no = 10 + rank
        tasks = self.load()
        rc_file = run_dir / f"rc.{rank}"
        t = tasks.get(task_id)
        if t is None:
            self.event(f"multi: task {task_id} not on the board")
            rc_file.write_text("2\n")
            return
        gpus = self.detect_gpus()
        extra = {
            "TASK_NODE_RANK": str(rank),
            "TASK_NNODES": str(len(nodes)),
            "TASK_NODES": ",".join(nodes),
            "MASTER_ADDR": master_ip,
            "MASTER_PORT": str(
                29500 + int(self.job) % 1000 if self.job.isdigit() else 29500
            ),
        }
        r = self.persist(
            "spawn", lambda: self.spawn(t, gpus, self.code, None, f"n{rank}", extra)
        )
        if r is None:
            sys.exit(5)  # home is gone for good: the srun's exit code tells
        self.persist("log", lambda: (run_dir / f"log.{rank}").write_text(r.log + "\n"))
        peers = [run_dir / f"rc.{i}" for i in range(len(nodes)) if i != rank]
        peer_failed_at: float | None = None
        rc = None
        while rc is None:
            self.sleep(5)
            rc = self.poll(r)
            if rc is not None or r.usr1_at is not None:
                continue
            with contextlib.suppress(OSError):
                if any(p.exists() and read_rc(p) != 0 for p in peers):
                    peer_failed_at = peer_failed_at or time.time()
            if peer_failed_at is not None and time.time() - peer_failed_at > self.f(
                "PEER_FAIL_GRACE_S"
            ):  # it would wait for the dead rank until timeout_min
                r.usr1_at = r.term_at = time.time()
                r.reason = "peer-failed"
                self.event(f"stop {task_id} rank {rank}: its peer failed: SIGTERM")
                self._signal(r, signal.SIGTERM, group=True)
        if r.reason in FINAL_REASONS:
            self.persist(
                "interrupted",
                lambda: (run_dir / f"interrupted.{rank}").write_text(r.reason + "\n"),
            )
        if self.cfg["KEEP_TASK_LOCAL"] != "1":
            shutil.rmtree(r.tlocal, ignore_errors=True)
        self.persist("rc", lambda: rc_file.write_text(f"{rc}\n"))
        self.event(f"multi {task_id} rank {rank} rc={rc}")

    # -- entry -----------------------------------------------------------------
    def main(self) -> None:
        gpus = self.detect_gpus()
        nn = int(
            os.environ.get("SLURM_JOB_NUM_NODES", os.environ.get("SLURM_NNODES", "1"))
        )
        self.preflight(gpus)
        if nn >= 2:
            self.run_w4(gpus)
        else:
            kind = {0: "CPU", 1: "W1"}.get(len(gpus), "W2")
            self.run_lane(kind, gpus, allow_reexec=True)
        self.event("worker exits")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("role", choices=["main", "lane", "multi"])
    ap.add_argument("--code", required=True, type=Path)
    ap.add_argument("--lane", type=int, default=1)
    ap.add_argument("--task", default="")
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--master-ip", default="")
    ap.add_argument("--nodes", default="")
    a = ap.parse_args(argv)
    root = Path(os.environ.get("BOARD", str(Path.home() / "mas-deepr-eden/runs/queue")))
    repo = Path(os.environ.get("REPO", str(root.parent.parent)))
    w = Worker(Board(root, repo), a.code, a.role, argv)
    if a.role == "main":
        w.main()
    elif a.role == "lane":
        w.lane_no = a.lane
        gpus = w.detect_gpus()
        w.preflight(gpus)
        w.run_lane("W2" if len(gpus) >= 2 else "W1", gpus, allow_reexec=True)
        w.event("lane exits")
    else:
        assert a.run_dir is not None
        w.run_multi(a.task, a.run_dir, a.master_ip, a.nodes.split(","))
    return 0


if __name__ == "__main__":
    sys.exit(main())
