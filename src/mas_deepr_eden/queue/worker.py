"""Eden worker: runs task-board tasks inside a Slurm allocation.

Started by jobs/worker/worker.sh (itself read when the frozen bootstrap
jobs/worker/worker.sbatch starts). Roles:
  main   batch step, node 0. W1/W2/CPU job: one lane with this node's GPUs.
         W4 job (2 nodes): runs ready W4 tasks on both nodes (each one via an
         srun the login-node keeper starts), else splits into two W2 lanes
         (lane 1 on node 1, also started by the keeper).
  lane   lane 1 of a split W4 job.
  multi  one node's part of a W4 task (keeper: srun -N2 --ntasks-per-node=1).
A lane never exits because a task failed or ended early: it takes the next
ready task; with nothing ready it waits GRACE_MIN while a parked task may get a
fix (else IDLE_EXIT_MIN), and while idle it re-execs itself on newer worker
code. Filler tasks (backlog work, e.g. extra data generation) keep lanes busy
when nothing regular is ready, and yield: a filler gets USR1 (reason "yield",
no attempt used) as soon as a ready regular task needs its GPUs. Tasks get
USR1 (leader only) STOP_MARGIN_S before the job ends, then SIGTERM / SIGKILL
to their process group.

Stdlib only (system python3 on the nodes).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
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


@dataclass
class Run:
    task: Task
    proc: subprocess.Popen[bytes]
    gpus: list[str]
    token: str | None
    log: str
    tlocal: Path
    started: float = field(default_factory=time.time)
    usr1_at: float | None = None
    term_at: float | None = None
    kill_at: float | None = None
    reason: str = ""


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

    def sleep(self, s: float) -> None:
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
        rc, out = run_quiet(["bash", str(sh), "fetch", rev], 900)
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
            lf.flush()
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
        if self.b.state(r.task.id).status == "cancelled":
            return "cancelled"
        return ""

    def poll(self, r: Run) -> int | None:
        """Drive one running task's stop sequence; its exit code once it ended."""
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
                if trig == "sigterm":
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
        self._signal(r, signal.SIGTERM, group=True)  # leftovers of the group
        return rc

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
        self, kind: str, gpus: list[str], *, allow_reexec: bool, peer: int | None = None
    ) -> None:
        free = list(gpus)
        runs: list[Run] = []
        idle_since: float | None = None
        last_code_check = time.time()
        closing = self.b.root / "run" / self.job / "closing"
        while True:
            self.cfg = self.b.config()
            for r in list(runs):
                rc = self.poll(r)
                if rc is not None:
                    self.finish(r, rc)
                    runs.remove(r)
                    free += r.gpus
            stop_now = self.stopping or self.left() <= self.f("STOP_MARGIN_S")
            if stop_now and not runs:
                break
            tasks = self.load()
            started = False
            no_new = stop_now or (
                peer is None and self.lane_no > 0 and closing.exists()
            )
            if not no_new:
                self.maybe_yield(runs, tasks, kind, free, len(gpus))
            skip: set[str] = set()
            while not no_new and not (kind == "CPU" and runs):
                ctx = LaneCtx(
                    kind,
                    len(free),
                    len(gpus),
                    self.node,
                    self.left(),
                    self.tmp_free_gb(),
                )
                t = pick([x for x in self.b.ready(tasks) if x.id not in skip], ctx)
                if t is None:
                    break
                nr = self.start(t, free[: t.gpus])
                if nr is None:
                    skip.add(t.id)
                    continue
                free = free[t.gpus :]
                runs.append(nr)
                started = True
            self.lane_status("running" if runs else "idle", runs)
            if runs or started:
                idle_since = None
            else:
                now = time.time()
                idle_since = idle_since or now
                if peer is not None and self.peer_busy(peer):
                    idle_since = now  # keep the job alive while the other lane works
                limit = (
                    self.f("GRACE_MIN")
                    if self.expected(tasks, kind)
                    else self.f("IDLE_EXIT_MIN")
                )
                if no_new or now - idle_since >= limit * 60:
                    if not no_new:
                        self.event(f"idle {limit:g} min, nothing to run: lane exits")
                    break
                if allow_reexec and now - last_code_check >= self.f("REEXEC_CHECK_S"):
                    last_code_check = now
                    self.maybe_reexec()
            self.sleep(min(self.f("POLL_S"), 10.0) if runs else self.f("POLL_S"))
        self.lane_status("exited", [])

    def maybe_yield(
        self,
        runs: list[Run],
        tasks: dict[str, Task],
        kind: str,
        free: list[str],
        total: int,
    ) -> None:
        """USR1 to just enough running fillers when the best ready regular task
        cannot start on the free GPUs but could on the fillers' ones."""
        fillers = [r for r in runs if r.task.filler and r.usr1_at is None]
        if not fillers:
            return
        regular = [t for t in self.b.ready(tasks) if not t.filler]
        if not regular:
            return
        left, tmp = self.left(), self.tmp_free_gb()
        # GPUs of fillers already yielding count as free: they are on their way
        soon = len(free) + sum(len(r.gpus) for r in runs if r.reason == "yield")
        if pick(regular, LaneCtx(kind, soon, total, self.node, left, tmp)):
            return  # it starts (or will once those exit) without more stops
        n_free = soon + sum(len(r.gpus) for r in fillers)
        t = pick(regular, LaneCtx(kind, n_free, total, self.node, left, tmp))
        if t is None:
            return
        need, now = t.gpus - soon, time.time()
        for r in sorted(fillers, key=lambda r: -r.started):  # newest first
            if need <= 0:
                break
            r.usr1_at, r.reason = now, "yield"
            self.event(f"stop {r.task.id} (yield to {t.id}): USR1")
            self._signal(r, signal.SIGUSR1, group=False)
            need -= len(r.gpus)

    def start(self, t: Task, gpus: list[str]) -> Run | None:
        owner = {**self.who(), "pid": os.getpid(), "gpus": gpus, "since": time.time()}
        token = self.b.acquire(t.id, owner, self.f("LOCK_STALE_S"))
        if token is None:
            return None
        code = self.fetch(t.code_rev or self.cfg["CODE_REV"])
        if code is None:
            self.b.release(t.id, token)
            st = self.b.state(t.id)
            st.not_before = time.time() + 600
            self.b.save_state(t.id, st)
            return None
        return self.spawn(
            t, gpus, code, token, f"l{self.lane_no}-{'-'.join(gpus) or 'cpu'}"
        )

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
        nodes = expand_nodelist(os.environ.get("SLURM_JOB_NODELIST", self.node))
        if len(nodes) < 2:
            self.event(f"W4 job but nodelist {nodes}: single lane")
            self.run_lane("W2", gpus, allow_reexec=False)
            return
        keeper_ok = True
        while not self.stopping and keeper_ok:
            tasks = self.load()
            ctx = LaneCtx(
                "W4", len(gpus), len(gpus), self.node, self.left(), self.tmp_free_gb()
            )
            t = pick(self.b.ready(tasks), ctx)
            if t is None:
                break
            keeper_ok = self.run_multi_task(t, nodes, gpus)
        if self.stopping or self.left() <= self.f("STOP_MARGIN_S"):
            return
        if keeper_ok:
            req = self.request_launch("lane", [nodes[1]], {"lane": 1})
            keeper_ok = self.wait_started(req)
        if not keeper_ok:
            self.event("W4 split without lane 1 (keeper down): node 1 idle")
        self.event("W4: no W4 task ready, two W2 lanes")
        self.run_lane("W2", gpus, allow_reexec=False, peer=1 if keeper_ok else None)
        closing = self.b.root / "run" / self.job / "closing"
        closing.parent.mkdir(parents=True, exist_ok=True)
        closing.touch()
        while keeper_ok and self.peer_alive(1) and self.left() > 60:
            self.sleep(10)

    def run_multi_task(self, t: Task, nodes: list[str], gpus: list[str]) -> bool:
        """Run a W4 task on both nodes; False when the keeper never launched it."""
        owner = {**self.who(), "pid": os.getpid(), "gpus": gpus, "since": time.time()}
        token = self.b.acquire(t.id, owner, self.f("LOCK_STALE_S"))
        if token is None:
            return True
        code = self.fetch(t.code_rev or self.cfg["CODE_REV"])
        if code is None:
            self.b.release(t.id, token)
            return True
        attempt = len(self.b.state(t.id).history) + 1
        run_dir = self.b.root / "run" / self.job / f"{t.id}-{attempt}"
        run_dir.mkdir(parents=True, exist_ok=True)
        req = self.request_launch(
            "multi",
            nodes,
            {
                "task": t.id,
                "run_dir": str(run_dir),
                "master_ip": self.ip,
                "rev": code_sha(code),
            },
        )
        started_at = time.time()
        if not self.wait_started(req):
            self.b.release(t.id, token)
            return False
        self.event(f"start {t.id} (W4) on {','.join(nodes)} code={code_sha(code)}")
        rc_files = [run_dir / f"rc.{i}" for i in range(len(nodes))]
        srun_rc = req.with_suffix(".rc")
        while not all(p.exists() for p in rc_files) and not srun_rc.exists():
            self.b.heartbeat(t.id)
            if self.left() < 30:
                break
            self.sleep(10)
        rcs = []
        for p in rc_files:
            try:
                rcs.append(int(p.read_text().split()[0]))
            except (OSError, ValueError, IndexError):
                rcs.append(1)
        rc = max(rcs)
        interrupted = any(run_dir.glob("interrupted.*"))
        log0 = run_dir / "log.0"
        outcome = self.b.record(
            t,
            rc,
            interrupted=interrupted,
            ran_s=time.time() - started_at,
            who=self.who(),
            log=log0.read_text().strip() if log0.exists() else "",
            reason="per-node rc " + ",".join(map(str, rcs)),
        )
        self.b.release(t.id, token)
        self.event(f"end {t.id} rc={rc} (nodes {rcs}) -> {outcome}")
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
        r = self.spawn(t, gpus, self.code, None, f"n{rank}", extra)
        (run_dir / f"log.{rank}").write_text(r.log + "\n")
        rc = None
        while rc is None:
            self.sleep(5)
            rc = self.poll(r)
        if r.reason in FINAL_REASONS:
            (run_dir / f"interrupted.{rank}").write_text(r.reason + "\n")
        if self.cfg["KEEP_TASK_LOCAL"] != "1":
            shutil.rmtree(r.tlocal, ignore_errors=True)
        rc_file.write_text(f"{rc}\n")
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
