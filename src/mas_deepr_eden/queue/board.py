"""Task board for Eden workers (docs/plan/eden-pipeline.md).

Lives on Eden home, runs/queue/ (SSD pool, inherited from runs/):
  tasks/<id>.json    task specs (CLI writes them, validated by schema.TaskSpec)
  state/<id>.json    status, attempts, cooldown, history (workers + CLI)
  locks/<id>/        held while a worker runs the task (owner.json, heartbeat)
  logs/<id>/         one log per attempt
  failed/<id>.txt    why a task was parked (exit code + log tail)
  launch/            requests for the login-node keeper (srun into a running job)
  run/<job>/         lane status + multi-node exit codes of running workers
  events.log         one line per milestone
  config.env         KEY=VALUE settings (also sourced by jobs/worker/worker.sh)

Stdlib only: workers run this with the node's system python3, so no venv or PyPI
hiccup can stop a started worker. schema.TaskSpec mirrors Task with pydantic for
the CLI; tests/queue keeps the two in step.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import shutil
import socket
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

# shape -> (nodes, GPUs per node)
SHAPES: dict[str, tuple[int, int]] = {
    "W4": (2, 2),
    "W2": (1, 2),
    "W1": (1, 1),
    "CPU": (1, 0),
}
ID_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,79}")
PROFILE_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
ENV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
REV_RE = re.compile(r"[A-Za-z0-9._/-]{1,100}")
NODE_RE = re.compile(r"[a-z0-9-]{1,32}")
STATUSES = ("open", "done", "parked", "cancelled")

DEFAULT_CONFIG: dict[str, str] = {
    "CODE_REV": "sft-train-eval",
    "CODE_URL": "https://github.com/kapitan05/mas-deepr-eden.git",
    "GRACE_MIN": "60",  # idle wait while a parked task may get fixed
    "IDLE_EXIT_MIN": "5",  # idle wait when nothing is expected
    # idle wait while a regular task for the lane waits on a prerequisite or a
    # cooldown (0: off -> IDLE_EXIT_MIN; -1: until the job's end)
    "IDLE_HOLD_MIN": "0",
    "POLL_S": "30",
    "STOP_MARGIN_S": "1200",  # USR1 to tasks this long before the job ends
    "TERM_BEFORE_END_S": "300",  # then SIGTERM to the task's process group
    "KILL_BEFORE_END_S": "120",  # then SIGKILL
    "LOCK_STALE_S": "900",
    "RETRY_DELAY_S": "120",  # a failed attempt is retried after this
    "STOP_GRACE_S": "600",  # USR1 -> SIGTERM when the task has not exited
    "HEARTBEAT_S": "60",
    "MIN_TMP_GB": "150",  # warn (event) when node /tmp has less free
    "NET_IFACE": "eno16905np1",
    "LAUNCH_TIMEOUT_S": "900",  # keeper must start an srun request by then
    "REEXEC_CHECK_S": "300",  # idle lanes look for newer worker code this often
    "KEEP_TASK_LOCAL": "0",
    "REAP_S": "20",  # leftovers of an ended task: SIGTERM, this long, SIGKILL
    "PEER_FAIL_GRACE_S": "300",  # W4: stop a rank this long after its peer failed
    "IO_RETRY_S": "900",  # W4 result writes: retry a failing home this long
    "POOL_W4": "0",  # keeper: target number of PENDING workers per shape
    "POOL_W2": "0",
    "POOL_W1": "0",
    "POOL_CPU": "0",
    "POOL_EVERY_S": "600",
    "BOARD_EVERY_S": "300",
    # Parked workers (keeper.arm_jobs, plan 2026-12-28): pending worker jobs the
    # user parked with `scontrol update nice=PARK_NICE` keep their queue age
    # (nice is subtracted from the priority, age still grows) and are un-parked
    # (nice 0) just in time. Lists are comma-separated task ids / board paths.
    "ARM_ENABLE": "0",  # 1: the keeper un-parks jobs by the rules below
    "PARK_NICE": "150000",  # pending wk-* jobs with nice >= this are parked
    "ARM_LEAD_MIN": "180",  # an ARM_CONTINUE task's job has < this left -> arm next
    "ARM_CONFIRM_S": "120",  # a rule must hold this long before a job is armed
    "ARM_READY_S": "600",  # a task ready this long without a taker -> arm
    "ARM_W1_MIN_PRIO": "60",  # ready W1 tasks from this priority arm W1 jobs
    "ARM_W1_MAX": "2",  # at most this many W1 jobs armed + running
    "ARM_CONTINUE": "",  # long tasks that move from job to job (SFT, GRPO)
    "ARM_W4_WHEN": "",  # any of these files exists -> arm a W4 job (GRPO start)
    # A lane with nothing to do stays (until the job end) while one of these
    # tasks runs in another job that ends STANDBY_MARGIN_S before this one: it
    # takes the task over when that job's time is up.
    "STANDBY_TASKS": "",
    "STANDBY_MARGIN_S": "1800",
    # Kinds of running regular tasks that yield (USR1, resumable) to a ready
    # STANDBY_TASKS task of higher priority, e.g. "eval,eval-final".
    "YIELD_KINDS": "",
    "W4_WAITING_FRESH_S": "600",  # keeper flag age: an armed W4 job is pending
    # W4 jobs for GRPO only (user 12-30): while a W4_ONLY_FOR task is unfinished
    # and no W4_ONLY_FOR / W4_LANE_ALLOW task is parked, the split lanes of a W4
    # job start only W4_LANE_ALLOW tasks (what the W4 tasks wait on, e.g. the
    # SFT tracking eval that writes FINAL_MODEL). One parked (fix pending) or
    # all done: lanes take any task (the job stays alive; a released W4 task
    # merges back over lower-priority work). Comma-separated fnmatch patterns.
    "W4_ONLY_FOR": "",
    "W4_LANE_ALLOW": "",
    # keeper.final_fallback (user 12-30: never wait for a human): comma-separated
    # run_dir:task:minutes. run_dir/TRAIN_DONE exists, no FINAL_MODEL, and the
    # tracking task is parked/cancelled/done, or TRAIN_DONE is older than
    # minutes -> select_final --fallback (final step = epoch 5 unless both
    # candidates have all five subsets graded).
    "FINAL_FALLBACK": "",
}


@dataclass(frozen=True)
class Task:
    """One unit of work. Paths in requires/done_marker are relative to the repo
    root on Eden home (~/mas-deepr-eden). cmd runs with bash -c in the task's code
    snapshot ($CODE), see worker.task_env for the environment it gets."""

    id: str
    cmd: str
    shape: str
    kind: str = "task"
    priority: int = 0
    profile: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    requires: tuple[str, ...] = ()
    done_marker: str | None = None
    retries: int = 1
    filler: bool = False
    timeout_min: int = 1430
    min_left_min: int = 30
    min_tmp_gb: int = 0
    code_rev: str | None = None
    node: str | None = None
    cooldown_min: int = 10
    note: str = ""

    @property
    def nodes(self) -> int:
        return SHAPES[self.shape][0]

    @property
    def gpus(self) -> int:
        return SHAPES[self.shape][1]

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["requires"] = list(self.requires)
        return d


TASK_FIELDS = {f.name for f in fields(Task)}


def _int(d: dict[str, Any], k: str, lo: int, hi: int) -> None:
    v = d[k]
    if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
        raise ValueError(f"{k} must be an integer in [{lo}, {hi}], got {v!r}")


def _rel_path(p: Any, k: str) -> str:
    if not isinstance(p, str) or not p or p.startswith("/") or ".." in p.split("/"):
        raise ValueError(f"{k}: repo-relative path without '..' expected, got {p!r}")
    return p


def parse_task(d: Any) -> Task:
    """Validate a task dict (strict: unknown keys and wrong types are errors)."""
    if not isinstance(d, dict):
        raise ValueError("task must be a JSON object")
    unknown = set(d) - TASK_FIELDS
    if unknown:
        raise ValueError(f"unknown keys: {sorted(unknown)}")
    for k in ("id", "cmd", "shape"):
        if k not in d:
            raise ValueError(f"missing key: {k}")
    if not isinstance(d["id"], str) or not ID_RE.fullmatch(d["id"]):
        raise ValueError(f"id must match {ID_RE.pattern}, got {d['id']!r}")
    if not isinstance(d["cmd"], str) or not d["cmd"].strip():
        raise ValueError("cmd must be a non-empty string")
    if d["shape"] not in SHAPES:
        raise ValueError(f"shape must be one of {list(SHAPES)}, got {d['shape']!r}")
    for k in ("kind", "note"):
        if k in d and not isinstance(d[k], str):
            raise ValueError(f"{k} must be a string")
    for k, rx in (("profile", PROFILE_RE), ("code_rev", REV_RE), ("node", NODE_RE)):
        if d.get(k) is not None and (
            not isinstance(d[k], str) or not rx.fullmatch(d[k])
        ):
            raise ValueError(f"{k} must match {rx.pattern}, got {d[k]!r}")
    for k, lo, hi in (
        ("priority", -1000, 1000),
        ("retries", 0, 5),
        ("timeout_min", 1, 1440),
        ("min_left_min", 0, 1440),
        ("min_tmp_gb", 0, 4000),
        ("cooldown_min", 0, 1440),
    ):
        if k in d:
            _int(d, k, lo, hi)
    if "filler" in d and not isinstance(d["filler"], bool):
        raise ValueError("filler must be true/false")
    env = d.get("env", {})
    if not isinstance(env, dict) or not all(
        isinstance(k, str) and ENV_KEY_RE.fullmatch(k) and isinstance(v, str)
        for k, v in env.items()
    ):
        raise ValueError("env must map NAME -> string")
    req = d.get("requires", [])
    if not isinstance(req, list):
        raise ValueError("requires must be a list of paths")
    reqs = tuple(_rel_path(p, "requires") for p in req)
    dm = d.get("done_marker")
    if dm is not None:
        _rel_path(dm, "done_marker")
    kw = dict(d)
    kw["requires"] = reqs
    kw["env"] = dict(env)
    return Task(**kw)


@dataclass
class State:
    status: str = "open"
    attempts: int = 0
    not_before: float = 0.0
    history: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class LaneCtx:
    """What a worker lane can run now. kind: W4 (whole 2-node job, coordinator),
    W2 / W1 (one node's GPUs), CPU."""

    kind: str
    free_gpus: int
    total_gpus: int
    node: str
    left_s: float
    tmp_free_gb: float


def fits(task: Task, ctx: LaneCtx) -> bool:
    """Shape compatibility, ignoring what is busy right now."""
    if task.shape == "W4" or ctx.kind == "W4":
        return task.shape == "W4" and ctx.kind == "W4"
    if task.shape == "CPU" or ctx.kind == "CPU":
        return task.shape == "CPU" and ctx.kind == "CPU"
    return task.gpus <= ctx.total_gpus


def eligible(task: Task, ctx: LaneCtx) -> bool:
    return (
        fits(task, ctx)
        and (task.node is None or task.node == ctx.node)
        and ctx.left_s >= task.min_left_min * 60
        and ctx.tmp_free_gb >= task.min_tmp_gb
    )


def pick(ready: list[Task], ctx: LaneCtx) -> Task | None:
    """Highest priority first, fillers only when no regular task is eligible.
    Strict: if the best task needs more GPUs than are free, start nothing (the
    lane drains so it can start as soon as the running task ends)."""
    cands = sorted(
        (t for t in ready if eligible(t, ctx)),
        key=lambda t: (t.filler, -t.priority, t.id),
    )
    if not cands or cands[0].gpus > ctx.free_gpus:
        return None
    return cands[0]


def _config_value(raw: str) -> str:
    """The value as bash would read it: inside quotes, or up to a ` #` comment."""
    v = raw.strip()
    if v[:1] in ("'", '"'):
        end = v.find(v[0], 1)
        if end > 0:
            return v[1:end]
    return re.sub(r"\s+#.*$", "", v)


def _is_number(v: str) -> bool:
    try:
        float(v)
    except ValueError:
        return False
    return True


def parse_config(text: str) -> dict[str, str]:
    """KEY=VALUE lines (bash-sourceable subset: no spaces around =, optional
    quotes, # comments, also after a value)."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.fullmatch(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)", line)
        if not m:
            continue
        out[m.group(1)] = _config_value(m.group(2))
    return out


def expand_nodelist(s: str) -> list[str]:
    """'stud-[2-3]', 'stud-2,stud-3', 'stud-[1,3-4]' -> node names (no scontrol
    on Eden compute nodes)."""
    out: list[str] = []
    for part in re.findall(r"[^,\[]+(?:\[[^\]]*\])?", s):
        part = part.strip(",")
        m = re.fullmatch(r"(.*)\[([^\]]*)\]", part)
        if not m:
            if part:
                out.append(part)
            continue
        pre, body = m.groups()
        for rng in body.split(","):
            a, _, b = rng.partition("-")
            if b:
                width = len(a)
                out += [f"{pre}{i:0{width}d}" for i in range(int(a), int(b) + 1)]
            else:
                out.append(pre + a)
    return out


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(3)}")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


class Board:
    def __init__(self, root: Path, repo: Path | None = None) -> None:
        self.root = Path(root)
        self.repo = Path(repo) if repo else self.root.parent.parent
        self._bad_config: set[tuple[str, str]] = set()
        for d in ("tasks", "state", "locks", "logs", "failed", "launch", "run"):
            (self.root / d).mkdir(parents=True, exist_ok=True)

    # -- config / events ---------------------------------------------------
    def config(self) -> dict[str, str]:
        """DEFAULT_CONFIG updated from config.env. A number setting that does not
        parse keeps its default (one event per bad value): workers re-read this
        every poll, and a typo must not crash every running job (2075930)."""
        cfg = dict(DEFAULT_CONFIG)
        p = self.root / "config.env"
        if p.exists():
            cfg.update(parse_config(p.read_text()))
        for k, d in DEFAULT_CONFIG.items():
            if _is_number(d) and not _is_number(cfg[k]):
                if (k, cfg[k]) not in self._bad_config:
                    self._bad_config.add((k, cfg[k]))
                    self.event(f"config.env: {k}={cfg[k]!r} is not a number; using {d}")
                cfg[k] = d
        return cfg

    def event(self, msg: str, **who: Any) -> None:
        tag = " ".join(f"{k}={v}" for k, v in who.items() if v not in (None, ""))
        line = f"{time.strftime('%F %T')} {tag} {msg}".replace("  ", " ")
        with open(self.root / "events.log", "a") as f:
            f.write(line.rstrip() + "\n")

    def tail_events(self, n: int) -> list[str]:
        p = self.root / "events.log"
        if not p.exists():
            return []
        with open(p, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 200 * n))
            return f.read().decode(errors="replace").splitlines()[-n:]

    # -- tasks / state -----------------------------------------------------
    def load_tasks(self) -> tuple[dict[str, Task], dict[str, str]]:
        tasks: dict[str, Task] = {}
        errors: dict[str, str] = {}
        for p in sorted((self.root / "tasks").glob("*.json")):
            try:
                t = parse_task(json.loads(p.read_text()))
                if t.id != p.stem:
                    raise ValueError(f"id {t.id!r} != file name {p.stem!r}")
                tasks[t.id] = t
            except (ValueError, OSError, TypeError) as e:
                errors[p.name] = str(e)
        return tasks, errors

    def state(self, tid: str) -> State:
        """Missing or corrupt file = fresh state. A read error (EIO, ESTALE) is
        raised: taken as "open" it would run a done task again."""
        p = self.root / "state" / f"{tid}.json"
        try:
            text = p.read_text()
        except FileNotFoundError:
            return State()
        try:
            d = json.loads(text)
            return State(
                status=d.get("status", "open")
                if d.get("status") in STATUSES
                else "open",
                attempts=int(d.get("attempts", 0)),
                not_before=float(d.get("not_before", 0.0)),
                history=list(d.get("history", []))[-20:],
            )
        except (ValueError, TypeError, AttributeError):
            return State()

    def defer(self, tid: str, seconds: float) -> None:
        """Not ready for this long (no attempt used)."""
        st = self.state(tid)
        st.not_before = max(st.not_before, time.time() + seconds)
        self.save_state(tid, st)

    def save_state(self, tid: str, st: State) -> None:
        st.history = st.history[-20:]
        write_json_atomic(self.root / "state" / f"{tid}.json", asdict(st))

    def exists(self, rel: str) -> bool:
        return (self.repo / rel).exists()

    # -- locks -------------------------------------------------------------
    def lock_dir(self, tid: str) -> Path:
        return self.root / "locks" / tid

    def lock_info(self, tid: str) -> tuple[dict[str, Any], float] | None:
        """(owner, heartbeat age s) or None when unlocked."""
        d = self.lock_dir(tid)
        try:
            owner = json.loads((d / "owner.json").read_text())
        except (OSError, ValueError):
            owner = {}
        try:
            hb = max(
                (
                    p.stat().st_mtime
                    for p in (d / "heartbeat", d / "owner.json", d)
                    if p.exists()
                ),
                default=None,
            )
        except OSError:
            hb = None
        if hb is None:
            return None
        return owner, time.time() - hb

    def acquire(self, tid: str, owner: dict[str, Any], stale_s: float) -> str | None:
        """Atomic mkdir lock; takes over a lock whose heartbeat is older than
        stale_s. Returns the owner token, or None when someone else holds it."""
        d = self.lock_dir(tid)
        token = secrets.token_hex(8)
        for _ in range(2):
            try:
                d.mkdir()
            except FileExistsError:
                info = self.lock_info(tid)
                if info is None or info[1] <= stale_s:
                    return None
                trash = d.with_name(f".stale-{tid}-{token}")
                try:
                    os.rename(d, trash)  # only one contender wins the rename
                except OSError:
                    return None
                self.event(f"stale lock of {tid} taken over (owner {info[0]})")
                shutil.rmtree(trash, ignore_errors=True)
                continue
            try:
                write_json_atomic(d / "owner.json", {**owner, "token": token})
                (d / "heartbeat").touch()
            except OSError:  # quota / hiccup: no half-made lock left behind
                shutil.rmtree(d, ignore_errors=True)
                raise
            return token
        return None

    def heartbeat(self, tid: str) -> None:
        with contextlib.suppress(OSError):
            (self.lock_dir(tid) / "heartbeat").touch()

    def release(self, tid: str, token: str) -> None:
        d = self.lock_dir(tid)
        try:
            owner = json.loads((d / "owner.json").read_text())
        except (OSError, ValueError):
            return
        if owner.get("token") == token:
            trash = d.with_name(f".rel-{tid}-{token}")
            try:
                os.rename(d, trash)
            except OSError:
                return
            shutil.rmtree(trash, ignore_errors=True)

    # -- status ------------------------------------------------------------
    def status_of(
        self, t: Task, now: float | None = None, stale_s: float | None = None
    ) -> tuple[str, str]:
        """ready | blocked | cooldown | running | parked | done | cancelled."""
        now = time.time() if now is None else now
        if stale_s is None:
            stale_s = float(self.config()["LOCK_STALE_S"])
        st = self.state(t.id)
        if st.status == "cancelled":
            return "cancelled", ""
        if st.status == "done" or (t.done_marker and self.exists(t.done_marker)):
            return "done", ""
        if st.status == "parked":
            return "parked", f"after {st.attempts} attempts"
        info = self.lock_info(t.id)
        if info is not None and info[1] <= stale_s:
            o = info[0]
            return "running", f"job {o.get('job', '?')} {o.get('node', '?')}"
        missing = [r for r in t.requires if not self.exists(r)]
        if missing:
            return "blocked", f"needs {missing[0]}"
        if st.not_before > now:
            return "cooldown", f"{int(st.not_before - now)}s"
        return "ready", ""

    def record(
        self,
        t: Task,
        rc: int,
        *,
        interrupted: bool,
        ran_s: float,
        who: dict[str, Any],
        log: str = "",
        reason: str = "",
    ) -> str:
        """Update state after an attempt; returns the outcome:
        done | partial (exit 0, done_marker missing) | interrupted | retry |
        parked | cancelled."""
        st = self.state(t.id)
        if st.status == "cancelled":
            outcome = "cancelled"
        elif interrupted:
            outcome = "interrupted"
        elif rc == 0 and (not t.done_marker or self.exists(t.done_marker)):
            outcome, st.status = "done", "done"
        elif rc == 0 or rc == 75:  # 75 = EX_TEMPFAIL: "not now", no attempt used
            outcome = "partial"
            st.not_before = time.time() + t.cooldown_min * 60
        else:
            st.attempts += 1
            if st.attempts > t.retries:
                outcome, st.status = "parked", "parked"
            else:
                outcome = "retry"
                st.not_before = time.time() + float(self.config()["RETRY_DELAY_S"])
        if outcome in ("interrupted", "partial") and ran_s < 300:
            st.not_before = max(st.not_before, time.time() + t.cooldown_min * 60)
        st.history.append(
            {
                "t": time.strftime("%F %T"),
                "rc": rc,
                "outcome": outcome,
                "ran_s": round(ran_s),
                "reason": reason,
                **{k: v for k, v in who.items() if k in ("job", "node", "lane")},
            }
        )
        self.save_state(t.id, st)
        if outcome == "parked":
            tail = ""
            if log:
                try:
                    with open(log, "rb") as f:
                        f.seek(0, 2)
                        f.seek(max(0, f.tell() - 6000))
                        tail = f.read().decode(errors="replace")
                except OSError:
                    pass
            (self.root / "failed" / f"{t.id}.txt").write_text(
                f"parked {time.strftime('%F %T')} after {st.attempts} failed "
                f"attempts; last rc={rc} {reason}\nlog: {log}\n--- log tail ---\n"
                f"{tail}\n--- release after a fix: jobs/worker/qctl.sh release "
                f"{t.id}\n"
            )
        return outcome

    def statuses(self, tasks: dict[str, Task]) -> dict[str, tuple[str, str]]:
        now, stale = time.time(), float(self.config()["LOCK_STALE_S"])
        return {tid: self.status_of(t, now, stale) for tid, t in tasks.items()}

    def ready(self, tasks: dict[str, Task]) -> list[Task]:
        st = self.statuses(tasks)
        return [t for t in tasks.values() if st[t.id][0] == "ready"]

    def last_outcome(self, tid: str) -> str:
        h = self.state(tid).history
        return str(h[-1].get("outcome", "")) if h else ""


def host() -> str:
    return socket.gethostname().split(".")[0]
