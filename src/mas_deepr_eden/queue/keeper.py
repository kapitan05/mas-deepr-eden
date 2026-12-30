"""Login-node keeper (cron, every minute, under flock: jobs/worker/keeper.sh).

Each tick, for every board (runs/queue, test boards runs/queue-test-*):
  1. launch requests (launch/*.json, written by W4 workers): when the job is
     RUNNING, start `srun --jobid=J --overlap ...` detached (compute nodes have
     no srun and no node-to-node ssh), mark .started; the srun's exit code goes
     to .rc. Requests of ended jobs / older than LAUNCH_TIMEOUT_S -> .expired.
  2. every POOL_EVERY_S: keep POOL_<shape> PENDING workers per shape (main board
     only). A job counts as gone only when squeue AND sacct agree (squeue blips).
  3. every BOARD_EVERY_S: BOARD.txt (workers, tasks, launches, recent events).
  4. chains (<board>/chains.txt, one group of job ids per line): when a member
     runs on node N, pin the group's pending members to N (ReqNodeList; edits
     keep queue age). A relay (SFT copies) then never runs two members at once
     (the 2nd would see the run lock and exit) and the next member inherits N
     the moment the previous one ends. Pending members pinned to a node that
     is down/drained while no member runs are unpinned.
  5. parked workers (ARM_ENABLE=1): pending wk-* jobs with nice >= PARK_NICE
     keep their queue age without starting; one is un-parked (nice 0) when
     its shape is needed, after the rule held ARM_CONFIRM_S (squeue blips):
       continuity  an ARM_CONTINUE task (SFT, a GRPO stage) runs in a job with
                   < ARM_LEAD_MIN left and no armed or longer-running job of
                   its shape exists; or it is ready ARM_READY_S with no taker
       start       a file of ARM_W4_WHEN exists (SFT TRAIN_DONE) and W4 work
                   remains, no W4 job armed or running
       W1          regular W1 tasks (priority >= ARM_W1_MIN_PRIO) ready
                   ARM_READY_S; at most ARM_W1_MAX W1 jobs armed + running
     W4_WAITING is touched while an armed W4 job is pending: idle lanes of
     other jobs then exit at once, so the node goes to it.
  6. FINAL_FALLBACK (user 12-30): the SFT model GRPO starts from never waits
     for a human: tracking task failed/parked or past its deadline after
     TRAIN_DONE -> select_final --fallback (epoch 5 unless fully tracked).
Stdlib only (system python3 on the login node).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mas_deepr_eden.queue.board import SHAPES, Board, write_json_atomic

Runner = Callable[[list[str], float], tuple[int, str]]
FINAL = (
    "COMPLETED",
    "FAILED",
    "CANCELLED",
    "TIMEOUT",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "BOOT_FAIL",
    "DEADLINE",
)


def run(argv: list[str], timeout: float = 60) -> tuple[int, str]:
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        return 124, str(e)


def job_state(job: str, runner: Runner = run) -> str | None:
    """RUNNING / PENDING / a final state; None when Slurm gave no answer."""
    rc, out = runner(["squeue", "-h", "-j", job, "-o", "%T"], 60)
    s = out.strip().split("\n")[0].strip() if rc == 0 else ""
    if s:
        return s
    rc, out = runner(["sacct", "-n", "-X", "-j", job, "-o", "State"], 60)
    s = out.strip().split("\n")[0].strip().split(" ")[0] if rc == 0 else ""
    return s or None


def srun_argv(req: dict[str, Any], worker_sh: str) -> list[str]:
    nodes = [str(n) for n in req["nodes"]]
    n = len(nodes)
    argv = [
        "srun",
        f"--jobid={req['job']}",
        "--overlap",
        f"-N{n}",
        f"-n{n}",
        "--ntasks-per-node=1",
        "-w",
        ",".join(nodes),
        f"-c{int(req['cpus'])}",
        f"--mem={int(req['mem_mb'])}",
        "-J",
        f"wk-{req['kind']}",
    ]
    if int(req["gpus"]):
        argv.append(f"--gres=gpu:rtx6000:{int(req['gpus'])}")
    argv += ["bash", worker_sh, str(req["kind"])]
    if req["kind"] == "lane":
        argv += ["--lane", str(req.get("lane", 1))]
    elif req["kind"] == "multi":
        argv += [
            "--task",
            str(req["task"]),
            "--run-dir",
            str(req["run_dir"]),
            "--master-ip",
            str(req["master_ip"]),
            "--nodes",
            ",".join(nodes),
        ]
    else:
        raise ValueError(f"unknown launch kind {req['kind']!r}")
    return argv


def launch_detached(
    argv: list[str], log: Path, rc_file: Path, env: dict[str, str]
) -> int:
    script = (
        'exec >>"$0" 2>&1 </dev/null; echo "$(date +%F\\ %T) $*"; '
        '"${@:2}"; echo $? > "$1"'
    )
    p = subprocess.Popen(
        ["bash", "-c", script, str(log), str(rc_file), *argv],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return p.pid


def process_launches(b: Board, runner: Runner = run, now: float | None = None) -> int:
    now = time.time() if now is None else now
    cfg = b.config()
    n = 0
    for p in sorted((b.root / "launch").glob("*.json")):
        done = [p.with_suffix(s) for s in (".started", ".expired", ".cancel")]
        if any(d.exists() for d in done):
            continue
        try:
            req = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        st = job_state(str(req["job"]), runner)
        age = now - float(req.get("created", now))
        if st == "RUNNING":
            env = dict(os.environ)
            env.update(
                {
                    "BOARD": str(b.root),
                    "REPO": str(b.repo),
                    "WK_REV": str(req.get("rev", "")),
                }
            )
            if "fake_gpus" in req:
                env["FAKE_GPUS"] = str(req["fake_gpus"])
            worker_sh = str(b.repo / "jobs" / "worker" / "worker.sh")
            argv = srun_argv(req, worker_sh)
            log = b.repo / "logs" / f"wk-{req['kind']}-{req['job']}.out"
            log.parent.mkdir(parents=True, exist_ok=True)
            pid = launch_detached(argv, log, p.with_suffix(".rc"), env)
            write_json_atomic(
                p.with_suffix(".started"), {"pid": pid, "t": now, "argv": argv}
            )
            b.event(
                f"keeper: launched {p.name} ({req['kind']} on "
                f"{','.join(req['nodes'])}) pid={pid}"
            )
            n += 1
        elif (st is not None and st.split(" ")[0] in FINAL) or age > float(
            cfg["LAUNCH_TIMEOUT_S"]
        ):
            p.with_suffix(".expired").write_text(f"{st} age={age:.0f}s\n")
            b.event(f"keeper: expired {p.name} (job {st}, age {age:.0f}s)")
    return n


def worker_jobs(runner: Runner = run) -> dict[str, list[tuple[str, str, str]]] | None:
    """{shape: [(job, name, state)]} of our wk-* jobs (not wk-test*), None on a
    Slurm hiccup. Pending jobs must show in squeue AND sacct to be missed."""
    user = os.environ.get("USER", "")
    rc, out = runner(["squeue", "-h", "-u", user, "-o", "%i|%j|%T"], 60)
    if rc != 0:
        return None
    rc2, out2 = runner(
        [
            "sacct",
            "-n",
            "-X",
            "-P",
            "-u",
            user,
            "-s",
            "PD,R",
            "-S",
            "now-8days",
            "-o",
            "JobID,JobName,State",
        ],
        60,
    )
    if rc2 != 0:
        return None
    seen: dict[str, tuple[str, str, str]] = {}
    for line in out.splitlines() + out2.splitlines():
        parts = line.strip().split("|")
        if (
            len(parts) < 3
            or not parts[1].startswith("wk-")
            or parts[1].startswith("wk-test")
        ):
            continue
        seen.setdefault(parts[0], (parts[0], parts[1], parts[2].split(" ")[0]))
    by: dict[str, list[tuple[str, str, str]]] = {s: [] for s in SHAPES}
    for job, name, state in seen.values():
        shape = name.split("-")[1].upper() if name.count("-") >= 2 else ""
        if shape in by:
            by[shape].append((job, name, state))
    return by


def top_up(b: Board, runner: Runner = run) -> list[str]:
    cfg = b.config()
    targets = {s: int(cfg.get(f"POOL_{s}", "0") or 0) for s in SHAPES}
    if not any(targets.values()):
        return []
    jobs = worker_jobs(runner)
    if jobs is None:
        return []
    submitted = []
    for shape, target in targets.items():
        pending = sum(1 for _, _, st in jobs[shape] if st == "PENDING")
        if pending < target:  # one per shape per tick: a bug can't flood the queue
            rc, out = runner(
                ["bash", str(b.repo / "jobs" / "worker" / "submit.sh"), shape], 120
            )
            jid = out.strip().splitlines()[-1] if out.strip() else "?"
            b.event(
                f"keeper: top-up {shape} ({pending}/{target} pending): "
                f"submit rc={rc} {jid}"
            )
            submitted.append(shape)
    return submitted


CHAIN_FILE = "chains.txt"
ACTIVE = ("RUNNING", "COMPLETING")
BAD_NODE = ("down", "drain", "fail", "maint", "reboot", "unk", "not_resp", "inval")


def read_chains(path: Path) -> list[list[str]]:
    """Groups of >= 2 job ids, one group per line; '#' starts a comment."""
    try:
        text = path.read_text()
    except OSError:
        return []
    groups = []
    for line in text.splitlines():
        ids = [x for x in line.split("#", 1)[0].split() if x.isdigit()]
        if len(ids) >= 2:
            groups.append(ids)
    return groups


def our_jobs(runner: Runner = run) -> dict[str, tuple[str, str, str]] | None:
    """{job: (state, nodes, requested nodes)} from one squeue; None on failure."""
    user = os.environ.get("USER", "")
    rc, out = runner(["squeue", "-h", "-u", user, "-o", "%i|%T|%N|%n"], 60)
    if rc != 0:
        return None
    jobs = {}
    for line in out.splitlines():
        p = line.strip().split("|")
        if len(p) >= 4 and p[0].isdigit():
            jobs[p[0]] = (p[1].split(" ")[0], p[2].strip(), p[3].strip())
    return jobs


def bad_nodes(nodes: set[str], runner: Runner = run) -> set[str] | None:
    """The members of `nodes` (node expressions) with a down/drained node."""
    bad = set()
    for expr in sorted(nodes):
        rc, out = runner(["sinfo", "-h", "-N", "-n", expr, "-o", "%N|%T"], 60)
        if rc != 0 or not out.strip():
            return None  # no answer: change nothing
        states = [ln.split("|")[-1].strip().lower() for ln in out.splitlines()]
        if any(s.startswith(BAD_NODE) for s in states):
            bad.add(expr)
    return bad


def pin_chains(b: Board, runner: Runner = run) -> list[tuple[str, str]]:
    """Apply chains.txt; returns [(job, new ReqNodeList)] for the changes."""
    groups = read_chains(b.root / CHAIN_FILE)
    if not groups:
        return []
    jobs = our_jobs(runner)
    if jobs is None:
        return []
    changes: list[tuple[str, str]] = []
    for g in groups:
        live = [(j, jobs[j]) for j in g if j in jobs]
        active = [(j, s) for j, s in live if s[0] in ACTIVE and s[1]]
        pending = [(j, s) for j, s in live if s[0] == "PENDING"]
        if active:
            lead, (_, node, _) = active[0]
            if len(active) > 1:
                b.event(
                    "keeper: chain "
                    + " ".join(g)
                    + ": several members active at once: "
                    + ", ".join(f"{j}@{s[1]}" for j, s in active)
                )
            for j, s in pending:
                if s[2] == node:
                    continue
                rc, _ = runner(
                    ["scontrol", "update", f"JobId={j}", f"ReqNodeList={node}"], 60
                )
                b.event(f"keeper: chain pin {j} -> {node} (follows {lead}) rc={rc}")
                if rc == 0:
                    changes.append((j, node))
            continue
        pinned = {s[2] for _, s in pending if s[2]}
        if not pinned:
            continue
        bad = bad_nodes(pinned, runner)
        if not bad:
            continue
        for j, s in pending:
            if s[2] in bad:
                rc, _ = runner(["scontrol", "update", f"JobId={j}", "ReqNodeList="], 60)
                b.event(
                    f"keeper: chain unpin {j} (pinned node {s[2]} is down/drained, "
                    f"no member running) rc={rc}"
                )
                if rc == 0:
                    changes.append((j, ""))
    return changes


def chain_lines(b: Board, runner: Runner = run) -> list[str]:
    groups = read_chains(b.root / CHAIN_FILE)
    if not groups:
        return []
    jobs = our_jobs(runner) or {}
    lines = ["", "CHAINS (job state node|pin)"]
    for g in groups:
        cells = []
        for j in g:
            st, node, req = jobs.get(j, ("gone", "", ""))
            cells.append(f"{j} {st} {node or ('pin ' + req if req else '-')}")
        lines.append("  " + "  ->  ".join(cells))
    return lines


def write_board(b: Board, runner: Runner = run) -> None:
    user = os.environ.get("USER", "")
    rc, out = runner(["squeue", "-h", "-u", user, "-o", "%i|%j|%T|%N|%Q|%L|%R|%y"], 60)
    lines = [f"Eden task board {time.strftime('%F %T')}  ({b.root})", "", "WORKERS"]
    rows = [r.split("|") for r in out.splitlines() if "|wk-" in r] if rc == 0 else []
    lines += [
        f"  {r[0]:>9} {r[1]:<24} {r[2]:<9} {r[3] or r[6]:<14} "
        f"prio {r[4]:>7} left {r[5]}"
        + (" PARKED" if len(r) > 7 and r[7].strip() not in ("", "0") else "")
        for r in rows
    ] or ["  (none)" if rc == 0 else "  (squeue failed)"]
    tasks, errors = b.load_tasks()
    st = b.statuses(tasks)
    lines += ["", "TASKS (id shape prio status detail)"]
    order = sorted(
        tasks.values(),
        key=lambda t: (st[t.id][0] in ("done", "cancelled"), -t.priority, t.id),
    )
    for t in order:
        s, d = st[t.id]
        lines.append(f"  {t.id:<32} {t.shape:<4} {t.priority:>5} {s:<9} {d}")
    lines += [f"  INVALID {k}: {v}" for k, v in errors.items()]
    lines += chain_lines(b, runner)
    waiting = [
        p.name
        for p in (b.root / "launch").glob("*.json")
        if not any(
            p.with_suffix(s).exists() for s in (".started", ".expired", ".cancel")
        )
    ]
    lines += [
        "",
        f"LAUNCH REQUESTS waiting: {', '.join(waiting) or 'none'}",
        "",
        "EVENTS",
    ]
    lines += ["  " + e for e in b.tail_events(20)]
    tmp = b.root / ".BOARD.txt.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, b.root / "BOARD.txt")


def left_s(text: str) -> float | None:
    """squeue %L ('1-02:03:04', '23:50:00', '45:00', '30') -> seconds."""
    s = text.strip()
    if not s or not s[0].isdigit():
        return None
    days = 0
    if "-" in s:
        d, s = s.split("-", 1)
        days = int(d)
    try:
        parts = [int(x) for x in s.split(":")]
    except ValueError:
        return None
    parts = [0] * (3 - len(parts)) + parts[-3:]
    return float(days * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2])


def worker_states(runner: Runner = run) -> list[dict[str, Any]] | None:
    """Our wk-* jobs (not wk-test*): id, name, shape, state, nice, left (s)."""
    user = os.environ.get("USER", "")
    rc, out = runner(["squeue", "-h", "-u", user, "-o", "%i|%j|%T|%y|%L"], 60)
    if rc != 0:
        return None
    jobs = []
    for line in out.splitlines():
        p = [x.strip() for x in line.split("|")]
        if len(p) < 5 or not p[0].isdigit() or not p[1].startswith("wk-"):
            continue
        if p[1].startswith("wk-test") or p[1].count("-") < 2:
            continue
        shape = p[1].split("-")[1].upper()
        try:
            nice = int(p[3])
        except ValueError:
            continue
        if shape in SHAPES:
            jobs.append(
                {
                    "id": p[0],
                    "name": p[1],
                    "shape": shape,
                    "state": p[2].split(" ")[0],
                    "nice": nice,
                    "left": left_s(p[4]),
                }
            )
    return jobs


def _csv(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def arm_wants(b: Board, jobs: list[dict[str, Any]]) -> dict[str, tuple[str, float]]:
    """{shape: (reason, confirm seconds)} the parked-worker rules ask for now."""
    cfg = b.config()
    park = int(float(cfg["PARK_NICE"]))
    lead = float(cfg["ARM_LEAD_MIN"]) * 60
    confirm, ready_s = float(cfg["ARM_CONFIRM_S"]), float(cfg["ARM_READY_S"])

    def of(shape: str, pending: bool | None = None) -> list[dict[str, Any]]:
        out = []
        for j in jobs:
            if j["shape"] != shape:
                continue
            active = pending is None and j["state"] in ACTIVE
            if active or (pending and j["state"] == "PENDING" and j["nice"] < park):
                out.append(j)
        return out

    by_id = {j["id"]: j for j in jobs}
    tasks, _ = b.load_tasks()
    st = b.statuses(tasks)
    wants: dict[str, tuple[str, float]] = {}
    for tid in _csv(cfg["ARM_CONTINUE"]):
        t = tasks.get(tid)
        if t is None:
            continue
        status = st[tid][0]
        shape, armed, running = t.shape, of(t.shape, True), of(t.shape)
        if status == "running":
            info = b.lock_info(tid)
            j = by_id.get(str(info[0].get("job"))) if info else None
            if j is None or j["left"] is None or j["left"] > lead or armed:
                continue
            if any(
                r["id"] != j["id"] and (r["left"] or 0) > j["left"] + 1800
                for r in running
            ):
                continue
            why = f"{tid} runs in {j['id']} ({int(j['left'] // 60)} min left)"
            wants.setdefault(shape, (why, confirm))
        elif status == "ready" and not armed:
            wants.setdefault(shape, (f"{tid} ready, no taker", ready_s))
    w4_left = any(
        t.shape == "W4" and not t.filler and st[t.id][0] not in ("done", "cancelled")
        for t in tasks.values()
    )
    hit = [f for f in _csv(cfg["ARM_W4_WHEN"]) if b.exists(f)]
    if hit and w4_left and not of("W4", True) and not of("W4"):
        wants.setdefault("W4", (f"{hit[0]} exists, W4 work left", confirm))
    w1 = [
        t
        for t in tasks.values()
        if t.shape == "W1"
        and not t.filler
        and st[t.id][0] == "ready"
        and t.priority >= float(cfg["ARM_W1_MIN_PRIO"])
    ]
    if w1 and len(of("W1", True)) + len(of("W1")) < int(float(cfg["ARM_W1_MAX"])):
        wants.setdefault("W1", (f"{len(w1)} W1 tasks ready ({w1[0].id})", ready_s))
    return wants


def arm_jobs(b: Board, runner: Runner = run, now: float | None = None) -> list[str]:
    """Un-park (nice 0) one parked worker per shape the rules ask for."""
    cfg = b.config()
    flag = b.root / "W4_WAITING"
    if cfg["ARM_ENABLE"] != "1":
        flag.unlink(missing_ok=True)
        return []
    now = time.time() if now is None else now
    jobs = worker_states(runner)
    if not jobs:  # Slurm hiccup, or an empty answer that must not read as "none armed"
        return []
    park = int(float(cfg["PARK_NICE"]))
    wants = arm_wants(b, jobs)
    intent_p = b.root / ".arm-intent.json"
    try:
        prev = json.loads(intent_p.read_text())
    except (OSError, ValueError):
        prev = {}
    intent: dict[str, float] = {}
    armed: list[str] = []
    for shape, (why, wait) in sorted(wants.items()):
        parked = sorted(
            (
                j
                for j in jobs
                if j["shape"] == shape and j["state"] == "PENDING" and j["nice"] >= park
            ),
            key=lambda j: int(j["id"]),
        )
        if not parked:
            last = float(prev.get(f"none-{shape}", 0))
            intent[f"none-{shape}"] = last if now - last < 3600 else now
            if now - last >= 3600:
                b.event(
                    f"keeper: {shape} needed ({why}) but no parked {shape} job left"
                )
            continue
        first = float(prev.get(shape, now))
        intent[shape] = first
        if now - first < wait:
            continue
        j = parked[0]  # oldest = most queue age
        rc, _ = runner(["scontrol", "update", f"jobid={j['id']}", "nice=0"], 60)
        b.event(f"keeper: armed {j['id']} ({j['name']}) rc={rc}: {why}")
        if rc == 0:
            armed.append(j["id"])
            intent.pop(shape, None)
            j["nice"] = 0
    write_json_atomic(intent_p, intent)
    if any(
        j["shape"] == "W4" and j["state"] == "PENDING" and j["nice"] < park
        for j in jobs
    ):
        flag.touch()
    else:
        flag.unlink(missing_ok=True)
    return armed


def final_fallback(b: Board, now: float | None = None) -> list[str]:
    """FINAL_FALLBACK entries run_dir:task:minutes (board.DEFAULT_CONFIG): write
    run_dir/FINAL_MODEL via select_final --fallback when TRAIN_DONE exists, no
    FINAL_MODEL does, and the tracking task is parked / cancelled / missing /
    done (its select failed), or TRAIN_DONE is older than `minutes`. A failed
    try (no READY export) is retried every 30 min. Returns the run dirs written."""
    entries = _csv(b.config().get("FINAL_FALLBACK", ""))
    if not entries:
        return []
    now = time.time() if now is None else now
    tasks, _ = b.load_tasks()
    st = b.statuses(tasks)
    seen_p = b.root / ".final-fallback.json"
    try:
        seen = json.loads(seen_p.read_text())
    except (OSError, ValueError):
        seen = {}
    written: list[str] = []
    for entry in entries:
        parts = entry.split(":")
        if len(parts) != 3 or not parts[2].replace(".", "", 1).isdigit():
            continue
        run_rel, tid, minutes = parts
        run = b.repo / run_rel
        done = run / "TRAIN_DONE"
        if not done.exists() or (run / "FINAL_MODEL").exists():
            continue
        s = st[tid][0] if tid in tasks else "missing"
        age = now - done.stat().st_mtime
        if s in ("parked", "cancelled", "missing"):
            why = f"{tid} {s}"
        elif s == "done":
            why = f"{tid} done without FINAL_MODEL"
        elif age >= float(minutes) * 60:
            why = f"no FINAL_MODEL {age / 60:.0f} min after TRAIN_DONE ({tid} {s})"
        else:
            continue
        if now - float(seen.get(run_rel, 0)) < 1800:
            continue
        seen[run_rel] = now
        from mas_deepr_eden.sft import select_final

        out = io.StringIO()
        argv = ["--run-dir", run_rel, "--repo", str(b.repo), "--fallback"]
        with contextlib.redirect_stdout(out):
            try:
                rc = select_final.main([*argv, "--reason", f"keeper: {why}"])
            except Exception as e:  # never break the keeper tick
                rc = 1
                print(repr(e))
        report = " ".join(out.getvalue().split())[:400]
        b.event(f"keeper: FINAL_MODEL fallback for {run_rel} ({why}): rc={rc} {report}")
        if rc == 0:
            written.append(run_rel)
        write_json_atomic(seen_p, seen)
    return written


def due(b: Board, name: str, every_s: float, now: float) -> bool:
    p = b.root / f".keeper-{name}"
    try:
        if now - p.stat().st_mtime < every_s:
            return False
    except OSError:
        pass
    p.touch()
    return True


def tick(repo: Path, runner: Runner = run) -> None:
    now = time.time()
    for root in sorted((repo / "runs").glob("queue*")):
        name = root.name
        if not (root / "tasks").is_dir():
            continue
        b = Board(root, repo)
        cfg = b.config()
        process_launches(b, runner, now)
        pin_chains(b, runner)
        if name == "queue":
            try:  # never let the parked-worker rules break launches / BOARD.txt
                arm_jobs(b, runner, now)
            except Exception as e:
                print(time.strftime("%F %T"), "keeper: arm_jobs error:", repr(e))
            try:
                final_fallback(b, now)
            except Exception as e:
                print(time.strftime("%F %T"), "keeper: final_fallback error:", repr(e))
        if name == "queue" and due(b, "pool", float(cfg["POOL_EVERY_S"]), now):
            top_up(b, runner)
        if due(b, "board", float(cfg["BOARD_EVERY_S"]), now):
            write_board(b, runner)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    repo = Path(os.environ.get("REPO", str(Path.home() / "mas-deepr-eden")))
    if argv[:1] == ["arm-plan"]:  # dry run of the parked-worker rules, live queue
        jobs = worker_states()
        b = Board(repo / "runs" / "queue", repo)
        if jobs is None:
            print("squeue failed")
            return 1
        park = int(float(b.config()["PARK_NICE"]))
        for j in sorted(jobs, key=lambda j: int(j["id"])):
            tag = "parked" if j["state"] == "PENDING" and j["nice"] >= park else ""
            print(f"{j['id']} {j['name']} {j['state']} nice={j['nice']} {tag}")
        print("wants:", arm_wants(b, jobs) or "nothing")
        return 0
    if argv[:1] == ["board"]:
        write_board(
            Board(repo / "runs" / (argv[1] if len(argv) > 1 else "queue"), repo)
        )
        return 0
    tick(repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
