"""qctl: manage the Eden task board (on Eden: jobs/worker/qctl.sh ...).

add FILE.json... [--replace]   validate (pydantic) and put tasks on the board
list [--all]                   tasks with live status (done/cancelled hidden)
show ID                        spec, state, lock, last attempts, parked reason
release ID                     parked/cooled-down task -> ready (after a fix)
cancel ID                      never run again; a running attempt is stopped
edit ID key=value...           change fields (value parsed as JSON if it can be)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from pydantic import ValidationError

from mas_deepr_eden.queue.board import Board, parse_task, write_json_atomic
from mas_deepr_eden.queue.schema import TaskSpec


def _board(path: str | None) -> Board:
    root = Path(
        path or os.environ.get("BOARD") or Path.home() / "mas-deepr-eden/runs/queue"
    )
    return Board(root)


def _validate(d: object) -> TaskSpec:
    spec = TaskSpec.model_validate(d)
    parse_task(spec.model_dump())  # the workers' parser must accept it too
    return spec


def cmd_add(b: Board, files: list[str], replace: bool) -> int:
    rc = 0
    for f in files:
        try:
            spec = _validate(json.loads(Path(f).read_text()))
        except (ValidationError, ValueError, OSError) as e:
            print(f"{f}: INVALID\n{e}", file=sys.stderr)
            rc = 1
            continue
        dst = b.root / "tasks" / f"{spec.id}.json"
        if dst.exists() and not replace:
            print(f"{spec.id}: exists (use --replace)", file=sys.stderr)
            rc = 1
            continue
        write_json_atomic(dst, spec.model_dump())
        b.event(
            f"qctl: task {spec.id} {'replaced' if replace else 'added'} "
            f"({spec.shape}, prio {spec.priority})"
        )
        print(f"{spec.id}: ok")
    return rc


def cmd_list(b: Board, show_all: bool) -> int:
    tasks, errors = b.load_tasks()
    st = b.statuses(tasks)
    for t in sorted(tasks.values(), key=lambda t: (-t.priority, t.id)):
        s, d = st[t.id]
        if not show_all and s in ("done", "cancelled"):
            continue
        prof = t.profile or "-"
        print(f"{t.id:<32} {t.shape:<4} {t.priority:>5} {s:<9} {prof:<18} {d}")
    for k, v in errors.items():
        print(f"INVALID {k}: {v}")
    return 0


def cmd_show(b: Board, tid: str) -> int:
    tasks, _ = b.load_tasks()
    if tid not in tasks:
        print(f"no task {tid}", file=sys.stderr)
        return 1
    t = tasks[tid]
    print(json.dumps(t.to_json(), indent=1))
    print("status:", *b.status_of(t))
    st = b.state(tid)
    print(f"state: {st.status} attempts={st.attempts}")
    for h in st.history[-5:]:
        print("  ", json.dumps(h))
    info = b.lock_info(tid)
    if info:
        print(f"lock: {info[0]} heartbeat {info[1]:.0f}s ago")
    failed = b.root / "failed" / f"{tid}.txt"
    if failed.exists():
        print(failed.read_text()[-3000:])
    return 0


def cmd_release(b: Board, tid: str) -> int:
    st = b.state(tid)
    if st.status == "done":
        print(f"{tid} is done; nothing to release", file=sys.stderr)
        return 1
    st.status, st.attempts, st.not_before = "open", 0, 0.0
    b.save_state(tid, st)
    (b.root / "failed" / f"{tid}.txt").unlink(missing_ok=True)
    b.event(f"qctl: released {tid}")
    print(f"{tid}: released")
    return 0


def cmd_cancel(b: Board, tid: str) -> int:
    st = b.state(tid)
    st.status = "cancelled"
    b.save_state(tid, st)
    b.event(f"qctl: cancelled {tid}")
    print(f"{tid}: cancelled")
    return 0


def cmd_edit(b: Board, tid: str, pairs: list[str]) -> int:
    p = b.root / "tasks" / f"{tid}.json"
    if not p.exists():
        print(f"no task {tid}", file=sys.stderr)
        return 1
    d = json.loads(p.read_text())
    for kv in pairs:
        k, sep, v = kv.partition("=")
        if not sep:
            print(f"bad pair {kv!r} (key=value)", file=sys.stderr)
            return 1
        try:
            d[k] = json.loads(v)
        except ValueError:
            d[k] = v
    try:
        spec = _validate(d)
    except (ValidationError, ValueError) as e:
        print(f"INVALID\n{e}", file=sys.stderr)
        return 1
    if spec.id != tid:
        print("id cannot change", file=sys.stderr)
        return 1
    write_json_atomic(p, spec.model_dump())
    b.event(f"qctl: edited {tid}: {', '.join(pp.partition('=')[0] for pp in pairs)}")
    print(f"{tid}: ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qctl", description=__doc__.splitlines()[0])
    ap.add_argument(
        "--board", help="board dir (default $BOARD or ~/mas-deepr-eden/runs/queue)"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("files", nargs="+")
    a.add_argument("--replace", action="store_true")
    li = sub.add_parser("list")
    li.add_argument("--all", action="store_true")
    for name in ("show", "release", "cancel"):
        sub.add_parser(name).add_argument("id")
    e = sub.add_parser("edit")
    e.add_argument("id")
    e.add_argument("pairs", nargs="+")
    ns = ap.parse_args(argv)
    b = _board(ns.board)
    if ns.cmd == "add":
        return cmd_add(b, ns.files, ns.replace)
    if ns.cmd == "list":
        return cmd_list(b, ns.all)
    if ns.cmd == "show":
        return cmd_show(b, ns.id)
    if ns.cmd == "release":
        return cmd_release(b, ns.id)
    if ns.cmd == "cancel":
        return cmd_cancel(b, ns.id)
    return cmd_edit(b, ns.id, ns.pairs)


if __name__ == "__main__":
    sys.exit(main())
