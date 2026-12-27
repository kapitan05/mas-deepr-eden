"""Keeper chains: pin a relay's pending members to the node its member runs on."""

from __future__ import annotations

from pathlib import Path

import pytest

from mas_deepr_eden.queue import keeper
from mas_deepr_eden.queue.board import Board


class Slurm:
    """squeue -u (state|nodes|reqnodes per job), sinfo, scontrol update."""

    def __init__(self, jobs: dict[str, tuple[str, str, str]]) -> None:
        self.jobs = dict(jobs)
        self.node_state: dict[str, str] = {}
        self.fail: set[str] = set()
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], timeout: float) -> tuple[int, str]:
        self.calls.append(argv)
        cmd = argv[0]
        if cmd in self.fail:
            return 1, ""
        if cmd == "squeue":
            rows = [f"{j}|{st}|{n}|{r}" for j, (st, n, r) in self.jobs.items()]
            return 0, "\n".join(rows) + "\n"
        if cmd == "sinfo":
            expr = argv[argv.index("-n") + 1]
            st = self.node_state.get(expr)
            return (0, f"{expr}|{st}\n") if st else (0, "")
        if cmd == "scontrol":
            job = argv[2].split("=", 1)[1]
            req = argv[3].split("=", 1)[1]
            st, n, _ = self.jobs[job]
            self.jobs[job] = (st, n, req)
            return 0, ""
        return 1, ""

    def updates(self) -> list[tuple[str, str]]:
        return [
            (a[2].split("=", 1)[1], a[3].split("=", 1)[1])
            for a in self.calls
            if a[0] == "scontrol"
        ]


def chains(b: Board, text: str) -> None:
    (b.root / keeper.CHAIN_FILE).write_text(text)


COPIES = "2076447 2076448 2076449  # 4B SFT relay\n"


def test_read_chains(tmp_path: Path) -> None:
    p = tmp_path / "c.txt"
    p.write_text("# header\n1 2 3 # relay\n\n42\nx 7 8\n")
    assert keeper.read_chains(p) == [["1", "2", "3"], ["7", "8"]]
    assert keeper.read_chains(tmp_path / "missing") == []


def test_pins_pending_to_running_node(board: Board) -> None:
    chains(board, COPIES)
    s = Slurm(
        {
            "2076447": ("RUNNING", "stud-3", ""),
            "2076448": ("PENDING", "", ""),
            "2076449": ("PENDING", "", "stud-2"),  # stale pin: moved
            "999": ("PENDING", "", ""),  # not in a chain: untouched
        }
    )
    assert keeper.pin_chains(board, s) == [("2076448", "stud-3"), ("2076449", "stud-3")]
    assert s.jobs["999"][2] == ""
    ev = "\n".join(board.tail_events(10))
    assert "chain pin 2076448 -> stud-3 (follows 2076447) rc=0" in ev
    # idempotent: second tick changes nothing
    s.calls.clear()
    assert keeper.pin_chains(board, s) == []
    assert s.updates() == []


def test_next_member_running_repins_rest(board: Board) -> None:
    chains(board, COPIES)
    s = Slurm(
        {
            "2076448": ("RUNNING", "stud-2", "stud-3"),  # 447 ended, 448 took over
            "2076449": ("PENDING", "", "stud-3"),
        }
    )
    assert keeper.pin_chains(board, s) == [("2076449", "stud-2")]


def test_nothing_running_keeps_pins(board: Board) -> None:
    chains(board, COPIES)
    s = Slurm({"2076448": ("PENDING", "", "stud-3"), "2076449": ("PENDING", "", "")})
    s.node_state["stud-3"] = "mixed-"
    assert keeper.pin_chains(board, s) == []
    assert s.updates() == []


@pytest.mark.parametrize("state", ["down*", "drained", "draining", "fail"])
def test_unpin_when_pinned_node_down(board: Board, state: str) -> None:
    chains(board, COPIES)
    s = Slurm({"2076448": ("PENDING", "", "stud-3"), "2076449": ("PENDING", "", "")})
    s.node_state["stud-3"] = state
    assert keeper.pin_chains(board, s) == [("2076448", "")]
    assert "chain unpin 2076448" in "\n".join(board.tail_events(5))


def test_sinfo_no_answer_changes_nothing(board: Board) -> None:
    chains(board, COPIES)
    s = Slurm({"2076448": ("PENDING", "", "stud-3")})
    s.fail.add("sinfo")
    assert keeper.pin_chains(board, s) == []


def test_squeue_failure_changes_nothing(board: Board) -> None:
    chains(board, COPIES)
    s = Slurm({"2076447": ("RUNNING", "stud-3", ""), "2076448": ("PENDING", "", "")})
    s.fail.add("squeue")
    assert keeper.pin_chains(board, s) == []
    assert s.updates() == []


def test_two_active_members_logged(board: Board) -> None:
    chains(board, COPIES)
    s = Slurm(
        {
            "2076447": ("RUNNING", "stud-2", ""),
            "2076448": ("RUNNING", "stud-3", ""),
            "2076449": ("PENDING", "", ""),
        }
    )
    assert keeper.pin_chains(board, s) == [("2076449", "stud-2")]
    assert "several members active at once" in "\n".join(board.tail_events(5))


def test_completing_member_counts_and_w4_nodes(board: Board) -> None:
    chains(board, "11 12\n21 22\n")
    s = Slurm(
        {
            "11": ("COMPLETING", "stud-2", ""),
            "12": ("PENDING", "", ""),
            "21": ("RUNNING", "stud-[2-3]", ""),
            "22": ("PENDING", "", ""),
        }
    )
    assert sorted(keeper.pin_chains(board, s)) == [
        ("12", "stud-2"),
        ("22", "stud-[2-3]"),
    ]


def test_scontrol_failure_not_reported_as_change(board: Board) -> None:
    chains(board, "11 12\n")
    s = Slurm({"11": ("RUNNING", "stud-2", ""), "12": ("PENDING", "", "")})
    s.fail.add("scontrol")
    assert keeper.pin_chains(board, s) == []
    assert "rc=1" in "\n".join(board.tail_events(5))


def test_no_chain_file_no_slurm_calls(board: Board) -> None:
    s = Slurm({})
    assert keeper.pin_chains(board, s) == []
    assert s.calls == []


def test_tick_pins_and_board_shows_chain(board: Board) -> None:
    chains(board, "11 12\n")
    s = Slurm({"11": ("RUNNING", "stud-2", ""), "12": ("PENDING", "", "")})
    keeper.tick(board.repo, s)
    assert s.jobs["12"][2] == "stud-2"
    text = (board.root / "BOARD.txt").read_text()
    assert "CHAINS" in text and "11 RUNNING stud-2  ->  12 PENDING pin stud-2" in text
