"""jobs/sft/_common.sh helpers that run on any bash (3.2+)."""

import subprocess
from pathlib import Path

COMMON = Path(__file__).parents[2] / "jobs" / "sft" / "_common.sh"


def _function(name: str) -> str:
    """Source text of one multi-line `name() {` ... `}` function."""
    lines = COMMON.read_text().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith(f"{name}() {{"))
    end = next(i for i in range(start, len(lines)) if lines[i] == "}")
    return "\n".join(lines[start : end + 1])


def test_cleanup_pids_waits_only_for_given_pids() -> None:
    """2070934: a bare `wait` blocked on the never-ending mirror/backup loops."""
    script = (
        _function("cleanup_pids")
        + "\n"
        + "\n".join(
            [
                "set -euo pipefail",
                "sleep 60 & other=$!",  # e.g. the mirror loop: must keep running
                "sleep 60 & mine=$!",
                "SECONDS=0",
                'cleanup_pids "$mine"',
                'echo "given_done_s=$SECONDS"',
                'kill -0 "$other" && echo other_alive',
                "cleanup_pids",  # no pids: returns at once, not a bare wait
                "echo empty_ok",
                'cleanup_pids "$mine" 999999',  # dead / foreign pids: rc 0 under set -e
                "echo dead_ok",
                'kill "$other"',
            ]
        )
    )
    out = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=20, check=True
    ).stdout
    assert "given_done_s=0" in out or "given_done_s=1" in out, out
    for marker in ("other_alive", "empty_ok", "dead_ok"):
        assert marker in out, out
