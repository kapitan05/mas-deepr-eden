"""Run the bash job-library harnesses where bash >= 4.3 exists (Eden login
node, Linux CI); macOS' bash 3.2 lacks associative arrays -> skipped."""

import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).parent


def _modern_bash() -> str | None:
    bash = shutil.which("bash")
    if bash is None:
        return None
    out = subprocess.run(
        [bash, "-c", "echo ${BASH_VERSINFO[0]}${BASH_VERSINFO[1]}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return bash if out.stdout.strip() >= "43" else None


@pytest.mark.parametrize("harness", sorted(HERE.glob("*_harness.sh")), ids=str)
def test_harness(harness: Path) -> None:
    bash = _modern_bash()
    if bash is None:
        pytest.skip("needs bash >= 4.3")
    result = subprocess.run(
        [bash, str(harness)], capture_output=True, text=True, timeout=900, check=False
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]
