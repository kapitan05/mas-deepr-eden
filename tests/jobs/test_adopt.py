"""jobs/worker/adopt.sh: an adopted queued job becomes a worker exactly once.

2075930 (2026-12-27): board tasks source jobs/sft/_common.sh with the job's
SLURM_JOB_ID, so the adopt override made every task re-enter a worker instead
of running (probe-8b-think never started; 3 GPU-hours lost).
"""

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[2]
ADOPT = ROOT / "jobs" / "worker" / "adopt.sh"
COMMON = ROOT / "jobs" / "sft" / "_common.sh"
JOB = "990001"

# Stand-in for jobs/worker/worker.sbatch: reports its env, sources _common.sh
# itself, then runs one "board task" that sources _common.sh (as worker.py does,
# with TASK_ID set).
FAKE_WORKER = """
echo "WORKER WK_ADOPTED=${WK_ADOPTED:-} RUN=${RUN:-unset} JOB=${SLURM_JOB_ID:-}"
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
echo WORKER_SOURCED_OK
TASK_ID=t1 TASK_LOCAL=$HOME/tl bash -c '. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
  echo "TASK_RAN RUN=${RUN:-unset}"'
"""


def _override() -> str:
    return subprocess.run(
        ["bash", str(ADOPT), "--print"],
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    ).stdout


def _home(tmp: Path, common: str) -> Path:
    home = tmp / "home"
    repo = home / "mas-deepr-eden"
    (repo / "jobs" / "sft").mkdir(parents=True)
    (repo / "jobs" / "worker").mkdir(parents=True)
    (repo / "runs" / "overrides").mkdir(parents=True)
    (repo / "jobs" / "sft" / "_common.sh").write_text(common)
    (repo / "jobs" / "worker" / "worker.sbatch").write_text(FAKE_WORKER)
    (repo / "runs" / "overrides" / f"{JOB}.env").write_text(_override())
    return home


def _run_old_job(home: Path, tmp: Path) -> str:
    """The frozen 4B job script: sources _common.sh first, then its own work."""
    user = f"adopttest{os.getpid()}"
    env = {
        "HOME": str(home),
        "USER": user,
        "PATH": os.environ["PATH"],
        "SLURM_JOB_ID": JOB,
        "RUN": "qwen3-4b",  # old submit env: must not reach the worker
        "CODE_REV": "sft-train-eval",
        "UV_CACHE_DIR": str(tmp / "uv"),
        "TASK_LOCAL": "",
    }
    script = '. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"\necho OLD_SCRIPT_RAN\n'
    try:
        return subprocess.run(
            ["bash", "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        ).stdout
    finally:
        shutil.rmtree(f"/tmp/{user}-{JOB}", ignore_errors=True)


def _check(out: str) -> None:
    adopted = [ln for ln in out.splitlines() if f" adopted: job {JOB} " in ln]
    assert len(adopted) == 1, out  # exactly one worker
    assert f"WORKER WK_ADOPTED=1 RUN=unset JOB={JOB}" in out, out  # clean env
    assert "WORKER_SOURCED_OK" in out, out  # the worker sourcing it: no re-exec
    assert "TASK_RAN RUN=unset" in out, out  # the task runs instead of a worker
    assert "OLD_SCRIPT_RAN" not in out, out  # the old job body never runs


def test_override_print_is_guarded() -> None:
    text = _override()
    guard = 'if [ -n "${TASK_ID:-}" ] || [ -n "${WK_ADOPTED:-}" ]; then return 0; fi'
    assert guard in text
    assert 'exec env -i "${_kv[@]}" WK_ADOPTED=1' in text
    subprocess.run(["bash", "-n"], input=text, text=True, check=True)


def test_adopted_job_starts_one_worker_and_tasks_run(tmp_path: Path) -> None:
    _check(_run_old_job(_home(tmp_path, COMMON.read_text()), tmp_path))


def test_override_guard_alone_suffices(tmp_path: Path) -> None:
    """Eden's frozen jobs source the HOME copy of _common.sh, whose hook has no
    TASK_ID check: the override's own guard must be enough."""
    common = COMMON.read_text()
    guarded = '[ -z "${TASK_ID:-}" ] && [ -z "${WK_ADOPTED:-}" ] \\\n  && '
    assert guarded in common
    _check(_run_old_job(_home(tmp_path, common.replace(guarded, "")), tmp_path))
