"""jobs/sft/backup_artifacts.sh with a fake python (records hf_backup calls)."""

import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parents[2] / "jobs" / "sft" / "backup_artifacts.sh"


def _repo(tmp: Path) -> Path:
    repo = tmp / "repo"
    for d in ("runs/gen/v2", "runs/data/sft", "runs/data/eval", "runs/sft/r1", "logs"):
        (repo / d).mkdir(parents=True)
    return repo


def _run(tmp: Path, repo: Path, env: dict[str, str]) -> tuple[int, list[str]]:
    calls = tmp / "calls.txt"
    fake = tmp / "fakepy"
    fake.write_text(
        "#!/bin/bash\n"
        f'echo "$*" >> {calls}\n'
        '[[ "$*" == *"${FAIL_PATH:-none}"* ]] && exit 1\n'
        "exit 0\n"
    )
    fake.chmod(0o755)
    shim = tmp / "bin"  # macOS has no coreutils timeout: pass-through shim
    shim.mkdir(exist_ok=True)
    (shim / "timeout").write_text('#!/bin/bash\nshift 3\nexec "$@"\n')
    (shim / "timeout").chmod(0o755)
    path = f"{shim}:{os.environ['PATH']}"
    base = {"PATH": path, "HOME": str(tmp), "REPO": str(repo)}
    out = subprocess.run(
        ["bash", str(SCRIPT)],
        env={**base, "PY": str(fake), **env},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    lines = calls.read_text().splitlines() if calls.exists() else []
    return out.returncode, lines


def test_pushes_every_part(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    rc, calls = _run(tmp_path, repo, {"HF_TOKEN": "x", "HF_BACKUP_REPO": "u/r"})
    assert rc == 0
    paths = [c.split("--path-in-repo ")[1].split()[0] for c in calls]
    # sft-raw does not exist here -> skipped, not an error
    assert paths == ["gen/v2", "data/sft", "data/eval", "sft/r1", "logs"]
    run_call = next(c for c in calls if "sft/r1" in c)
    assert "--allow" in run_call and "*.safetensors" not in run_call
    assert all("--repo u/r" in c for c in calls)


def test_no_settings_skips(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    rc, calls = _run(tmp_path, repo, {})
    assert rc == 0 and calls == []


def test_settings_from_dotenv_and_failure_rc(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / ".env").write_text("HF_TOKEN=x\nHF_BACKUP_REPO=u/r\n")
    rc, calls = _run(tmp_path, repo, {"FAIL_PATH": "data/eval"})
    assert rc == 1  # one part failed; the others still ran
    assert len(calls) == 5
