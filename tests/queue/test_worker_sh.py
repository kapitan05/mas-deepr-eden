"""jobs/worker/worker.sh + worker.sbatch with a local git 'GitHub':
immutable snapshot per commit, the full bootstrap chain, re-exec on new code."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mas_deepr_eden.queue.board import Board
from tests.queue.conftest import SRC_ROOT, add_task, write_config

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def make_origin(tmp: Path) -> tuple[Path, Path]:
    """Bare repo with the real queue code + worker scripts -> (bare, work)."""
    work = tmp / "work"
    (work / "src").mkdir(parents=True)
    shutil.copytree(
        SRC_ROOT / "src" / "mas_deepr_eden",
        work / "src" / "mas_deepr_eden",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copytree(SRC_ROOT / "jobs" / "worker", work / "jobs" / "worker")
    git(work, "init", "-q", "-b", "main")
    git(work, "add", "-A")
    git(work, "commit", "-q", "-m", "c1")
    bare = tmp / "origin.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(work), str(bare)], check=True)
    git(work, "remote", "add", "origin", str(bare))
    return bare, work


def env_for(home: Path, job: str, **kw: str) -> dict[str, str]:
    return {
        "PATH": f"{os.path.dirname(sys.executable)}:{os.environ['PATH']}",
        "HOME": str(home),
        "USER": os.environ.get("USER", "t"),
        "SLURM_JOB_ID": job,
        "SLURM_JOB_END_TIME": str(int(time.time() + 7200)),
        **kw,
    }


def test_fetch_snapshots(tmp_path: Path) -> None:
    bare, work = make_origin(tmp_path)
    repo = tmp_path / "home" / "mas-deepr-eden"
    b = Board(repo / "runs" / "queue", repo)
    (b.root / "config.env").write_text(f"CODE_URL={bare}\nCODE_REV=main\n")
    env = env_for(tmp_path / "home", "f1", WLOCAL=str(tmp_path / "wl"))
    sh = str(SRC_ROOT / "jobs" / "worker" / "worker.sh")

    def fetch(rev: str) -> Path:
        out = (
            subprocess.run(
                ["bash", sh, "fetch", rev],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.strip()
            .splitlines()[-1]
        )
        return Path(out)

    sha1 = git(work, "rev-parse", "HEAD")
    d1 = fetch("main")
    assert d1.name == f"code-{sha1[:12]}" and (d1 / "jobs/worker/worker.sh").exists()
    assert fetch("main") == d1
    (work / "NEW").write_text("x")
    git(work, "add", "NEW")
    git(work, "commit", "-q", "-m", "c2")
    git(work, "push", "-q", "origin", "main")
    d2 = fetch("main")
    assert d2 != d1 and (d2 / "NEW").exists() and not (d1 / "NEW").exists()
    assert fetch(sha1[:12]) == d1  # a pinned commit
    r = subprocess.run(
        ["bash", sh, "fetch", "no-such-branch"], env=env, capture_output=True
    )
    assert r.returncode != 0


def test_bootstrap_chain_and_reexec(tmp_path: Path) -> None:
    bare, work = make_origin(tmp_path)
    home = tmp_path / "home"
    repo = home / "mas-deepr-eden"
    (repo / "jobs" / "worker").mkdir(parents=True)
    shutil.copy(SRC_ROOT / "jobs/worker/worker.sh", repo / "jobs/worker/worker.sh")
    (repo / "out").mkdir()
    b = Board(repo / "runs" / "queue", repo)
    write_config(
        b, IDLE_EXIT_MIN="0.5", REEXEC_CHECK_S="2", CODE_URL=str(bare), CODE_REV="main"
    )
    o = repo / "out"
    add_task(b, id="first", shape="CPU", cmd=f"echo $CODE_SHA > {o}/first")
    job = f"t{os.getpid()}"
    env = env_for(home, job)
    log = open(tmp_path / "boot.log", "ab")  # noqa: SIM115
    p = subprocess.Popen(
        ["bash", str(SRC_ROOT / "jobs/worker/worker.sbatch")],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        t_end = time.time() + 60
        while not (o / "first").exists() and time.time() < t_end:
            time.sleep(0.3)
        sha1 = git(work, "rev-parse", "HEAD")[:12]
        assert (o / "first").read_text().strip() == sha1
        (work / "NEW").write_text("x")
        git(work, "add", "NEW")
        git(work, "commit", "-q", "-m", "c2")
        git(work, "push", "-q", "origin", "main")
        sha2 = git(work, "rev-parse", "HEAD")[:12]
        t_end = time.time() + 30
        while (
            not any("re-exec" in e for e in b.tail_events(10)) and time.time() < t_end
        ):
            time.sleep(0.3)
        add_task(b, id="second", shape="CPU", cmd=f"echo $CODE_SHA > {o}/second")
        p.wait(timeout=90)
    finally:
        if p.poll() is None:
            p.kill()
        shutil.rmtree(f"/tmp/{env['USER']}-wk-{job}", ignore_errors=True)
    out = (tmp_path / "boot.log").read_text()
    assert (o / "second").read_text().strip() == sha2, out[-3000:]
    ev = "\n".join(b.tail_events(30))
    assert f"worker code {sha1} -> {sha2}: re-exec" in ev
    assert "bootstrap job=" in out
