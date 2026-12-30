"""jobs/sft/prune_sft_resume.sh: delete the SFT run's home resume checkpoint
only after TRAIN_DONE and a READY FINAL_MODEL (user OK 12-29); keep exports."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "jobs/sft/prune_sft_resume.sh"


def _run_dir(repo: Path) -> Path:
    run = repo / "runs/sft/r"
    ck = run / "resume/checkpoint-91"
    ck.mkdir(parents=True)
    (ck / "optimizer.bin").write_bytes(b"x" * 1000)
    (ck / "COMPLETE").touch()
    w = run / "evals/step-80"
    w.mkdir(parents=True)
    (w / "model.safetensors").write_bytes(b"w")
    return run


def _run(repo: Path, run: Path) -> tuple[int, str]:
    env = {**os.environ, "SLURM_JOB_ID": "t"}
    r = subprocess.run(
        ["bash", str(SCRIPT), str(run.relative_to(repo)), str(repo)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return r.returncode, r.stdout + r.stderr


def test_prunes_when_done_and_final_ready(tmp_path: Path) -> None:
    run = _run_dir(tmp_path)
    (run / "TRAIN_DONE").touch()
    (run / "evals/step-80/READY").touch()
    (run / "FINAL_MODEL").write_text("runs/sft/r/evals/step-80\n")
    rc, out = _run(tmp_path, run)
    assert rc == 0, out
    assert not (run / "resume/checkpoint-91").exists()
    assert (run / "evals/step-80/model.safetensors").exists()
    assert (run / "FINAL_MODEL").exists()
    assert "resume checkpoint deleted" in (run / "events.log").read_text()
    rc, out = _run(tmp_path, run)  # idempotent
    assert rc == 0 and "no resume checkpoint" in out


@pytest.mark.parametrize("missing", ["TRAIN_DONE", "FINAL_MODEL", "READY", "weights"])
def test_keeps_when_a_condition_fails(tmp_path: Path, missing: str) -> None:
    run = _run_dir(tmp_path)
    if missing != "TRAIN_DONE":
        (run / "TRAIN_DONE").touch()
    if missing != "READY":
        (run / "evals/step-80/READY").touch()
    if missing == "weights":
        (run / "evals/step-80/model.safetensors").unlink()
    if missing != "FINAL_MODEL":
        (run / "FINAL_MODEL").write_text(str(run / "evals/step-80") + "\n")
    rc, out = _run(tmp_path, run)
    assert rc == 3, out
    assert (run / "resume/checkpoint-91/optimizer.bin").exists()
    assert not (run / "events.log").exists()


def _node(tmp_path: Path, step: int, size: int = 1000, full: bool = True) -> Path:
    c = tmp_path / "node/r" / f"checkpoint-{step}"
    c.mkdir(parents=True)
    (c / "optimizer.bin").write_bytes(b"x" * size)
    if full:
        (c / "trainer_state.json").write_text("{}")
        (c / "latest").write_text(f"global_step{step}")
    return c


def _run_node(repo: Path, run: Path) -> tuple[int, str]:
    env = {
        **os.environ,
        "SLURM_JOB_ID": "t",
        "KEEP_ON_NODE": "1",
        "NODE_SFT_DIR": str(repo / "node/r"),
    }
    r = subprocess.run(
        ["bash", str(SCRIPT), str(run.relative_to(repo)), str(repo)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return r.returncode, r.stdout + r.stderr


@pytest.mark.parametrize("step", [91, 95])
def test_keep_on_node_drops_home_copy(tmp_path: Path, step: int) -> None:
    """User 12-30: no FINAL_MODEL needed; the node copy (same or newer) stays."""
    run = _run_dir(tmp_path)
    (run / "TRAIN_DONE").touch()
    c = _node(tmp_path, step, size=1000 * 1024)
    big = run / "resume/checkpoint-91/optimizer.bin"
    big.write_bytes(b"x" * 1000 * 1024)
    rc, out = _run_node(tmp_path, run)
    assert rc == 0, out
    assert not (run / "resume/checkpoint-91").exists()
    assert (c / "optimizer.bin").exists() and (c / "latest").exists()
    rec = (run / "resume/KEPT_ON_NODE").read_text()
    assert f'"step": {step}' in rec and str(c) in rec
    assert "until the user confirms" in (run / "events.log").read_text()
    assert (run / "evals/step-80/model.safetensors").exists()


@pytest.mark.parametrize(
    "why", ["no_train_done", "no_node", "older", "partial", "small"]
)
def test_keep_on_node_keeps_home_copy(tmp_path: Path, why: str) -> None:
    run = _run_dir(tmp_path)
    big = run / "resume/checkpoint-91/optimizer.bin"
    big.write_bytes(b"x" * 1000 * 1024)
    if why != "no_train_done":
        (run / "TRAIN_DONE").touch()
    if why == "older":
        _node(tmp_path, 78, size=1000 * 1024)
    elif why == "partial":
        _node(tmp_path, 91, size=1000 * 1024, full=False)
    elif why == "small":
        _node(tmp_path, 91, size=10 * 1024)
    rc, out = _run_node(tmp_path, run)
    assert rc == 3, out
    assert big.exists()
    assert not (run / "resume/KEPT_ON_NODE").exists()
