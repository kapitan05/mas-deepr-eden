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
