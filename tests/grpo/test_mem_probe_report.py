"""mem_probe_report: status/peaks/step means from probe rows (no torch/TRL)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from mas_deepr_eden.grpo.mem_probe_report import case_rows, main


def _write(d: Path, rank: int, rows: Sequence[Mapping[str, object]]) -> None:
    with (d / f"probe.rank{rank}.jsonl").open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({"rank": rank, **r}) + "\n")


def _ok_case(d: Path) -> None:
    d.mkdir(parents=True)
    for rank in (0, 1):
        _write(
            d,
            rank,
            [
                {
                    "phase": "fresh",
                    "event": "start",
                    "load_s": 60.0,
                    "after_load_alloc_gib": 33.0,
                    "job_mem_max_gib": 200.0,
                },
                *[
                    {
                        "phase": "fresh",
                        "event": "step",
                        "step": s,
                        "step_s": 90.0 if s <= 2 else 40.0,
                        "peak_alloc_gib": 80.0 + s + rank,
                        "peak_reserved_gib": 85.0,
                        "rss_peak_gib": 10.0,
                        "job_anon_peak_gib": 30.0,
                    }
                    for s in (1, 2, 3, 4)
                ],
                {"phase": "fresh", "event": "sync", "step": 1, "gather_s": 4.0},
                {
                    "phase": "fresh",
                    "event": "save",
                    "step": 3,
                    "save_s": 120.0,
                    "rss_peak_gib": 50.0,
                    "job_anon_peak_gib": 140.0,
                },
                {
                    "phase": "resume",
                    "event": "start",
                    "load_s": 70.0,
                    "after_load_alloc_gib": 33.0,
                },
                *[
                    {
                        "phase": "resume",
                        "event": "step",
                        "step": s,
                        "step_s": 95.0 if s == 4 else 41.0,
                        "peak_alloc_gib": 82.0,
                        "peak_reserved_gib": 86.0,
                    }
                    for s in (4, 5)
                ],
                {"phase": "resume", "event": "end", "resume_check": "match"},
            ],
        )
    (d / "rc.txt").write_text("fresh_rc=0 resume_rc=0 budget=32768\n")
    (d / "ckpt_du.txt").write_text("98G\t/tmp/x/checkpoint-3\n")
    (d / "gpu.csv").write_text(
        "2026/12/29 10:00:00.000, 0, 91000 MiB, 99 %, 500 W\n"
        "2026/12/29 10:00:02.000, 1, 92160 MiB, 99 %, 500 W\n"
    )


def test_ok_case(tmp_path: Path) -> None:
    d = tmp_path / "fsdp2-32768"
    _ok_case(d)
    fresh, resume = case_rows(d)
    assert fresh["status"] == "ok" and resume["status"] == "ok"
    assert fresh["peak_alloc_gib"] == "85.0"  # step 4, rank 1
    assert fresh["worst_step_s"] == "90.0" and fresh["mixed_step_s"] == "40.0"
    assert resume["worst_step_s"] == "95.0" and resume["mixed_step_s"] == "41.0"
    assert fresh["job_anon_peak_gib"] == "140.0" and fresh["save_s"] == "120"
    assert fresh["ckpt_size"] == "98G" and fresh["nvsmi_max_gib"] == "88.9/90.0"
    assert resume["resume_check"] == "match" and fresh["steps_done"] == "4"


def test_oom_and_killed(tmp_path: Path) -> None:
    a = tmp_path / "fsdp2-32768"
    a.mkdir()
    _write(
        a,
        0,
        [
            {"phase": "fresh", "event": "start", "load_s": 1.0},
            {
                "phase": "fresh",
                "event": "oom",
                "step": 0,
                "msg": "CUDA out of memory. Tried",
            },
        ],
    )
    (a / "rc.txt").write_text("fresh_rc=1 resume_rc=- budget=32768\n")
    (rows_a,) = case_rows(a)
    assert rows_a["status"] == "OOM" and "CUDA" in rows_a["note"]
    b = tmp_path / "fsdp2_offload-32768"
    b.mkdir()
    (b / "fresh.log").write_text(
        "torch.distributed.elastic ... exitcode  : -9 (pid: 1)\n"
    )
    (b / "rc.txt").write_text("fresh_rc=1 resume_rc=- budget=32768\n")
    (rows_b,) = case_rows(b)
    assert rows_b["status"] == "killed"


def test_mismatch_and_tsv(tmp_path: Path, capsys: object) -> None:
    d = tmp_path / "bnb8bit-32768"
    _ok_case(d)
    (d / "rc.txt").write_text("fresh_rc=0 resume_rc=2 budget=32768\n")
    rows = case_rows(d)
    assert rows[1]["status"] == "MISMATCH"
    assert main(["x", str(tmp_path)]) == 0
