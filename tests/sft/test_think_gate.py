import json
from pathlib import Path
from typing import Any

import pytest

from mas_deepr_eden.sft.think_gate import (
    EXIT_FAILED,
    EXIT_INPUT,
    EXIT_OK,
    EXIT_VETO,
    GateThresholds,
    check,
    main,
    read_metrics,
    run,
)


def _report(**over: Any) -> dict[str, Any]:
    """A passing teacher probe report, shaped like probe_report.summarize."""
    r: dict[str, Any] = {
        "mode": "teacher_think",
        "questions_done": 49,
        "questions_failed": 1,
        "q_per_hour": 180.0,
        "valid_tool_call_pct": 99.1,
        "think_presence_pct": 100.0,
        "context": {"all_rows": {"lost_pct": {"16384": 4.0, "20480": 1.5}}},
        "filter_stats": {
            "question_yield": 0.72,
            "source_yield": {"2wiki": 0.8, "musique": 0.5},
        },
        "verdict": {"blockers": [], "recommended_cutoff_len": 20480},
    }
    r.update(over)
    return r


def _probe_dir(tmp: Path, report: dict[str, Any] | None) -> Path:
    d = tmp / "teacher-think"
    d.mkdir()
    if report is not None:
        (d / "probe_report.json").write_text(json.dumps(report))
    return d


def _pool(tmp: Path, n: int) -> Path:
    p = tmp / "pool.jsonl"
    p.write_text("".join(json.dumps({"question_id": f"q{i}"}) + "\n" for i in range(n)))
    return p


def test_read_metrics_picks_the_cutoff_column() -> None:
    m = read_metrics(_report(), 20480)
    assert m.over_cutoff_pct == 1.5 and m.question_yield == 0.72
    assert m.source_yield == {"2wiki": 0.8, "musique": 0.5}
    assert read_metrics(_report(), 16384).over_cutoff_pct == 4.0
    assert read_metrics(_report(), 12345).over_cutoff_pct is None


def test_passing_report_has_no_reasons() -> None:
    assert check(read_metrics(_report(), 20480), GateThresholds()) == []


@pytest.mark.parametrize(
    ("over", "reason"),
    [
        ({"mode": "base_8b_think"}, "mode=base_8b_think"),
        ({"questions_done": 30, "questions_failed": 0}, "questions_done=30<40"),
        ({"questions_done": 40, "questions_failed": 10}, "failed_frac=0.200>0.1"),
        ({"valid_tool_call_pct": 90.0}, "valid_tool_call_pct=90.0<95.0"),
        ({"think_presence_pct": 50.0}, "think_presence_pct=50.0<90.0"),
        ({"think_presence_pct": None}, "think_presence_pct missing"),
        ({"filter_stats": {"question_yield": 0.3}}, "question_yield=0.3<0.45"),
        ({"filter_stats": {}}, "question_yield missing"),
        ({"q_per_hour": 40.0}, "q_per_hour=40.0<60.0"),
        ({"q_per_hour": None}, "q_per_hour missing"),
        ({"context": {"all_rows": {"lost_pct": {"20480": 12.0}}}}, "over_cutoff"),
        ({"context": {}}, "over_cutoff_pct missing"),
    ],
)
def test_each_threshold_refuses(over: dict[str, Any], reason: str) -> None:
    reasons = check(read_metrics(_report(**over), 20480), GateThresholds())
    assert any(r.startswith(reason) for r in reasons), reasons


def test_run_approves_and_writes_approved(tmp_path: Path) -> None:
    d = _probe_dir(tmp_path, _report())
    (d / "GATE_FAILED.json").write_text("{}")  # an older failed decision
    rc, summary = run(d, cutoff=20480, pool=_pool(tmp_path, 7076))
    assert rc == EXIT_OK and summary["decision"] == "approved"
    a = json.loads((d / "APPROVED").read_text())
    assert a["decision"] == "approved" and a["by"] == "auto-gate"
    assert a["pool_questions"] == 7076 and a["projected_gen_hours"] == 39.3
    assert len(a["probe_report_sha256"]) == 64
    assert not (d / "GATE_FAILED.json").exists()
    # approved stays approved: a second run does not re-decide
    assert run(d, cutoff=20480)[1]["decision"] == "approved-before"


def test_run_refuses_without_approving(tmp_path: Path) -> None:
    d = _probe_dir(tmp_path, _report(think_presence_pct=10.0))
    rc, summary = run(d, cutoff=20480)
    assert rc == EXIT_FAILED and summary["decision"] == "failed"
    assert not (d / "APPROVED").exists()
    f = json.loads((d / "GATE_FAILED.json").read_text())
    assert f["reasons"] == ["think_presence_pct=10.0<90.0"]


def test_human_override_and_veto(tmp_path: Path) -> None:
    d = _probe_dir(tmp_path, _report(think_presence_pct=10.0))
    (d / "APPROVED").touch()  # manual approval beats a failing report
    assert run(d, cutoff=20480)[0] == EXIT_OK
    (d / "VETO").touch()  # a veto beats everything
    assert run(d, cutoff=20480)[0] == EXIT_VETO


def test_missing_or_bad_input(tmp_path: Path) -> None:
    d = _probe_dir(tmp_path, None)
    assert run(d, cutoff=20480)[0] == EXIT_INPUT
    (d / "probe_report.json").write_text("[1, 2]")
    assert run(d, cutoff=20480)[0] == EXIT_INPUT
    (d / "probe_report.json").write_text("{not json")
    assert run(d, cutoff=20480)[0] == EXIT_INPUT
    (d / "probe_report.json").write_text(json.dumps(_report()))
    assert run(d, cutoff=20480, pool=tmp_path / "nope.jsonl")[0] == EXIT_INPUT
    assert not (d / "APPROVED").exists()


def test_main_prints_numbers_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = _probe_dir(tmp_path, _report())
    assert main(["--probe-dir", str(d), "--cutoff", "20480"]) == EXIT_OK
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] == "approved" and out["projected_gen_hours"] is None


def _telemetry(d: Path, outputs: list[int]) -> None:
    (d / "telemetry").mkdir()
    rows = [{"role": "browser", "output_tokens": n} for n in outputs]
    rows.append({"role": "browser", "output_tokens": None})  # failed call: ignored
    (d / "telemetry" / "llm_calls.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows) + "not json\n"
    )


def test_calls_at_the_cap_refuse(tmp_path: Path) -> None:
    d = _probe_dir(tmp_path, _report())
    _telemetry(d, [8192] * 2 + [900] * 8)  # 20 % at the cap
    rc, summary = run(d, cutoff=20480, max_tokens=8192)
    assert rc == 3 and summary["at_cap_pct"] == 20.0
    assert any(r.startswith("at_cap_pct=20.0>10.0") for r in summary["reasons"])


def test_few_calls_at_the_cap_pass(tmp_path: Path) -> None:
    d = _probe_dir(tmp_path, _report())
    _telemetry(d, [8192] + [900] * 19)  # 5 %
    rc, summary = run(d, cutoff=20480, max_tokens=8192)
    assert rc == 0 and summary["at_cap_pct"] == 5.0
    got = json.loads((d / "APPROVED").read_text())
    assert got["metrics"]["llm_calls"] == 20


def test_cap_given_but_no_telemetry_refuses(tmp_path: Path) -> None:
    d = _probe_dir(tmp_path, _report())
    rc, summary = run(d, cutoff=20480, max_tokens=8192)
    assert rc == 3
    assert any("at_cap_pct missing" in r for r in summary["reasons"])
    # without a cap (old callers) the check is skipped
    assert run(d, cutoff=20480)[0] == 0


def _timed_telemetry(d: Path, rows: list[dict[str, Any]]) -> None:
    (d / "telemetry").mkdir()
    (d / "telemetry" / "llm_calls.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )


def _call(minute: float, **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "ts": f"2026-12-28T01:{int(minute):02d}:{int(minute % 1 * 60):02d}+00:00",
        "latency_s": 30.0,
        "phase": "sft_generate",
        "model_key": "teacher",
        "role": "browser",
        "output_tokens": 900,
    }
    row.update(over)
    return row


def test_speed_comes_from_the_teacher_call_window(tmp_path: Path) -> None:
    # job wall time (download, filter) made the report's q/h 20: below the floor
    d = _probe_dir(tmp_path, _report(q_per_hour=20.0))
    # first call starts 01:00:00 (ends 01:00:30), last ends 01:30:00 -> 0.5 h
    _timed_telemetry(d, [_call(0.5), _call(15), _call(30)])
    rc, summary = run(d, cutoff=20480, max_tokens=8192)
    assert rc == 0, summary["reasons"]
    assert summary["gen_window_h"] == 0.5
    assert summary["q_per_hour"] == 98.0  # 49 done / 0.5 h
    assert summary["q_per_hour_report"] == 20.0


def test_judge_calls_do_not_count(tmp_path: Path) -> None:
    d = _probe_dir(tmp_path, _report(q_per_hour=20.0))
    judge = {"phase": "sft_filter", "model_key": "judge", "output_tokens": 8192}
    rows = [_call(0.5), _call(30)] + [_call(55, **judge) for _ in range(5)]
    _timed_telemetry(d, rows)
    rc, summary = run(d, cutoff=20480, max_tokens=8192)
    assert rc == 0, summary["reasons"]
    assert summary["gen_window_h"] == 0.5 and summary["at_cap_pct"] == 0.0


def test_slow_generation_window_still_refuses(tmp_path: Path) -> None:
    d = _probe_dir(tmp_path, _report(q_per_hour=500.0))
    # 49 questions over 01:00 -> 01:59:30 (~1 h): ~49 q/h < 60
    _timed_telemetry(d, [_call(0.5), _call(59.5)])
    rc, summary = run(d, cutoff=20480, max_tokens=8192)
    assert rc == 3
    assert any(r.startswith("q_per_hour=") for r in summary["reasons"])


def test_speed_and_cap_fall_back_to_run_stats_and_exchanges(tmp_path: Path) -> None:
    # telemetry/ mirrored empty (old generate.sbatch rsync): use generate.py's
    # own run_stats.json for speed and exchanges.jsonl for the cap check
    d = _probe_dir(tmp_path, _report(q_per_hour=51.3))
    (d / "telemetry").mkdir()
    (d / "run_stats.json").write_text(json.dumps({"elapsed_s": 960.0, "ok": 49}))
    rows = [{"completion_tokens": 900, "finish_reason": "stop"}] * 19
    rows.append({"completion_tokens": 8192, "finish_reason": "length"})
    (d / "exchanges.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    rc, summary = run(d, cutoff=20480, max_tokens=8192)
    assert rc == 0, summary["reasons"]
    assert summary["speed_source"] == "run_stats"
    assert summary["q_per_hour"] == round(49 / (960 / 3600), 1)
    assert summary["q_per_hour_report"] == 51.3
    assert summary["at_cap_pct"] == 5.0


def test_report_speed_used_only_without_any_timing(tmp_path: Path) -> None:
    d = _probe_dir(tmp_path, _report(q_per_hour=51.3))
    rc, summary = run(d, cutoff=20480)
    assert rc == 3 and summary["speed_source"] == "report"
    assert any(r.startswith("q_per_hour=51.3") for r in summary["reasons"])
