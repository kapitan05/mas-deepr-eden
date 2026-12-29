"""Gate B, automatic: may the 8B thinking data generation start?

Reads the teacher probe report (``<probe-dir>/probe_report.json``, written by
``sft.probe_report summarize --mode teacher_think`` at the end of the
``probe-teacher-think`` board task) and checks it against fixed thresholds:

    probe complete   >= ``min_questions`` done, failed share <= ``max_failed_frac``
    tool calls       valid share >= ``min_valid_tool_call_pct`` (hermes parser)
    thinking         assistant turns with reasoning >= ``min_think_presence_pct``
    yield            gpt-oss-120b filter keeps >= ``min_question_yield`` of the
                     probe questions (the pool is v2-kept questions only)
    length           rows lost at the training cutoff <= ``max_over_cutoff_pct``
    speed            >= ``min_q_per_hour`` (below: generation of the whole pool
                     takes too long for the schedule; a human decides). Measured
                     over the teacher-call window in telemetry/llm_calls.jsonl
                     (first call start -> last call end), else generate.py's
                     run_stats.json elapsed_s; never the probe job's wall time,
                     which also holds env setup, the teacher weight download
                     (~40 min on a fresh node) and the judge filter.
    at the cap       teacher calls with output >= max_tokens: telemetry, else
                     exchanges.jsonl (one row per teacher call)

Pass -> ``APPROVED`` (JSON: decision, metrics, thresholds, projected generation
hours) and exit 0. Fail -> ``GATE_FAILED.json`` (the reasons) and exit 3.
A human can always override: an existing ``APPROVED`` (e.g. ``touch``) skips the
checks (exit 0), an existing ``VETO`` blocks (exit 4). Missing/invalid input:
exit 2. Writes are atomic. Stdout: one JSON line, numbers only.

    python -m mas_deepr_eden.sft.think_gate --probe-dir runs/probes/teacher-think \\
        --pool runs/data/prompts_think.jsonl --cutoff 20480
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

EXIT_OK = 0
EXIT_INPUT = 2
EXIT_FAILED = 3
EXIT_VETO = 4


class GateThresholds(BaseModel):
    """Defaults chosen 2026-12-27 (user: "automatic gate is fine")."""

    model_config = ConfigDict(frozen=True)

    min_questions: int = 40  # of the 50 probe questions
    max_failed_frac: float = 0.10
    min_valid_tool_call_pct: float = 95.0
    min_think_presence_pct: float = 90.0
    min_question_yield: float = 0.45
    max_over_cutoff_pct: float = 10.0
    min_q_per_hour: float = 60.0  # 7,076 questions: ~5 W2-days at 60 q/h
    # teacher calls that stopped at the per-call cap (max_completion_len):
    # their conversations are dropped, so many means the cap is too low
    max_at_cap_pct: float = 10.0


class GateMetrics(BaseModel):
    """The probe numbers the decision uses (None: not in the report)."""

    mode: str | None = None
    questions_done: int = 0
    questions_failed: int = 0
    valid_tool_call_pct: float | None = None
    think_presence_pct: float | None = None
    question_yield: float | None = None
    over_cutoff_pct: float | None = None
    q_per_hour: float | None = None  # generation phase only (see speed_source)
    speed_source: str | None = None  # telemetry | run_stats | report
    q_per_hour_report: float | None = None  # probe_report: whole job wall time
    gen_window_h: float | None = None
    at_cap_pct: float | None = None  # % of teacher calls with output >= max_tokens
    llm_calls: int = 0
    source_yield: dict[str, float] = {}
    probe_blockers: list[str] = []  # probe_report's own verdict (informational)
    recommended_cutoff_len: int | None = None


class GateDecision(BaseModel):
    decision: Literal["approved", "failed"]
    by: Literal["auto-gate"] = "auto-gate"
    t: str
    reasons: list[str]
    metrics: GateMetrics
    thresholds: GateThresholds
    cutoff: int
    pool_questions: int | None
    projected_gen_hours: float | None
    probe_report_sha256: str


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else None


def read_metrics(report: dict[str, Any], cutoff: int) -> GateMetrics:
    fs = report.get("filter_stats") or {}
    ctx = report.get("context") or {}
    lost = ((ctx.get("all_rows") or {}).get("lost_pct")) or {}
    verdict = report.get("verdict") or {}
    rec = verdict.get("recommended_cutoff_len")
    return GateMetrics(
        mode=report.get("mode"),
        questions_done=int(report.get("questions_done") or 0),
        questions_failed=int(report.get("questions_failed") or 0),
        valid_tool_call_pct=_num(report.get("valid_tool_call_pct")),
        think_presence_pct=_num(report.get("think_presence_pct")),
        question_yield=_num(fs.get("question_yield")),
        over_cutoff_pct=_num(lost.get(str(cutoff))),
        q_per_hour=_num(report.get("q_per_hour")),
        q_per_hour_report=_num(report.get("q_per_hour")),
        source_yield={
            str(k): float(v)
            for k, v in (fs.get("source_yield") or {}).items()
            if _num(v) is not None
        },
        probe_blockers=[str(b) for b in verdict.get("blockers") or []],
        recommended_cutoff_len=int(rec) if isinstance(rec, int) else None,
    )


def check(m: GateMetrics, th: GateThresholds) -> list[str]:
    """Reasons to refuse; empty = approve. A missing metric is a reason."""
    r: list[str] = []
    if m.mode != "teacher_think":
        r.append(f"mode={m.mode} (want teacher_think)")
    total = m.questions_done + m.questions_failed
    if m.questions_done < th.min_questions:
        r.append(f"questions_done={m.questions_done}<{th.min_questions}")
    if total and m.questions_failed / total > th.max_failed_frac:
        r.append(f"failed_frac={m.questions_failed / total:.3f}>{th.max_failed_frac}")

    def floor(name: str, v: float | None, lo: float) -> None:
        if v is None:
            r.append(f"{name} missing")
        elif v < lo:
            r.append(f"{name}={v}<{lo}")

    floor("valid_tool_call_pct", m.valid_tool_call_pct, th.min_valid_tool_call_pct)
    floor("think_presence_pct", m.think_presence_pct, th.min_think_presence_pct)
    floor("question_yield", m.question_yield, th.min_question_yield)
    floor("q_per_hour", m.q_per_hour, th.min_q_per_hour)
    if m.over_cutoff_pct is None:
        r.append("over_cutoff_pct missing (no context report)")
    elif m.over_cutoff_pct > th.max_over_cutoff_pct:
        r.append(f"over_cutoff_pct={m.over_cutoff_pct}>{th.max_over_cutoff_pct}")
    if m.at_cap_pct is not None and m.at_cap_pct > th.max_at_cap_pct:
        r.append(
            f"at_cap_pct={m.at_cap_pct}>{th.max_at_cap_pct} (raise max_completion_len?)"
        )
    return r


def _is_teacher(row: dict[str, Any]) -> bool:
    # rows without these keys (older telemetry) count as teacher calls
    return row.get("model_key", "teacher") == "teacher" and row.get(
        "phase", "sft_generate"
    ) in ("sft_generate", None)


def at_cap_stats(telemetry: Path, max_tokens: int) -> tuple[float | None, int]:
    """(% of answered teacher calls whose output reached ``max_tokens``, calls)."""
    calls = at_cap = 0
    with telemetry.open(encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict) or not _is_teacher(row):
                continue
            out = row.get("output_tokens")
            if not isinstance(out, int) or out <= 0:
                continue
            calls += 1
            at_cap += out >= max_tokens
    return (round(100.0 * at_cap / calls, 2) if calls else None), calls


def exchange_cap_stats(exchanges: Path, max_tokens: int) -> tuple[float | None, int]:
    """Like at_cap_stats, from exchanges.jsonl (finish_reason / completion_tokens)."""
    calls = at_cap = 0
    with exchanges.open(encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            out = row.get("completion_tokens")
            if not isinstance(out, int) or out <= 0:
                continue
            calls += 1
            at_cap += out >= max_tokens or row.get("finish_reason") == "length"
    return (round(100.0 * at_cap / calls, 2) if calls else None), calls


def run_stats_hours(path: Path) -> float | None:
    """generate.py's own generation time (run_stats.json elapsed_s), hours."""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    s = _num(d.get("elapsed_s")) if isinstance(d, dict) else None
    return s / 3600.0 if s and s > 0 else None


def gen_window_hours(telemetry: Path) -> float | None:
    """Hours from the first teacher call's start to the last one's end."""
    start = end = None
    with telemetry.open(encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict) or not _is_teacher(row):
                continue
            try:
                ts = datetime.fromisoformat(str(row["ts"])).timestamp()
            except (KeyError, ValueError):
                continue
            lat = _num(row.get("latency_s")) or 0.0
            start = ts - lat if start is None else min(start, ts - lat)
            end = ts if end is None else max(end, ts)
    if start is None or end is None or end <= start:
        return None
    return (end - start) / 3600.0


def count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for line in f if line.strip())


def decide(
    report_path: Path,
    *,
    cutoff: int,
    max_tokens: int | None = None,
    pool: Path | None = None,
    thresholds: GateThresholds | None = None,
    now: datetime | None = None,
) -> GateDecision:
    raw = report_path.read_bytes()
    report = json.loads(raw)
    if not isinstance(report, dict):
        raise ValueError(f"{report_path}: not a JSON object")
    th = thresholds or GateThresholds()
    m = read_metrics(report, cutoff)
    probe = report_path.parent
    tel = probe / "telemetry" / "llm_calls.jsonl"
    exch = probe / "exchanges.jsonl"
    hours, source = (
        (gen_window_hours(tel), "telemetry") if tel.is_file() else (None, "")
    )
    if not hours:
        hours, source = run_stats_hours(probe / "run_stats.json"), "run_stats"
    if hours and m.questions_done:
        m = m.model_copy(
            update={
                "q_per_hour": round(m.questions_done / hours, 1),
                "gen_window_h": round(hours, 3),
                "speed_source": source,
            }
        )
    elif m.q_per_hour is not None:
        m = m.model_copy(update={"speed_source": "report"})
    if max_tokens is not None:
        pct, n = None, 0
        if tel.is_file():
            pct, n = at_cap_stats(tel, max_tokens)
        if pct is None and exch.is_file():
            pct, n = exchange_cap_stats(exch, max_tokens)
        m = m.model_copy(update={"at_cap_pct": pct, "llm_calls": n})
    reasons = check(m, th)
    if max_tokens is not None and m.at_cap_pct is None:
        reasons.append(f"at_cap_pct missing (no teacher calls in {tel} or {exch})")
    n_pool = count_lines(pool) if pool is not None else None
    hours = (
        round(n_pool / m.q_per_hour, 1) if n_pool is not None and m.q_per_hour else None
    )
    return GateDecision(
        decision="failed" if reasons else "approved",
        t=(now or datetime.now(UTC)).isoformat(timespec="seconds"),
        reasons=reasons,
        metrics=m,
        thresholds=th,
        cutoff=cutoff,
        pool_questions=n_pool,
        projected_gen_hours=hours,
        probe_report_sha256=hashlib.sha256(raw).hexdigest(),
    )


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def run(
    probe_dir: Path,
    *,
    cutoff: int,
    max_tokens: int | None = None,
    pool: Path | None = None,
    thresholds: GateThresholds | None = None,
) -> tuple[int, dict[str, Any]]:
    """Apply the gate in ``probe_dir``; -> (exit code, summary for stdout)."""
    approved = probe_dir / "APPROVED"
    if (probe_dir / "VETO").exists():
        return EXIT_VETO, {"decision": "veto"}
    if approved.exists():
        return EXIT_OK, {"decision": "approved-before", "file": str(approved)}
    report = probe_dir / "probe_report.json"
    if not report.is_file() or (pool is not None and not pool.is_file()):
        return EXIT_INPUT, {"decision": "error", "error": "missing input"}
    try:
        d = decide(
            report,
            cutoff=cutoff,
            max_tokens=max_tokens,
            pool=pool,
            thresholds=thresholds,
        )
    except (ValueError, OSError) as e:
        return EXIT_INPUT, {"decision": "error", "error": type(e).__name__}
    text = d.model_dump_json(indent=1) + "\n"
    failed = probe_dir / "GATE_FAILED.json"
    summary = {
        "decision": d.decision,
        "reasons": d.reasons,
        "projected_gen_hours": d.projected_gen_hours,
        "q_per_hour": d.metrics.q_per_hour,
        "q_per_hour_report": d.metrics.q_per_hour_report,
        "gen_window_h": d.metrics.gen_window_h,
        "speed_source": d.metrics.speed_source,
        "question_yield": d.metrics.question_yield,
        "at_cap_pct": d.metrics.at_cap_pct,
    }
    if d.decision == "approved":
        failed.unlink(missing_ok=True)
        _write_atomic(approved, text)
        return EXIT_OK, summary
    _write_atomic(failed, text)
    return EXIT_FAILED, summary


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--probe-dir", type=Path, required=True)
    p.add_argument("--pool", type=Path, default=None, help="for projected hours")
    p.add_argument("--cutoff", type=int, default=20480, help="training cutoff_len")
    p.add_argument(
        "--max-tokens", type=int, default=None, help="per-call cap the probe ran with"
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    a = _parse_args(argv)
    rc, summary = run(
        a.probe_dir, cutoff=a.cutoff, max_tokens=a.max_tokens, pool=a.pool
    )
    print(json.dumps(summary))
    return rc


if __name__ == "__main__":
    sys.exit(main())
