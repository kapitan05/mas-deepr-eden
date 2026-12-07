"""Observability: summaries from real-shaped telemetry; tracing is opt-in."""

import json
from pathlib import Path

import pytest

import mas_deepr_eden.obs.live as live
from mas_deepr_eden.obs.summarize import flatten, main, summarize_run


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_summary_per_role_and_tool(tmp_path: Path) -> None:
    _write(
        tmp_path / "telemetry" / "llm_calls.jsonl",
        [
            {
                "role": "browser",
                "input_tokens": 100,
                "output_tokens": 10,
                "latency_s": 1.0,
            },
            {
                "role": "browser",
                "input_tokens": 300,
                "output_tokens": 30,
                "latency_s": 3.0,
                "error": "x",
            },
            {
                "role": "manager",
                "input_tokens": 50,
                "output_tokens": 5,
                "latency_s": 0.5,
            },
        ],
    )
    _write(
        tmp_path / "telemetry" / "tool_calls.jsonl",
        [
            {
                "tool_name": "semantic_scholar_search",
                "latency_s": 2.0,
                "error": "[mcp_call_failed: ToolError: Rate limited]",
            },
            {"tool_name": "semantic_scholar_search", "latency_s": 1.0, "error": None},
            {
                "tool_name": "fetch_page",
                "latency_s": 4.0,
                "error": "[fetch_failed: timeout]",
            },
        ],
    )
    (tmp_path / "run_stats.json").write_text(json.dumps({"ok": 2, "failed": 1}))
    summary = summarize_run(tmp_path)
    assert summary["llm"]["browser"]["calls"] == 2
    assert summary["llm"]["browser"]["error_pct"] == 50.0
    assert summary["llm"]["browser"]["input_tokens"]["max"] == 300
    s2 = summary["tools"]["semantic_scholar_search"]
    assert s2["error_pct"] == 50.0 and s2["errors_by_kind"] == {"rate_limited": 1}
    assert summary["tools"]["fetch_page"]["errors_by_kind"] == {"fetch_failed": 1}
    assert summary["run_stats"] == {"ok": 2, "failed": 1}
    flat = flatten(summary)
    assert flat["tools/semantic_scholar_search/error_pct"] == 50.0
    assert "run_dir" not in flat  # strings are not metrics


def test_cli_writes_summary_without_wandb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    _write(tmp_path / "rollouts.jsonl", [{"turns": 5, "answer": "x", "seconds": 9}])
    main([str(tmp_path), "--wandb-project", "p"])
    written = json.loads((tmp_path / "summary.json").read_text())
    assert written["rollouts"]["rollouts"] == 1
    assert '"rollouts"' in capsys.readouterr().out


def test_live_is_off_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    assert live.LiveRun(name="n", job_type="t").active is False


def test_requests_section_counts_invalid_calls(tmp_path: Path) -> None:
    _write(
        tmp_path / "requests.jsonl",
        [
            {
                "role": "browser",
                "prompt_tokens": 4000,
                "output_tokens": 50,
                "finish_reason": "tool_calls",
                "tool_calls": ["web_search", "fetch_page"],
                "invalid_tool_calls": ["web_search"],
            },
            {
                "role": "browser",
                "prompt_tokens": 9000,
                "output_tokens": 200,
                "finish_reason": "stop",
                "tool_calls": [],
                "invalid_tool_calls": [],
            },
        ],
    )
    browser = summarize_run(tmp_path)["requests"]["browser"]
    assert browser["requests"] == 2
    assert browser["prompt_tokens"]["max"] == 9000
    assert browser["invalid_tool_call_pct"] == 50.0
    assert browser["finish_reason"] == {"tool_calls": 1, "stop": 1}
