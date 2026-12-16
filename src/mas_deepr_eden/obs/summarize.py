"""Summarize one run's JSONL telemetry; optionally push it to W&B.

Reads whatever exists under RUN_DIR (generation, filter, GRPO, eval):
    telemetry/llm_calls.jsonl | telemetry.jsonl   per-LLM-call records
    telemetry/tool_calls.jsonl | tool_calls.jsonl per-tool-call records
    telemetry/judge_calls.jsonl                   judge calls
    requests.jsonl (GRPO) | exchanges.jsonl (gen) per-LLM-request rows
    run_stats.json, filtered.stats.json           counters
    rollouts.jsonl                                GRPO rollout traces
Writes RUN_DIR/summary.json and prints it (numbers only, no text).

    python -m mas_deepr_eden.obs.summarize RUN_DIR [--wandb-project P]
        [--name NAME] [--job-type generate|grpo|eval] [--prompts PROMPTS.jsonl]

With exchanges.jsonl present, also one row per trace (``traces``) and a
per-source health summary with gate verdicts (``by_source``), see
``obs/traces.py``. ``--prompts`` maps question ids to source groups.
"""

import argparse
import json
import logging
import os
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

Row = dict[str, Any]


def read_jsonl(path: Path) -> Iterator[Row]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def _first(run_dir: Path, *names: str) -> Path | None:
    return next((run_dir / n for n in names if (run_dir / n).is_file()), None)


def quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return float(ordered[min(len(ordered) - 1, int(q * len(ordered)))])


def _stats(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": round(sum(values) / len(values), 3) if values else 0.0,
        "p50": round(quantile(values, 0.5), 3),
        "p90": round(quantile(values, 0.9), 3),
        "max": round(max(values), 3) if values else 0.0,
    }


def summarize_llm(rows: Iterable[Row]) -> dict[str, Row]:
    """Per role: calls, error %, token and latency distributions.

    Note: mas-deepr records one row per agent run, so tokens are summed over
    that run's tool loop, not per HTTP request.
    """
    groups: defaultdict[str, list[Row]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("role") or "?")].append(row)
    out: dict[str, Row] = {}
    for role, items in sorted(groups.items()):
        errors = sum(bool(r.get("error")) for r in items)
        out[role] = {
            "calls": len(items),
            "error_pct": round(100 * errors / len(items), 2),
            "input_tokens": _stats([float(r.get("input_tokens") or 0) for r in items]),
            "output_tokens": _stats(
                [float(r.get("output_tokens") or 0) for r in items]
            ),
            "latency_s": _stats([float(r.get("latency_s") or 0) for r in items]),
            "cost_usd": round(sum(float(r.get("cost_usd") or 0) for r in items), 4),
        }
    return out


def summarize_tools(rows: Iterable[Row]) -> dict[str, Row]:
    """Per tool: calls, error %, latency; error kinds by prefix."""
    groups: defaultdict[str, list[Row]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("tool_name") or "?")].append(row)
    out: dict[str, Row] = {}
    for tool, items in sorted(groups.items()):
        kinds: defaultdict[str, int] = defaultdict(int)
        for r in items:
            error = str(r.get("error") or "")
            if error:
                kinds[error_kind(error)] += 1
        errors = sum(kinds.values())
        out[tool] = {
            "calls": len(items),
            "error_pct": round(100 * errors / len(items), 2),
            "errors_by_kind": dict(kinds),
            "latency_s": _stats([float(r.get("latency_s") or 0) for r in items]),
        }
    return out


def error_kind(error: str) -> str:
    lowered = error.lower()
    for needle, kind in (
        ("rate limit", "rate_limited"),  # most specific first
        ("429", "rate_limited"),
        ("fetch_failed", "fetch_failed"),
        ("timeout", "timeout"),
        ("mcp_call_failed", "mcp_call_failed"),
    ):
        if needle in lowered:
            return kind
    return "other"


def summarize_rollouts(rows: Iterable[Row]) -> Row:
    items = list(rows)
    if not items:
        return {}
    return {
        "rollouts": len(items),
        "turns": _stats([float(r.get("turns", 0)) for r in items]),
        "sub_questions": _stats([float(r.get("sub_questions", 0)) for r in items]),
        "max_prompt_tokens": _stats(
            [float(r.get("max_prompt_tokens", 0)) for r in items]
        ),
        "seconds": _stats([float(r.get("seconds", 0)) for r in items]),
        "empty_answer_pct": round(
            100 * sum(not r.get("answer") for r in items) / len(items), 2
        ),
    }


def summarize_requests(rows: Iterable[Row]) -> dict[str, Row]:
    """Per role, per LLM request: real prompt size (context), output size,
    finish reasons, tool calls and calls to tools that were not offered."""
    groups: defaultdict[str, list[Row]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("role") or "?")].append(row)
    out: dict[str, Row] = {}
    for role, items in sorted(groups.items()):
        finish: defaultdict[str, int] = defaultdict(int)
        for r in items:
            finish[str(r.get("finish_reason"))] += 1
        calls = sum(len(r.get("tool_calls") or []) for r in items)
        invalid = sum(len(r.get("invalid_tool_calls") or []) for r in items)
        out[role] = {
            "requests": len(items),
            "prompt_tokens": _stats(
                [float(r.get("prompt_tokens") or 0) for r in items]
            ),
            "output_tokens": _stats(
                [float(r.get("output_tokens") or 0) for r in items]
            ),
            "finish_reason": dict(finish),
            "tool_calls": calls,
            "invalid_tool_call_pct": round(100 * invalid / calls, 2) if calls else 0.0,
        }
    return out


def exchange_requests(path: Path) -> Iterator[Row]:
    """Generation: raw ``Exchange`` rows -> per-request rows (role by prompt)."""
    from mas_deepr_eden.sft.assemble import identify_role

    for ex in read_jsonl(path):
        messages = ex.get("request_messages") or []
        offered = {str(t["function"].get("name")) for t in ex.get("tools") or []}
        system = (messages[0].get("content") or "") if messages else ""
        role = identify_role(system, sorted(offered))
        called = [
            c["function"]["name"]
            for c in (ex.get("response") or {}).get("tool_calls") or []
        ]
        yield {
            "role": role[0] if role else "unknown",
            "prompt_tokens": ex.get("prompt_tokens", 0),
            "output_tokens": ex.get("completion_tokens", 0),
            "finish_reason": ex.get("finish_reason"),
            "tool_calls": called,
            "invalid_tool_calls": [n for n in called if n not in offered],
        }


def summarize_run(run_dir: Path, prompts_path: Path | None = None) -> Row:
    summary: Row = {"run_dir": str(run_dir)}
    llm = _first(run_dir, "telemetry/llm_calls.jsonl", "telemetry.jsonl")
    if llm:
        summary["llm"] = summarize_llm(read_jsonl(llm))
    tools = _first(run_dir, "telemetry/tool_calls.jsonl", "tool_calls.jsonl")
    if tools:
        summary["tools"] = summarize_tools(read_jsonl(tools))
    judge = _first(run_dir, "telemetry/judge_calls.jsonl")
    if judge:
        summary["judge"] = summarize_llm(read_jsonl(judge))
    requests = _first(run_dir, "requests.jsonl")
    exchanges = _first(run_dir, "exchanges.jsonl")
    if requests:
        summary["requests"] = summarize_requests(read_jsonl(requests))
    elif exchanges:
        summary["requests"] = summarize_requests(exchange_requests(exchanges))
    if exchanges:
        from mas_deepr_eden.obs.traces import read_prompts, source_summary, trace_rows

        verdicts = _first(run_dir, "filtered.verdicts.jsonl")
        rows = trace_rows(
            exchanges=read_jsonl(exchanges),
            tool_rows=read_jsonl(tools) if tools else (),
            verdicts=read_jsonl(verdicts) if verdicts else (),
            prompts=read_prompts(prompts_path) if prompts_path else None,
        )
        summary["by_source"] = source_summary(rows)
        summary["traces"] = rows
    rollouts = _first(run_dir, "rollouts.jsonl")
    if rollouts:
        summary["rollouts"] = summarize_rollouts(read_jsonl(rollouts))
    for name in ("run_stats.json", "filtered.stats.json"):
        path = run_dir / name
        if path.is_file():
            summary[name.removesuffix(".json")] = json.loads(path.read_text())
    return summary


def flatten(data: Row, prefix: str = "") -> dict[str, float]:
    """Nested numbers -> {"tools/fetch_page/error_pct": 1.2, ...} for W&B.

    Lists (per-trace rows) are skipped: they go to tables, not the summary.
    """
    out: dict[str, float] = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, f"{name}/"))
        elif isinstance(value, int | float):  # bool included
            out[name] = float(value)
    return out


def _table_rows(section: Row) -> list[Row]:
    return [{"name": name, **flatten(values)} for name, values in section.items()]


def push_to_wandb(summary: Row, *, project: str, name: str, job_type: str) -> bool:
    if not os.environ.get("WANDB_API_KEY"):
        logger.info("WANDB_API_KEY not set: summary kept local only")
        return False
    try:
        import wandb

        run = wandb.init(project=project, name=name, job_type=job_type, reinit=True)
        run.summary.update(flatten(summary))
        sections: list[tuple[str, list[Row]]] = [
            (section, _table_rows(summary.get(section) or {}))
            for section in ("llm", "requests", "tools", "judge")
        ]
        sources = summary.get("by_source") or {}
        sections.append(
            (
                "source",
                [
                    {
                        "name": name,
                        **values,
                        "reject_reasons": str(values.get("reject_reasons")),
                    }
                    for name, values in sources.items()
                ],
            )
        )
        sections.append(("trace", list(summary.get("traces") or [])))
        for section, rows in sections:
            if rows:
                names = sorted(
                    {k for row in rows for k in row}, key=lambda k: k != "name"
                )
                table = wandb.Table(columns=list[str | int](names))
                for row in rows:
                    table.add_data(*(row.get(c) for c in names))
                run.log({f"{section}_table": table})
        run.finish()
    except Exception as exc:
        logger.warning("W&B upload failed: %s", exc)
        return False
    return True


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--wandb-project")
    parser.add_argument("--name")
    parser.add_argument("--job-type", default="run")
    parser.add_argument("--prompts", type=Path, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    summary = summarize_run(args.run_dir, args.prompts)
    (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    printable = {k: v for k, v in summary.items() if k != "traces"}
    print(json.dumps(printable))
    if args.wandb_project:
        push_to_wandb(
            summary,
            project=args.wandb_project,
            name=args.name or args.run_dir.name,
            job_type=args.job_type,
        )


if __name__ == "__main__":
    main()
