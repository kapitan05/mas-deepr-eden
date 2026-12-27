"""Per-trace health rows and per-source gates for a generation run.

One row per sample (pipeline run), joined from what the run already writes:

    exchanges.jsonl            every LLM request/response (needs exchanges_path)
    telemetry/tool_calls.jsonl tool calls + errors (by question_id)
    filtered.verdicts.jsonl    filter verdict per trajectory (sft.filter)
    prompts JSONL              source group + answer kind per question

Rows go to W&B as ``trace_table`` (sort by any column to find the bad
traces, then open the Weave trace with the same question id). Aggregates per
source group go to ``source_table`` with pass/fail against ``GATES``
(docs/plan/trace-probe.md, Step 4). No prompt or answer text is logged except
the benchmark question itself (public dataset text, truncated).
"""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mas_deepr_eden.data.prompt_pool import source_group
from mas_deepr_eden.sft.schema import PromptItem

Row = dict[str, Any]

_SAMPLE_SUFFIX = re.compile(r"#s\d+$")
# Tool-call text that leaked into content (Hermes tags, gpt-oss harmony).
_LEAK_RE = re.compile(r"<tool_call>|<\|call\|>|to=functions\.", re.IGNORECASE)
PROMPT_PREVIEW_CHARS = 160


@dataclass(frozen=True)
class Gate:
    metric: str
    op: str  # "<" | "<=" | ">="
    value: float

    def ok(self, observed: float) -> bool:
        if self.op == "<":
            return observed < self.value
        if self.op == "<=":
            return observed <= self.value
        return observed >= self.value


GATES: tuple[Gate, ...] = (
    Gate("invalid_call_pct", "<", 2.0),
    Gate("tool_error_pct", "<", 5.0),
    Gate("length_finishes", "<=", 0.0),
    Gate("final_turn_leak_pct", "<", 5.0),
    Gate("browser_no_tool_calls_pct", "<", 5.0),
    Gate("calls_without_reason_pct", "<", 10.0),
    Gate("yield_pct", ">=", 60.0),
)


def base_question_id(sample_id: str) -> str:
    return _SAMPLE_SUFFIX.sub("", sample_id)


@dataclass
class _Trace:
    sample_id: str
    requests: int = 0
    by_role: Counter[str] = field(default_factory=Counter)
    max_prompt: dict[str, int] = field(default_factory=dict)
    max_completion: int = 0
    tool_calls: int = 0
    invalid_calls: Counter[str] = field(default_factory=Counter)
    length_finishes: int = 0
    final_turns: int = 0
    final_turn_leaks: int = 0
    browser_requests_with_tools: int = 0
    browser_runs_without_calls: int = 0
    call_turns: int = 0
    call_turns_without_reason: int = 0
    thinking_turns: int = 0
    reasoning_chars: int = 0


def _called(response: Mapping[str, Any]) -> list[str]:
    calls = response.get("tool_calls") or []
    return [str((c.get("function") or {}).get("name")) for c in calls]


def traces_from_exchanges(rows: Iterable[Row]) -> dict[str, _Trace]:
    """Fold raw ``Exchange`` rows into one ``_Trace`` per sample id."""
    from mas_deepr_eden.sft.assemble import identify_role

    traces: dict[str, _Trace] = {}
    browser_calls: defaultdict[str, int] = defaultdict(int)
    for ex in rows:
        sample_id = str(ex.get("question_id") or "unknown")
        trace = traces.setdefault(sample_id, _Trace(sample_id))
        messages = ex.get("request_messages") or []
        offered = {str(t["function"].get("name")) for t in ex.get("tools") or []}
        system = (messages[0].get("content") or "") if messages else ""
        identified = identify_role(system, sorted(offered))
        role = identified[0] if identified else "unknown"
        response = ex.get("response") or {}
        called = _called(response)
        prompt_tokens = int(ex.get("prompt_tokens") or 0)

        trace.requests += 1
        trace.by_role[role] += 1
        trace.max_prompt[role] = max(trace.max_prompt.get(role, 0), prompt_tokens)
        trace.max_completion = max(
            trace.max_completion, int(ex.get("completion_tokens") or 0)
        )
        trace.tool_calls += len(called)
        trace.invalid_calls.update(n for n in called if n not in offered)
        if ex.get("finish_reason") == "length":
            trace.length_finishes += 1
        reasoning = str(response.get("reasoning_content") or "").strip()
        if reasoning:
            trace.thinking_turns += 1
            trace.reasoning_chars += len(reasoning)
        if called:
            trace.call_turns += 1
            if not str(response.get("content") or "").strip() and not reasoning:
                trace.call_turns_without_reason += 1
        if role == "browser":
            if offered:
                trace.browser_requests_with_tools += 1
                browser_calls[sample_id] += len(called)
            else:  # budget-exhausted final turn: tools removed
                trace.final_turns += 1
                content = str(response.get("content") or "")
                if called or _LEAK_RE.search(content):
                    trace.final_turn_leaks += 1
    for sample_id, trace in traces.items():
        if trace.browser_requests_with_tools and not browser_calls[sample_id]:
            trace.browser_runs_without_calls = 1
    return traces


def tool_errors_by_question(rows: Iterable[Row]) -> dict[str, Counter[str]]:
    """question_id -> Counter of {"calls", "<kind>"...} from tool telemetry."""
    from mas_deepr_eden.obs.summarize import error_kind

    out: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        counts = out[str(row.get("question_id") or "unknown")]
        counts["calls"] += 1
        if row.get("error"):
            counts[error_kind(str(row["error"]))] += 1
    return dict(out)


def trace_rows(
    *,
    exchanges: Iterable[Row],
    tool_rows: Iterable[Row] = (),
    verdicts: Iterable[Row] = (),
    prompts: Mapping[str, PromptItem] | None = None,
) -> list[Row]:
    """One flat row per sample: health numbers + filter verdict + source."""
    traces = traces_from_exchanges(exchanges)
    tools = tool_errors_by_question(tool_rows)
    verdict_by_sample: dict[str, Row] = {}
    for v in verdicts:
        index = int(v.get("sample_index") or 0)
        qid = str(v.get("question_id"))
        verdict_by_sample[qid if index == 0 else f"{qid}#s{index}"] = v
    rows: list[Row] = []
    for sample_id, t in sorted(traces.items()):
        qid = base_question_id(sample_id)
        item = (prompts or {}).get(qid)
        tool_counts = tools.get(sample_id, Counter())  # telemetry id = sample id
        tool_errors = sum(n for k, n in tool_counts.items() if k != "calls")
        verdict = verdict_by_sample.get(sample_id)
        reasons = sorted(
            {r for rs in (verdict or {}).get("record_rejects", {}).values() for r in rs}
        )
        rows.append(
            {
                "sample_id": sample_id,
                "source": source_group(item) if item else "unknown",
                "kind": item.kind if item else "",
                "question": (item.prompt[:PROMPT_PREVIEW_CHARS] if item else ""),
                "requests": t.requests,
                "browser_runs": t.by_role.get("browser", 0),
                "tool_calls": t.tool_calls,
                "invalid_calls": sum(t.invalid_calls.values()),
                "invalid_names": ",".join(sorted(t.invalid_calls)),
                "tool_errors": tool_errors,
                "tool_error_kinds": ",".join(
                    f"{k}:{n}" for k, n in sorted(tool_counts.items()) if k != "calls"
                ),
                "tool_calls_telemetry": tool_counts.get("calls", 0),
                "max_ctx_browser": t.max_prompt.get("browser", 0),
                "max_ctx_synthesizer": t.max_prompt.get("synthesizer", 0),
                "max_ctx_manager": t.max_prompt.get("manager", 0),
                "max_completion": t.max_completion,
                "length_finishes": t.length_finishes,
                "final_turns": t.final_turns,
                "final_turn_leaks": t.final_turn_leaks,
                "browser_no_tool_calls": t.browser_runs_without_calls,
                "call_turns": t.call_turns,
                "call_turns_without_reason": t.call_turns_without_reason,
                "thinking_turns": t.thinking_turns,
                "reasoning_chars": t.reasoning_chars,
                "kept": bool(verdict.get("kept")) if verdict else None,
                "reject_reason": (verdict or {}).get("reason") or "",
                "record_rejects": ",".join(reasons),
                "score": (verdict or {}).get("score"),
                "score_method": (verdict or {}).get("method") or "",
            }
        )
    return rows


def _pct(part: float, whole: float) -> float:
    return round(100 * part / whole, 2) if whole else 0.0


def _quantile(values: list[int], q: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def source_summary(rows: Iterable[Row]) -> dict[str, Row]:
    """Aggregate trace rows per source group (+ "all") and apply ``GATES``."""
    groups: defaultdict[str, list[Row]] = defaultdict(list)
    for row in rows:
        groups[str(row["source"])].append(row)
        groups["all"].append(row)
    out: dict[str, Row] = {}
    for source, items in sorted(groups.items()):
        calls = sum(r["tool_calls"] for r in items)
        tel_calls = sum(r["tool_calls_telemetry"] for r in items)
        finals = sum(r["final_turns"] for r in items)
        graded = [r for r in items if r["kept"] is not None]
        ctx = [r["max_ctx_browser"] for r in items if r["max_ctx_browser"]]
        reasons: Counter[str] = Counter(
            r["reject_reason"] for r in graded if r["reject_reason"]
        )
        summary: Row = {
            "samples": len(items),
            "tool_calls": calls,
            "invalid_call_pct": _pct(sum(r["invalid_calls"] for r in items), calls),
            "tool_error_pct": _pct(sum(r["tool_errors"] for r in items), tel_calls),
            "length_finishes": sum(r["length_finishes"] for r in items),
            "final_turn_leak_pct": _pct(
                sum(r["final_turn_leaks"] for r in items), finals
            ),
            "browser_no_tool_calls_pct": _pct(
                sum(r["browser_no_tool_calls"] for r in items), len(items)
            ),
            "calls_without_reason_pct": _pct(
                sum(r["call_turns_without_reason"] for r in items),
                sum(r["call_turns"] for r in items),
            ),
            "thinking_turn_pct": _pct(
                sum(r.get("thinking_turns", 0) for r in items),
                sum(r["requests"] for r in items),
            ),
            "reasoning_chars_p50": _quantile(
                [
                    int(r.get("reasoning_chars", 0))
                    for r in items
                    if r.get("reasoning_chars")
                ],
                0.5,
            ),
            "yield_pct": _pct(sum(bool(r["kept"]) for r in graded), len(graded)),
            "graded": len(graded),
            "ctx_browser_p50": _quantile(ctx, 0.5),
            "ctx_browser_p90": _quantile(ctx, 0.9),
            "ctx_browser_max": max(ctx, default=0),
            "reject_reasons": dict(reasons),
        }
        failed = [
            g.metric
            for g in GATES
            if not g.ok(float(summary[g.metric]))
            and not (g.metric == "yield_pct" and not graded)
        ]
        summary["gates_failed"] = ",".join(failed)
        summary["gates_ok"] = not failed
        out[source] = summary
    return out


def read_prompts(path: Path) -> dict[str, PromptItem]:
    items: dict[str, PromptItem] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = PromptItem.model_validate_json(line)
                items.setdefault(item.question_id, item)
    return items
