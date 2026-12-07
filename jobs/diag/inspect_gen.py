"""What a generation run really did: sequences, tool calls, context, errors.

Usage: python inspect_gen.py RUN_DIR OUT_DIR [LOG ...]
Stdout gets counts only. Example sequences go to OUT_DIR/examples.
"""

import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def rows(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def pct(values: list[float]) -> str:
    if not values:
        return "n=0"
    v = sorted(values)
    at = lambda q: v[min(len(v) - 1, int(q * len(v)))]  # noqa: E731
    return f"n={len(v)} p50={at(0.5):.0f} p90={at(0.9):.0f} max={v[-1]:.0f}"


def over(values: list[float], limit: int) -> str:
    share = 100 * sum(v > limit for v in values) / max(len(values), 1)
    return f">{limit}: {share:.1f}%"


def telemetry(run: Path) -> None:
    llm = list(rows(run / "telemetry" / "llm_calls.jsonl"))
    by_role: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for call in llm:
        by_role[call.get("role", "?")].append(call)
    for role, calls in sorted(by_role.items()):
        inputs = [float(c.get("input_tokens") or 0) for c in calls]
        print(f"LLM {role} input_tokens {pct(inputs)}", end=" ")
        print(" ".join(over(inputs, n) for n in (6000, 24576, 28672)))
        print(f"LLM {role} latency_s {pct([c.get('latency_s') or 0 for c in calls])}")
        errors = Counter(str(c["error"])[:60] for c in calls if c.get("error"))
        if errors:
            print(f"LLM {role} errors {dict(errors.most_common(4))}")
    tools = list(rows(run / "telemetry" / "tool_calls.jsonl"))
    by_tool: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for call in tools:
        by_tool[call.get("tool_name", "?")].append(call)
    for name, calls in sorted(by_tool.items()):
        failed = [c for c in calls if c.get("error")]
        limited = sum("429" in str(c["error"]) for c in failed)
        latency = pct([c.get("latency_s") or 0 for c in calls])
        print(
            f"TOOL {name} calls={len(calls)} errors={len(failed)} "
            f"http429={limited} latency_s {latency}"
        )


def sequences(run: Path, out: Path) -> None:
    called: defaultdict[str, Counter[str]] = defaultdict(Counter)
    bad: Counter[str] = Counter()
    unoffered: Counter[str] = Counter()
    chars: defaultdict[str, list[float]] = defaultdict(list)
    examples: dict[str, dict[str, Any]] = {}
    for shard in sorted(run.glob("records-*.jsonl")):
        for record in rows(shard):
            role = record["role"]
            names: dict[str, str] = {}
            offered = {t["function"]["name"] for t in record.get("tools") or []}
            n_calls = 0
            for message in record["messages"]:
                for call in message.get("tool_calls") or []:
                    names[call["id"]] = call["function"]["name"]
                    called[role][call["function"]["name"]] += 1
                    n_calls += 1
                    unoffered[role] += call["function"]["name"] not in offered
                content = message.get("content") or ""
                if message["role"] == "tool" and re.search(
                    r"mcp_call_failed|429|Too Many Requests", content[:600]
                ):
                    bad[names.get(message.get("tool_call_id", ""), "?")] += 1
            chars[role].append(
                sum(len(m.get("content") or "") for m in record["messages"])
            )
            # keep the richest example of each role
            if n_calls >= examples.get(role, {}).get("_calls", -1):
                examples[role] = {**record, "_calls": n_calls}
    for role, values in sorted(chars.items()):
        print(f"SEQ {role} chars {pct(values)} tool_calls={dict(called[role])}")
    print(f"SEQ calls to tools not offered, by role: {dict(unoffered)}")
    print(f"SEQ tool results that look failed, by tool: {dict(bad)}")
    out.mkdir(parents=True, exist_ok=True)
    for role, record in examples.items():
        (out / f"{role}.json").write_text(json.dumps(record, indent=2))


def logs(paths: list[Path]) -> None:
    patterns = {
        "429": r"\b429\b|Too Many Requests",
        "403": r"\b403\b",
        "semantic_scholar": r"semantic.?scholar.*(fail|error)",
        "context_overflow": r"maximum context length|context_length_exceeded",
        "mcp_call_failed": r"mcp call failed",
    }
    for path in paths:
        counts: Counter[str] = Counter()
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                counts.update(
                    k for k, p in patterns.items() if re.search(p, line, re.I)
                )
        print(f"LOG {path.name} {dict(counts)}")


def main() -> None:
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    done = Counter(r.get("status") for r in rows(run / "done.jsonl"))
    failed = Counter(r.get("error") for r in rows(run / "failed.jsonl"))
    print(f"RUN done={dict(done)} failed={dict(failed)}")
    telemetry(run)
    sequences(run, out / "examples")
    logs([Path(p) for p in sys.argv[3:] if Path(p).is_file()])


if __name__ == "__main__":
    main()
