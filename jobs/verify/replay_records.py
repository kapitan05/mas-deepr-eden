"""Before/after on already-assembled records (no raw exchanges were kept).

Applies the assemble fixes at record level (tools from same-role records of
the run, guard nudge folded into the last tool result, invalid-call removal)
and reports export and filter outcomes.
Usage: replay_records.py RECORDS.jsonl. Prints counts only.
"""

import json
import sys
from collections import Counter

from mas_deepr_eden.sft.assemble import (
    drop_invalid_tool_calls,
    fold_forced_final,
    read_jsonl,
)
from mas_deepr_eden.sft.export_llamafactory import ExportError, to_sharegpt
from mas_deepr_eden.sft.filter import record_reject_reasons
from mas_deepr_eden.sft.schema import SFTRecord, ToolSpec


def stats(records: list[SFTRecord]) -> dict[str, object]:
    export: Counter[str] = Counter()
    reject: Counter[str] = Counter()
    calls = invalid = 0
    for record in records:
        offered = {str(t.function.get("name")) for t in record.tools}
        for message in record.messages:
            for call in message.tool_calls or []:
                calls += 1
                invalid += call.function.name not in offered
        try:
            to_sharegpt(record)
            export["ok"] += 1
        except ExportError as exc:
            export[str(exc).split(",")[0][:40]] += 1
        reject.update(record_reject_reasons(record) or ["keep"])
    return {
        "records": len(records),
        "empty_tools": sum(not r.tools for r in records if r.role != "manager"),
        "tool_calls": calls,
        "calls_not_offered": invalid,
        "export": dict(export),
        "filter": dict(reject),
    }


def fixed(records: list[SFTRecord]) -> list[SFTRecord]:
    role_tools: dict[str, list[ToolSpec]] = {}
    for record in records:
        if record.tools:
            role_tools.setdefault(record.role, record.tools)
    out = []
    for record in records:
        tools = record.tools or role_tools.get(record.role, [])
        offered = {str(t.function.get("name")) for t in tools}
        messages, _ = fold_forced_final(record.messages)
        messages, _ = drop_invalid_tool_calls(messages, offered)
        out.append(record.model_copy(update={"tools": tools, "messages": messages}))
    return out


def main() -> None:
    records = list(read_jsonl(sys.argv[1], SFTRecord))
    for role in ("browser", "synthesizer"):
        subset = [r for r in records if r.role == role]
        print(json.dumps({"role": role, "before": stats(subset)}))
        print(json.dumps({"role": role, "after": stats(fixed(subset))}))


if __name__ == "__main__":
    main()
