"""Turn one generation run into a single offline HTML page of full traces.

Reads RUN_DIR/records-*.jsonl (what SFT trains on) and, if present,
filtered.verdicts.jsonl. The page needs no server, login or network.

    python -m mas_deepr_eden.obs.viewer RUN_DIR --prompts PROMPTS.jsonl
        [--verdicts VERDICTS.jsonl] [--out RUN_DIR/traces.html]
"""

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mas_deepr_eden.data.prompt_pool import source_group
from mas_deepr_eden.obs.summarize import read_jsonl
from mas_deepr_eden.obs.traces import base_question_id, read_prompts
from mas_deepr_eden.sft.schema import PromptItem

Row = dict[str, Any]

_TEMPLATE = Path(__file__).with_name("viewer.html")
_PLACEHOLDER = "__TRACE_DATA__"


def _first_seq(record: Row) -> int:
    return int(record["metadata"].get("first_seq") or 0)


def build_traces(
    records: Iterable[Row],
    prompts: Mapping[str, PromptItem],
    verdicts: Mapping[str, Row],
) -> list[Row]:
    """One entry per trajectory: question, verdict, agent calls in call order."""
    by_sample: dict[str, list[Row]] = defaultdict(list)
    for record in records:
        sample_id = record["metadata"].get("sample_id") or record["question_id"]
        by_sample[sample_id].append(record)

    traces: list[Row] = []
    for sample_id, calls in by_sample.items():
        calls.sort(key=_first_seq)
        item = prompts.get(base_question_id(sample_id))
        traces.append(
            {
                "id": sample_id,
                "source": source_group(item) if item else calls[0]["source"],
                "kind": calls[0]["metadata"].get("kind") or "",
                "model": calls[0].get("teacher_model") or "",
                "question": item.prompt if item else "",
                "gold": item.answer if item else None,
                "aliases": item.answer_aliases if item else [],
                "verdict": verdicts.get(sample_id),
                "calls": [
                    {
                        "role": call["role"],
                        "messages": call["messages"],
                        "tools": [t["function"] for t in call.get("tools") or []],
                        "meta": call["metadata"],
                    }
                    for call in calls
                ],
            }
        )
    return sorted(traces, key=lambda t: (t["source"], t["kind"], t["id"]))


def _verdict_id(row: Row) -> str:
    index = int(row.get("sample_index") or 0)
    return f"{row['question_id']}#s{index}" if index else str(row["question_id"])


def render(title: str, traces: list[Row]) -> str:
    # "<" escaped: fetched web text may contain "</script>".
    payload = json.dumps({"title": title, "traces": traces}, ensure_ascii=False)
    template = _TEMPLATE.read_text(encoding="utf-8")
    return template.replace(_PLACEHOLDER, payload.replace("<", "\\u003c"))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--verdicts", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    run_dir: Path = args.run_dir
    files = sorted(run_dir.glob("records-*.jsonl"))
    if not files:
        parser.error(f"no records-*.jsonl in {run_dir}")
    verdict_path: Path = args.verdicts or run_dir / "filtered.verdicts.jsonl"
    verdicts = (
        {_verdict_id(row): row for row in read_jsonl(verdict_path)}
        if verdict_path.is_file()
        else {}
    )
    records = (row for path in files for row in read_jsonl(path))
    traces = build_traces(records, read_prompts(args.prompts), verdicts)
    out: Path = args.out or run_dir / "traces.html"
    out.write_text(render(run_dir.name, traces), encoding="utf-8")
    print(f"{len(traces)} traces -> {out}")


if __name__ == "__main__":
    main()
