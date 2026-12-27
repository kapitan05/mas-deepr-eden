"""Context-window report: what max length SFT and GRPO need (trace-probe Step 6).

Inputs (any mix): generation run dirs (``records-*.jsonl``, optional
``exchanges.jsonl``), a prompts JSONL for source groups, and optionally the
DR-Tulu SFT set for reference. Everything is re-tokenized with the STUDENT
tokenizer + chat template incl. tool schemas (what LLaMA-Factory sees); vLLM
``prompt_tokens`` in exchanges are teacher-tokenizer counts and only used
for the per-request view.

    python -m mas_deepr_eden.obs.context_report runs/gen/probe-gptoss \\
        runs/gen/probe-qwen --prompts runs/data/probe50.jsonl \\
        --tokenizer Qwen/Qwen3-4B-Instruct-2507 --drtulu --out context.json

Output: per role x source percentiles of the SFT row length, the share of
rows lost at each candidate cutoff, token share by message component
(system+tools / user / assistant / tool results), per-request prompt and
completion sizes (completion vs the GRPO per-request cap), and DR-Tulu's
``tokenized_length`` for the kept v2 sub-sources.
"""

import argparse
import json
import logging
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mas_deepr_eden.data.prompt_pool import DRTULU_V2_SUBSOURCES, source_group
from mas_deepr_eden.sft.schema import PromptItem, SFTRecord

logger = logging.getLogger(__name__)

Row = dict[str, Any]
CUTOFFS = (8192, 12288, 16384, 20480, 24576, 28672)
GRPO_COMPLETION_CAP = 2048  # jobs/grpo/mas_grpo.py max_completion_length
QUANTILES = (0.5, 0.9, 0.99)


def quantiles(values: Sequence[int]) -> Row:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    out: Row = {"n": len(ordered)}
    for q in QUANTILES:
        out[f"p{int(q * 100)}"] = ordered[min(len(ordered) - 1, int(q * len(ordered)))]
    out["max"] = ordered[-1]
    return out


def lost_at_cutoffs(values: Sequence[int]) -> dict[str, float]:
    """Percent of rows longer than each cutoff (they'd be dropped)."""
    n = len(values)
    return {
        str(c): round(100 * sum(v > c for v in values) / n, 2) if n else 0.0
        for c in CUTOFFS
    }


def length_table(lengths: Mapping[tuple[str, str], list[int]]) -> dict[str, Row]:
    """{"browser|musique": {n, p50, p90, p99, max, lost_pct: {...}}, ...}

    Adds "<role>|all" and "all|all" rollups.
    """
    merged: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    for (role, source), values in lengths.items():
        merged[(role, source)].extend(values)
        merged[(role, "all")].extend(values)
        merged[("all", "all")].extend(values)
    return {
        f"{role}|{source}": {**quantiles(v), "lost_pct": lost_at_cutoffs(v)}
        for (role, source), v in sorted(merged.items())
    }


def component_shares(
    records: Iterable[SFTRecord], count_text: Callable[[str], int]
) -> dict[str, Row]:
    """Per role: share of tokens by component (raw text, no template)."""
    totals: defaultdict[str, defaultdict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    for record in records:
        bucket = totals[record.role]
        bucket["tool_schemas"] += count_text(
            json.dumps([t.model_dump() for t in record.tools])
        )
        for message in record.messages:
            text = message.content or ""
            if message.role == "assistant" and message.tool_calls:
                text += json.dumps([c.model_dump() for c in message.tool_calls])
            bucket[message.role] += count_text(text)
            if message.reasoning_content:
                bucket["reasoning"] += count_text(message.reasoning_content)
    out: dict[str, Row] = {}
    for role, bucket in sorted(totals.items()):
        total = sum(bucket.values()) or 1
        out[role] = {k: round(100 * v / total, 1) for k, v in sorted(bucket.items())}
        out[role]["total_tokens"] = total
    return out


def request_view(
    exchanges: Iterable[Row], *, completion_cap: int = GRPO_COMPLETION_CAP
) -> dict[str, Row]:
    """Per role, per request (teacher tokenizer): prompt and completion sizes."""
    from mas_deepr_eden.sft.assemble import identify_role

    prompt: defaultdict[str, list[int]] = defaultdict(list)
    completion: defaultdict[str, list[int]] = defaultdict(list)
    for ex in exchanges:
        messages = ex.get("request_messages") or []
        offered = sorted(str(t["function"].get("name")) for t in ex.get("tools") or [])
        system = (messages[0].get("content") or "") if messages else ""
        role_how = identify_role(system, offered)
        role: str = role_how[0] if role_how else "unknown"
        prompt[role].append(int(ex.get("prompt_tokens") or 0))
        completion[role].append(int(ex.get("completion_tokens") or 0))
    out: dict[str, Row] = {}
    for name in sorted(prompt):
        comp = completion[name]
        out[name] = {
            "prompt_tokens": quantiles(prompt[name]),
            "completion_tokens": quantiles(comp),
            "completion_over_grpo_cap_pct": round(
                100 * sum(c > completion_cap for c in comp) / len(comp), 2
            )
            if comp
            else 0.0,
        }
    return out


def drtulu_reference(rows: Iterable[Mapping[str, object]]) -> dict[str, Row]:
    """DR-Tulu ``tokenized_length`` (their tokenizer, whole single-agent
    trajectory = one row) per sub-source, kept v2 sub-sources and all."""
    groups: defaultdict[str, list[int]] = defaultdict(list)
    for row in rows:
        length = row.get("tokenized_length")
        if not isinstance(length, int):
            continue
        source = str(row.get("source"))
        groups[source].append(length)
        groups["all"].append(length)
        if source in DRTULU_V2_SUBSOURCES:
            groups["v2_kept"].append(length)
    return {
        k: {**quantiles(v), "lost_pct": lost_at_cutoffs(v)}
        for k, v in sorted(groups.items())
    }


def recommend(table: Mapping[str, Row], *, max_loss_pct: float = 2.0) -> Row:
    """Smallest cutoff losing <= ``max_loss_pct`` of rows in EVERY role|source
    cell with >= 5 rows. Memory limits are checked separately (mem_probe)."""
    cells = [v for k, v in table.items() if v.get("n", 0) >= 5 and "all|" not in k]
    for cutoff in CUTOFFS:
        worst = max((c["lost_pct"][str(cutoff)] for c in cells), default=0.0)
        if worst <= max_loss_pct:
            return {"sft_cutoff": cutoff, "worst_cell_loss_pct": worst}
    return {"sft_cutoff": None, "note": f"no cutoff <= {CUTOFFS[-1]} meets the bar"}


def _read_records(run_dir: Path) -> list[SFTRecord]:
    files = sorted(run_dir.glob("records-*.jsonl")) or [run_dir / "filtered.jsonl"]
    records: list[SFTRecord] = []
    for path in files:
        if path.is_file():
            with path.open(encoding="utf-8") as handle:
                records.extend(
                    SFTRecord.model_validate_json(line)
                    for line in handle
                    if line.strip()
                )
    return records


def _read_jsonl(path: Path) -> Iterable[Row]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def build_report(
    run_dirs: Sequence[Path],
    *,
    prompts: Mapping[str, PromptItem],
    count_record: Callable[[SFTRecord], int],
    count_text: Callable[[str], int],
    drtulu_rows: Iterable[Mapping[str, object]] | None = None,
    completion_cap: int = GRPO_COMPLETION_CAP,
) -> Row:
    report: Row = {"runs": {}}
    for run_dir in run_dirs:
        records = _read_records(run_dir)
        lengths: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
        for record in records:
            item = prompts.get(record.question_id)
            source = source_group(item) if item else record.source
            lengths[(record.role, source)].append(count_record(record))
        table = length_table(lengths)
        run: Row = {
            "records": len(records),
            "sft_rows": table,
            "components": component_shares(records, count_text),
            "recommendation": recommend(table),
        }
        exchanges = run_dir / "exchanges.jsonl"
        if exchanges.is_file():
            run["requests"] = request_view(
                _read_jsonl(exchanges), completion_cap=completion_cap
            )
        report["runs"][run_dir.name] = run
    if drtulu_rows is not None:
        report["drtulu"] = drtulu_reference(drtulu_rows)
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--prompts", type=Path, default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--completion-cap", type=int, default=None)
    parser.add_argument("--drtulu", action="store_true", help="add DR-Tulu reference")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    from transformers import AutoTokenizer

    from mas_deepr_eden.obs.traces import read_prompts
    from mas_deepr_eden.sft.filter import hf_token_counter

    tokenizer_name = args.tokenizer
    thinking = args.thinking
    completion_cap = args.completion_cap
    if args.profile:
        from mas_deepr_eden.profiles import load_profile

        prof = load_profile(args.profile)
        tokenizer_name = tokenizer_name or prof.effective_tokenizer
        thinking = thinking or prof.thinking
        completion_cap = (
            completion_cap if completion_cap is not None else prof.max_completion_len
        )
    tokenizer_name = tokenizer_name or "Qwen/Qwen3-4B-Instruct-2507"
    completion_cap = (
        completion_cap if completion_cap is not None else GRPO_COMPLETION_CAP
    )

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    drtulu_rows = None
    if args.drtulu:
        from mas_deepr_eden.data.drtulu_sft import load_drtulu_rows

        drtulu_rows = load_drtulu_rows()
    report = build_report(
        args.run_dirs,
        prompts=read_prompts(args.prompts) if args.prompts else {},
        count_record=hf_token_counter(tokenizer_name, thinking=thinking),
        count_text=lambda text: len(tokenizer.encode(text, add_special_tokens=False)),
        drtulu_rows=drtulu_rows,
        completion_cap=completion_cap,
    )
    report["tokenizer"] = tokenizer_name
    report["thinking"] = thinking
    text = json.dumps(report, indent=1)
    if args.out:
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
