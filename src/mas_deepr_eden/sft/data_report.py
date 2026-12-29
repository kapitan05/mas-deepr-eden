"""Human-readable SFT data reports (thesis artifacts): what the filter kept,
what it rejected and why, a review sample, and benchmark contamination.

Two commands, both CPU-only, no network (benchmarks are passed as files)::

    # after sft.filter: reasons x source, examples per reason, audit sheet,
    # sampled offline trace viewer page
    python -m mas_deepr_eden.sft.data_report filter \
        --verdicts runs/gen/v2/filtered.verdicts.jsonl \
        --stats runs/gen/v2/filtered.stats.json \
        --prompts runs/data/prompts_v2.jsonl --records-dir runs/gen/v2 \
        --out-dir runs/gen/v2/report

    # training questions vs. eval questions: exact + word n-gram overlap
    python -m mas_deepr_eden.sft.data_report leakage \
        --prompts runs/data/prompts_v2.jsonl \
        --train-records runs/data/sft/mas_deepr_sft.records.jsonl \
        --eval indomain=runs/data/eval/indomain.jsonl \
        --eval frames_full=frames_full.jsonl --out-dir runs/data/sft/report

Outputs go to files only; stdout gets counts, never question or answer text.
"""

import argparse
import csv
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from mas_deepr_eden.data.prompt_pool import source_group
from mas_deepr_eden.obs.traces import read_prompts
from mas_deepr_eden.obs.viewer import build_traces, render
from mas_deepr_eden.sft.schema import PromptItem

Row = dict[str, Any]

ROLES = ("manager", "browser", "synthesizer")

# Plain-language meaning of every verdict (sft.filter); shown in the report.
REASON_HELP: dict[str, str] = {
    "kept": "best trajectory of its question, score >= threshold, records clean",
    "below_threshold": "answer judged wrong: short form EM/F1 (or judge) below the "
    "threshold, long form judged not adequate",
    "not_best": "another sample of the same question scored higher (one kept per "
    "question)",
    "tainted_trajectory": "the Synthesizer record, or a Browser record with a "
    "tool/citation error, was rejected -> whole trajectory dropped",
    "all_records_rejected": "every record of the trajectory failed a record rule",
    "uncited_answer": "long answer without any URL (lenient long-form check)",
    "ungrounded_answer": "short answer correct but not found in the tool results "
    "(possibly answered from memory)",
    "direct_answer": "Manager answered directly instead of planning research",
    "no_manager": "no Manager call recorded",
    "empty_manager_plan": "Manager returned an empty plan",
    "unparsable_manager_plan": "Manager plan without numbered steps",
    "no_synthesizer": "pipeline ended before the Synthesizer",
    "missing_final_answer": "short-form answer without a FINAL ANSWER line",
    "grading_error": "judge failed (retries exhausted)",
    "no_prompt_item": "question not in the prompt pool",
    "ungraded": "no way to grade (policy drop)",
    "no_judge": "judge needed but none configured",
    # record rules
    "mcp_call_failed": "a tool call failed at the MCP transport",
    "fetch_failed": "a page fetch failed and was not recovered later",
    "tool_error_result": "a tool returned an error",
    "unoffered_tool_call": "called a tool the role was not offered",
    "raw_tool_call_text": "tool-call markup leaked into assistant text",
    "removed_invalid_calls": "too many invalid tool calls were removed",
    "uncited_finding": "Browser report names no source it was shown",
    "unseen_url": "cites a URL never shown to it (possible hallucination)",
    "unsupported_number": "a number not present in the evidence",
    "browser_no_tool_calls": "Browser answered without searching",
    "call_without_reason": "tool call without a written reason",
    "empty_final_assistant": "empty final assistant turn",
    "too_many_tokens": "record longer than the training cutoff",
}
_FINAL = re.compile(r"FINAL ANSWER\s*:?\s*(.+)", re.IGNORECASE)


def scored_answer(text: str) -> str:
    """The FINAL ANSWER line (what short-form EM/F1 scores), else ''."""
    hits = _FINAL.findall(text)
    return hits[-1].strip() if hits else ""


_TEXT_CHARS = 600  # per field in examples / audit sheet
_NOTE_CHARS = 300


# -- small helpers -----------------------------------------------------------


def read_jsonl(path: Path) -> Iterator[Row]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def verdict_id(row: Mapping[str, Any]) -> str:
    """Trajectory id as records carry it (``metadata.sample_id``)."""
    index = int(row.get("sample_index") or 0)
    return f"{row['question_id']}#s{index}" if index else str(row["question_id"])


def record_sample_id(record: Mapping[str, Any]) -> str:
    meta = record.get("metadata") or {}
    return str(meta.get("sample_id") or record["question_id"])


def record_role(record_id: str) -> str:
    parts = record_id.split(":")
    for part in reversed(parts):
        if part in ROLES:
            return part
    return "other"


def clip(text: object, limit: int = _TEXT_CHARS) -> str:
    s = "" if text is None else str(text)
    s = " ".join(s.split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def md_cell(text: object) -> str:
    return clip(text).replace("|", "\\|")


def pct(part: int, whole: int) -> str:
    return f"{100.0 * part / whole:.1f}%" if whole else "-"


def message_text(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):  # content parts
        return " ".join(
            str(p.get("text", "")) for p in content if isinstance(p, Mapping)
        )
    return "" if content is None else str(content)


def final_answer(records: Sequence[Mapping[str, Any]]) -> str:
    """Last assistant text of the synthesizer (else of the last call)."""

    def last_assistant(record: Mapping[str, Any]) -> str:
        for message in reversed(record.get("messages") or []):
            if message.get("role") == "assistant" and message_text(message).strip():
                return message_text(message)
        return ""

    synth = [r for r in records if r.get("role") == "synthesizer"]
    pool = synth or sorted(
        records, key=lambda r: int((r.get("metadata") or {}).get("first_seq") or 0)
    )
    return last_assistant(pool[-1]) if pool else ""


# -- filter report -----------------------------------------------------------


def verdict_group(verdict: Mapping[str, Any], items: Mapping[str, PromptItem]) -> str:
    item = items.get(str(verdict["question_id"]))
    return source_group(item) if item else str(verdict.get("source") or "?")


def reason_of(verdict: Mapping[str, Any]) -> str:
    return "kept" if verdict.get("kept") else str(verdict.get("reason") or "unknown")


def aggregate(
    verdicts: Sequence[Mapping[str, Any]], items: Mapping[str, PromptItem]
) -> Row:
    """Counts only (JSON-safe): reasons x source, record rejects x role, scores."""
    by_source: dict[str, Counter[str]] = defaultdict(Counter)
    questions: dict[str, set[str]] = defaultdict(set)
    kept_questions: dict[str, set[str]] = defaultdict(set)
    record_rejects: dict[str, Counter[str]] = defaultdict(Counter)
    kept_methods: Counter[str] = Counter()
    kept_grounding: Counter[str] = Counter()
    score_bins: dict[str, Counter[str]] = defaultdict(Counter)
    for v in verdicts:
        group = verdict_group(v, items)
        reason = reason_of(v)
        by_source[group][reason] += 1
        questions[group].add(str(v["question_id"]))
        if v.get("kept"):
            kept_questions[group].add(str(v["question_id"]))
            kept_methods[str(v.get("method"))] += 1
            kept_grounding[str(v.get("grounding"))] += 1
        score = v.get("score")
        if isinstance(score, int | float):
            label = "kept" if v.get("kept") else reason
            score_bins[label][f"{min(int(score * 10), 9) / 10:.1f}"] += 1
        for record_id, reasons in (v.get("record_rejects") or {}).items():
            for r in reasons:
                record_rejects[r][record_role(str(record_id))] += 1
    sources = sorted(by_source)
    return {
        "trajectories": len(verdicts),
        "by_source": {
            s: {
                "trajectories": sum(by_source[s].values()),
                "questions": len(questions[s]),
                "kept_questions": len(kept_questions[s]),
                "reasons": dict(by_source[s].most_common()),
            }
            for s in sources
        },
        "reasons": dict(
            sum((by_source[s] for s in sources), Counter[str]()).most_common()
        ),
        "record_rejects": {
            r: dict(c)
            for r, c in sorted(
                record_rejects.items(), key=lambda kv: -sum(kv[1].values())
            )
        },
        "kept_methods": dict(kept_methods.most_common()),
        "kept_grounding": dict(kept_grounding.most_common()),
        "score_bins": {
            k: dict(sorted(v.items())) for k, v in sorted(score_bins.items())
        },
    }


def pick_samples(
    verdicts: Sequence[Mapping[str, Any]],
    items: Mapping[str, PromptItem],
    *,
    per_reason: int,
    audit_kept: int,
    audit_rejected: int,
    seed: int,
) -> tuple[dict[str, list[str]], list[str]]:
    """(examples per reject reason, audit ids). Deterministic for a seed.

    Audit: kept trajectories spread evenly over sources, rejected ones evenly
    over reasons -- so rare sources/reasons are not drowned out.
    """
    rng = random.Random(seed)
    by_reason: dict[str, list[str]] = defaultdict(list)
    kept_by_source: dict[str, list[str]] = defaultdict(list)
    for v in verdicts:
        vid = verdict_id(v)
        if v.get("kept"):
            kept_by_source[verdict_group(v, items)].append(vid)
        else:
            by_reason[reason_of(v)].append(vid)
    for ids in (*by_reason.values(), *kept_by_source.values()):
        ids.sort()
        rng.shuffle(ids)
    examples = {r: ids[:per_reason] for r, ids in sorted(by_reason.items())}

    def spread(groups: Mapping[str, list[str]], total: int) -> list[str]:
        out: list[str] = []
        queues = {k: list(v) for k, v in sorted(groups.items())}
        while len(out) < total and any(queues.values()):
            for key in list(queues):
                if queues[key] and len(out) < total:
                    out.append(queues[key].pop(0))
        return out

    audit = spread(kept_by_source, audit_kept) + spread(by_reason, audit_rejected)
    return examples, audit


def collect_records(records_dir: Path, wanted: set[str]) -> dict[str, list[Row]]:
    out: dict[str, list[Row]] = defaultdict(list)
    for path in sorted(records_dir.glob("records-*.jsonl")):
        for record in read_jsonl(path):
            sid = record_sample_id(record)
            if sid in wanted:
                out[sid].append(record)
    return out


def _table(header: Sequence[str], rows: Iterable[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(md_cell(c) for c in row) + " |" for row in rows]
    return lines


def render_filter_md(
    agg: Row,
    stats: Mapping[str, Any],
    examples: Mapping[str, list[str]],
    verdicts_by_id: Mapping[str, Mapping[str, Any]],
    items: Mapping[str, PromptItem],
    records: Mapping[str, list[Row]],
) -> str:
    out = ["# SFT filter report", ""]
    n_in_q = int(stats.get("input_questions") or 0)
    n_in_r = int(stats.get("input_records") or 0)
    out += ["## Funnel", ""]
    out += _table(
        ["", "input", "kept", "share"],
        [
            [
                "questions",
                n_in_q,
                stats.get("kept_questions"),
                pct(int(stats.get("kept_questions") or 0), n_in_q),
            ],
            ["trajectories", stats.get("input_trajectories"), "", ""],
            [
                "records (SFT rows)",
                n_in_r,
                stats.get("kept_records"),
                pct(int(stats.get("kept_records") or 0), n_in_r),
            ],
        ]
        + [
            [
                f"records: {role}",
                stats.get("input_by_role", {}).get(role),
                stats.get("kept_by_role", {}).get(role),
                pct(
                    int(stats.get("kept_by_role", {}).get(role) or 0),
                    int(stats.get("input_by_role", {}).get(role) or 0),
                ),
            ]
            for role in ROLES
        ],
    )
    out += [
        "",
        f"Judge calls: {stats.get('judge_calls')}, "
        f"grading errors: {stats.get('grading_errors')}, "
        f"cache hits: {stats.get('cache_hits')}.",
        "",
    ]

    out += ["## Yield by source (questions)", ""]
    out += _table(
        ["source", "questions", "kept", "yield", "top reject reasons"],
        [
            [
                s,
                d["questions"],
                d["kept_questions"],
                pct(d["kept_questions"], d["questions"]),
                ", ".join(f"{r} {n}" for r, n in d["reasons"].items() if r != "kept"),
            ]
            for s, d in agg["by_source"].items()
        ],
    )
    sources = list(agg["by_source"])
    out += [
        "",
        "## Trajectory verdicts: reason x source",
        "",
        "One row per trajectory (a question can have several samples; "
        "at most one is kept).",
        "",
    ]
    out += _table(
        ["reason", "total", *sources],
        [
            [r, n, *(agg["by_source"][s]["reasons"].get(r, 0) for s in sources)]
            for r, n in agg["reasons"].items()
        ],
    )
    out += ["", "What the reasons mean:", ""]
    seen = set(agg["reasons"]) | set(agg["record_rejects"])
    out += [
        f"- `{r}`: {REASON_HELP.get(r, '(see sft/filter.py)')}" for r in sorted(seen)
    ]
    out += ["", "## Record-level rejects (inside otherwise accepted trajectories)", ""]
    out += _table(
        ["reason", *ROLES, "other"],
        [
            [r, *(c.get(role, 0) for role in (*ROLES, "other"))]
            for r, c in agg["record_rejects"].items()
        ],
    )
    if stats.get("balance_drops"):
        out += [
            "",
            "Balance drops (role caps): "
            + ", ".join(f"{k} {v}" for k, v in stats["balance_drops"].items()),
        ]
    out += ["", "## How kept trajectories were scored", ""]
    out += _table(["method", "kept"], agg["kept_methods"].items())
    out += [""]
    out += _table(["answer grounding", "kept"], agg["kept_grounding"].items())
    out += ["", "## Score histogram (bin = lower edge)", ""]
    bins = [f"{b / 10:.1f}" for b in range(10)]
    out += _table(
        ["verdict", *bins],
        [[k, *(v.get(b, 0) for b in bins)] for k, v in agg["score_bins"].items()],
    )

    out += [
        "",
        "## Examples per reject reason",
        "",
        "Random (seeded). Full traces: `review.html` (open offline in a browser).",
        "",
    ]
    for reason, ids in examples.items():
        out += [f"### {reason} ({agg['reasons'].get(reason, 0)} trajectories)", ""]
        for vid in ids:
            v = verdicts_by_id[vid]
            item = items.get(str(v["question_id"]))
            out += [
                f"- **{vid}** ({verdict_group(v, items)}; "
                f"score {v.get('score')}, method {v.get('method')})",
                f"  - question: {clip(item.prompt if item else '')}",
                f"  - gold: {clip(item.answer if item else '', 200)}",
            ]
            answer = final_answer(records.get(vid, []))
            if item is not None and item.answer is not None:
                out += [f"  - scored line: {clip(scored_answer(answer), 200)}"]
            out += [f"  - final answer: {clip(answer)}"]
            notes = v.get("judge_notes") or []
            if notes:
                out += [f"  - judge (tail): {clip(notes[-1], _NOTE_CHARS)}"]
            if v.get("record_rejects"):
                out += [
                    "  - record rejects: "
                    + "; ".join(
                        f"{rid.split(':', 1)[-1]}: {', '.join(rs)}"
                        for rid, rs in v["record_rejects"].items()
                    )
                ]
        out += [""]
    return "\n".join(out) + "\n"


AUDIT_COLUMNS = (
    "sample_id",
    "kept",
    "reason",
    "source",
    "kind",
    "score",
    "method",
    "grounding",
    "question",
    "gold",
    "scored_line",
    "final_answer",
    "judge_note",
    "label_answer_correct",
    "label_trace_ok",
    "comment",
)


def audit_rows(
    ids: Sequence[str],
    verdicts_by_id: Mapping[str, Mapping[str, Any]],
    items: Mapping[str, PromptItem],
    records: Mapping[str, list[Row]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for vid in ids:
        v = verdicts_by_id[vid]
        item = items.get(str(v["question_id"]))
        notes = v.get("judge_notes") or []
        rows.append(
            {
                "sample_id": vid,
                "kept": bool(v.get("kept")),
                "reason": reason_of(v),
                "source": verdict_group(v, items),
                "kind": item.kind if item else "",
                "score": v.get("score"),
                "method": v.get("method"),
                "grounding": v.get("grounding"),
                "question": clip(item.prompt if item else "", 2000),
                "gold": clip(item.answer if item else "", 1000),
                "scored_line": clip(
                    scored_answer(final_answer(records.get(vid, []))), 500
                ),
                "final_answer": clip(final_answer(records.get(vid, [])), 3000),
                "judge_note": clip(notes[-1], 1000) if notes else "",
                "label_answer_correct": "",
                "label_trace_ok": "",
                "comment": "",
            }
        )
    return rows


def write_csv(
    path: Path, rows: Sequence[Mapping[str, object]], columns: Sequence[str]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def filter_report(
    *,
    verdicts_path: Path,
    stats_path: Path,
    prompts_path: Path,
    records_dir: Path,
    out_dir: Path,
    per_reason: int = 5,
    audit_kept: int = 60,
    audit_rejected: int = 60,
    seed: int = 0,
) -> Row:
    verdicts = list(read_jsonl(verdicts_path))
    stats = json.loads(stats_path.read_text())
    items = read_prompts(prompts_path)
    agg = aggregate(verdicts, items)
    examples, audit = pick_samples(
        verdicts,
        items,
        per_reason=per_reason,
        audit_kept=audit_kept,
        audit_rejected=audit_rejected,
        seed=seed,
    )
    by_id = {verdict_id(v): v for v in verdicts}
    wanted = set(audit) | {i for ids in examples.values() for i in ids}
    records = collect_records(records_dir, wanted)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "filter_report.md").write_text(
        render_filter_md(agg, stats, examples, by_id, items, records), encoding="utf-8"
    )
    (out_dir / "filter_report.json").write_text(
        json.dumps(
            {
                "aggregate": agg,
                "stats": stats,
                "examples": examples,
                "audit_ids": audit,
                "seed": seed,
            },
            indent=1,
        )
        + "\n"
    )
    write_csv(
        out_dir / "audit_sheet.csv",
        audit_rows(audit, by_id, items, records),
        AUDIT_COLUMNS,
    )
    sample_records = [r for sid in sorted(wanted) for r in records.get(sid, [])]
    traces = build_traces(sample_records, items, {i: by_id[i] for i in wanted})
    (out_dir / "review.html").write_text(
        render(
            f"filter review sample ({len(traces)} trajectories, seed {seed})", traces
        ),
        encoding="utf-8",
    )
    missing = sorted(wanted - set(records))
    return {
        "trajectories": len(verdicts),
        "sampled": len(wanted),
        "sampled_without_records": len(missing),
        "audit_rows": len(audit),
        "out_dir": str(out_dir),
    }


# -- leakage -----------------------------------------------------------------


_WORD = re.compile(r"[a-z0-9]+")


def norm_words(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKD", text.lower())
    return _WORD.findall(folded)


def shingles(words: Sequence[str], n: int) -> set[tuple[str, ...]]:
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def leakage(
    train: Mapping[str, str],
    evals: Mapping[str, Mapping[str, str]],
    *,
    n: int = 8,
    threshold: float = 0.5,
) -> Row:
    """Eval question vs. every training question.

    ``exact``: same normalized words. ``near``: the share of the eval
    question's word ``n``-grams found in ONE training question is at least
    ``threshold`` (questions shorter than ``n`` words: whole question as one
    gram). Also flags shared question ids.
    """
    exact_index: dict[str, list[str]] = defaultdict(list)
    gram_index: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for qid, text in train.items():
        words = norm_words(text)
        exact_index[" ".join(words)].append(qid)
        for g in shingles(words, n):
            gram_index[g].add(qid)
    result: Row = {
        "n": n,
        "threshold": threshold,
        "train_questions": len(train),
        "sets": {},
    }
    for name, questions in evals.items():
        exact: list[Row] = []
        near: list[Row] = []
        same_id = sorted(set(questions) & set(train))
        for qid, text in questions.items():
            words = norm_words(text)
            key = " ".join(words)
            if key and key in exact_index:
                exact.append({"eval_id": qid, "train_ids": sorted(exact_index[key])})
                continue
            grams = shingles(words, n)
            if not grams:
                continue
            hits: Counter[str] = Counter()
            for g in grams:
                for tid in gram_index.get(g, ()):
                    hits[tid] += 1
            matches = sorted(
                (
                    (tid, k / len(grams))
                    for tid, k in hits.items()
                    if k / len(grams) >= threshold
                ),
                key=lambda m: (-m[1], m[0]),
            )
            if matches:
                near.append(
                    {
                        "eval_id": qid,
                        "train_id": matches[0][0],
                        "overlap": round(matches[0][1], 3),
                        "matches": [[tid, round(s, 3)] for tid, s in matches],
                    }
                )
        result["sets"][name] = {
            "eval_questions": len(questions),
            "same_id": same_id,
            "exact": exact,
            "near": sorted(near, key=lambda r: -float(r["overlap"])),
        }
    return result


def exclusion_ids(result: Row, *, min_overlap: float) -> list[str]:
    """Training question ids to drop: exact duplicates of an eval question and
    near duplicates with overlap >= ``min_overlap`` (sorted, unique)."""
    ids: set[str] = set()
    for v in result["sets"].values():
        for row in v["exact"]:
            ids.update(row["train_ids"])
        for row in v["near"]:
            ids.update(tid for tid, share in row["matches"] if share >= min_overlap)
        ids.update(v["same_id"])
    return sorted(ids)


def render_leakage_md(
    result: Row, train: Mapping[str, str], evals: Mapping[str, Mapping[str, str]]
) -> str:
    out = [
        "# Benchmark contamination check",
        "",
        f"Training questions: {result['train_questions']}. Exact = identical after "
        f"lower-casing and dropping punctuation; near = at least "
        f"{result['threshold']:.0%} of the eval question's word {result['n']}-grams "
        "occur in one training question.",
        "",
    ]
    out += _table(
        ["eval set", "questions", "same id", "exact", "near"],
        [
            [k, v["eval_questions"], len(v["same_id"]), len(v["exact"]), len(v["near"])]
            for k, v in result["sets"].items()
        ],
    )
    excl = result.get("exclusion")
    if excl:
        out += [
            "",
            f"Dropped from training ({len(excl['ids'])} questions: exact, or near with "
            f"overlap >= {excl['min_overlap']}): `{excl['path']}`.",
        ]
    for name, v in result["sets"].items():
        if not (v["exact"] or v["near"] or v["same_id"]):
            continue
        out += ["", f"## {name}", ""]
        for row in v["exact"][:50]:
            out += [
                f"- exact: `{row['eval_id']}` = `{', '.join(row['train_ids'])}`: "
                f"{clip(evals[name][row['eval_id']], 300)}"
            ]
        for row in v["near"][:50]:
            out += [
                f"- near {row['overlap']:.2f}: "
                f"`{row['eval_id']}` ~ `{row['train_id']}`",
                f"  - eval:  {clip(evals[name][row['eval_id']], 300)}",
                f"  - train: {clip(train[row['train_id']], 300)}",
            ]
        if v["same_id"]:
            out += [
                "- same question id in train: "
                + ", ".join(f"`{i}`" for i in v["same_id"][:50])
            ]
    return "\n".join(out) + "\n"


def read_questions(path: Path) -> dict[str, str]:
    """question_id -> prompt text from a PromptItem / Question JSONL."""
    out: dict[str, str] = {}
    for row in read_jsonl(path):
        out.setdefault(
            str(row["question_id"]), str(row.get("prompt") or row.get("question") or "")
        )
    return out


def train_questions(
    prompts: Path, train_records: Sequence[Path], exclude: Sequence[Path]
) -> dict[str, str]:
    """Prompt text of the questions that train: ids from the exported records
    files (``*.records.jsonl``), else the whole pool; minus ``exclude`` ids."""
    pool = read_questions(prompts)
    if train_records:
        ids: set[str] = set()
        for path in train_records:
            ids.update(str(r["question_id"]) for r in read_jsonl(path))
        missing = ids - set(pool)
        if missing:
            raise SystemExit(f"{len(missing)} training question ids not in {prompts}")
        pool = {q: pool[q] for q in ids}
    for path in exclude:
        for qid in read_questions(path):
            pool.pop(qid, None)
    return pool


def leakage_report(
    *,
    prompts: Path,
    train_records: Sequence[Path],
    exclude: Sequence[Path],
    evals: Mapping[str, Path],
    out_dir: Path,
    n: int = 8,
    threshold: float = 0.5,
    exclusion_out: Path | None = None,
    exclusion_min: float = 0.75,
) -> Row:
    train = train_questions(prompts, train_records, exclude)
    eval_q = {name: read_questions(path) for name, path in evals.items()}
    result = leakage(train, eval_q, n=n, threshold=threshold)
    result["train_source"] = [str(p) for p in train_records] or [str(prompts)]
    if exclusion_out is not None:
        ids = exclusion_ids(result, min_overlap=exclusion_min)
        exclusion_out.parent.mkdir(parents=True, exist_ok=True)
        exclusion_out.write_text(
            "".join(json.dumps({"question_id": q}) + "\n" for q in ids)
        )
        result["exclusion"] = {
            "path": str(exclusion_out),
            "min_overlap": exclusion_min,
            "ids": ids,
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "leakage.json").write_text(json.dumps(result, indent=1) + "\n")
    (out_dir / "leakage.md").write_text(
        render_leakage_md(result, train, eval_q), encoding="utf-8"
    )
    return {
        name: {k: len(v[k]) for k in ("same_id", "exact", "near")}
        | {"questions": v["eval_questions"]}
        for name, v in result["sets"].items()
    }


# -- CLI ---------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser(
        "filter", help="filter verdicts -> report, audit sheet, review page"
    )
    f.add_argument("--verdicts", type=Path, required=True)
    f.add_argument("--stats", type=Path, required=True)
    f.add_argument("--prompts", type=Path, required=True)
    f.add_argument("--records-dir", type=Path, required=True)
    f.add_argument("--out-dir", type=Path, required=True)
    f.add_argument("--per-reason", type=int, default=5)
    f.add_argument("--audit-kept", type=int, default=60)
    f.add_argument("--audit-rejected", type=int, default=60)
    f.add_argument("--seed", type=int, default=0)
    lk = sub.add_parser("leakage", help="training vs. eval question overlap")
    lk.add_argument("--prompts", type=Path, required=True)
    lk.add_argument("--train-records", type=Path, action="append", default=[])
    lk.add_argument(
        "--exclude",
        type=Path,
        action="append",
        default=[],
        help="question files whose ids do not train (e.g. indomain)",
    )
    lk.add_argument(
        "--eval", action="append", default=[], metavar="NAME=PATH", required=True
    )
    lk.add_argument("--out-dir", type=Path, required=True)
    lk.add_argument("--n", type=int, default=8)
    lk.add_argument("--threshold", type=float, default=0.5)
    lk.add_argument(
        "--exclusion-out",
        type=Path,
        help="write training ids to drop (exact + near >= --exclusion-min)",
    )
    lk.add_argument("--exclusion-min", type=float, default=0.75)
    args = parser.parse_args(argv)
    if args.cmd == "filter":
        summary = filter_report(
            verdicts_path=args.verdicts,
            stats_path=args.stats,
            prompts_path=args.prompts,
            records_dir=args.records_dir,
            out_dir=args.out_dir,
            per_reason=args.per_reason,
            audit_kept=args.audit_kept,
            audit_rejected=args.audit_rejected,
            seed=args.seed,
        )
    else:
        evals: dict[str, Path] = {}
        for spec in args.eval:
            name, _, path = spec.partition("=")
            if not path:
                parser.error(f"--eval {spec!r}: expected NAME=PATH")
            evals[name] = Path(path)
        summary = leakage_report(
            prompts=args.prompts,
            train_records=args.train_records,
            exclude=args.exclude,
            evals=evals,
            out_dir=args.out_dir,
            n=args.n,
            threshold=args.threshold,
            exclusion_out=args.exclusion_out,
            exclusion_min=args.exclusion_min,
        )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
