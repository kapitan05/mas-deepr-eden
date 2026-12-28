"""Convert DR-Tulu-8B's published answers to our final-eval format & compare judges.

Source: Hugging Face model repo ``rl-research/DR-Tulu-8B-results`` pinned at
revision ``f3c3b0d697df8efc183f967f14ec042b880f0ebd`` with SHA-256 verified
files for ``healthbench`` (1,000), ``research_qa`` (776), ``simpleqa`` (1,000),
and ``sqav2`` (100). FRAMES is not published in that repo.

1. ``convert``: turns DR-Tulu's ``*final_run*.jsonl`` into our saved-answers
   ``<bench_dir>/gen/{records-00000.jsonl, done.jsonl, GEN_DONE}`` layout so
   ``mas_deepr_eden.sft.eval_final grade`` grades them with the exact same
   ``gpt-oss-120b`` judge and prompts as our own models (no policy server).
   - ``healthbench`` / ``simpleqa``: ``question_id = "<bench>-" + example_id``.
   - ``research_qa``: ``question_id = "research_qa-" + original_data.orig_id``.
   - ``sqav2``: matched by normalized question text; tool calls and
     ``<snippet id="...">`` blocks from ``full_traces`` are preserved as tool
     results so ``sqav2.convert_answer`` maps DR-Tulu's ``<cite id="...">``
     citations directly to AstaBench ``sections``.
   - Strict completeness: fails if any question in our benchmark set is missing.

2. ``agreement``: compares our judge's ``per_question.jsonl`` against DR-Tulu's
   published ``*_eval_results.json`` per question (``healthbench``,
   ``research_qa``, ``simpleqa``): mean of both, diff, MAE, Pearson r,
   Spearman rho, and agreement metrics -> ``<bench_dir>/judge_agreement.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import statistics
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from mas_deepr_eden.sft.eval_final import (
    COVERAGE_LABELS,
    clipped_mean,
    sha256_file,
)
from mas_deepr_eden.sft.filter import read_prompt_map
from mas_deepr_eden.sft.generate import DoneEntry, atomic_write_text
from mas_deepr_eden.sft.schema import (
    ChatMessage,
    PromptItem,
    SFTRecord,
    ToolCall,
    ToolCallFunction,
)
from mas_deepr_eden.sft.sqav2 import SQAV2_INSTRUCTION

logger = logging.getLogger(__name__)

Row = dict[str, Any]
PublishedBench = Literal["healthbench", "research_qa", "simpleqa", "sqav2"]
PUBLISHED_BENCHES: tuple[PublishedBench, ...] = (
    "healthbench",
    "research_qa",
    "simpleqa",
    "sqav2",
)
AGREEMENT_BENCHES: tuple[PublishedBench, ...] = (
    "healthbench",
    "research_qa",
    "simpleqa",
)

DRTULU_REPO = "rl-research/DR-Tulu-8B-results"
DRTULU_REPO_TYPE = "model"
DRTULU_REVISION = "f3c3b0d697df8efc183f967f14ec042b880f0ebd"
DRTULU_LABEL = "dr-tulu-8b-published"
DRTULU_MODEL_ID = "rl-research/DR-Tulu-8B"
DRTULU_NOTE = "other tools (Google + Jina), single agent"


@dataclass(frozen=True)
class BenchSpec:
    bench: PublishedBench
    answers_file: str
    answers_sha256: str
    expected_n: int
    eval_file: str | None = None
    eval_sha256: str | None = None


# Pinned against rl-research/DR-Tulu-8B-results @ DRTULU_REVISION
BENCH_SPECS: dict[PublishedBench, BenchSpec] = {
    "healthbench": BenchSpec(
        bench="healthbench",
        answers_file="15008-healthbench-final_run-reader-max-tool-calls-10-s2.jsonl",
        answers_sha256=(
            "b5cb12805da40afd28cf1eda35ff6e40671b161fb53933f65dad0dad0d551436"
        ),
        expected_n=1000,
        eval_file=(
            "15008-healthbench-final_run-reader-max-tool-calls-10-s2_eval_results.json"
        ),
        eval_sha256=(
            "c59c0be0dd1c51162d3396b24b0383ae2f5ba39a54122e68a9fd22a77fcc926e"
        ),
    ),
    "research_qa": BenchSpec(
        bench="research_qa",
        answers_file="25505-researchqa-final_run-reader-max-tool-calls-10-s2.jsonl",
        answers_sha256=(
            "3fe877ea076475594e16839b05a9b96d851f61c5225f33a7ffbce73e8667b2b0"
        ),
        expected_n=776,
        eval_file=(
            "25505-researchqa-final_run-reader-max-tool-calls-10-s2_eval_results.json"
        ),
        eval_sha256=(
            "60b4616144960bfdbe01439b0c99d878f42bfeca72eaaa414c7ee21b7e004561"
        ),
    ),
    "simpleqa": BenchSpec(
        bench="simpleqa",
        answers_file="25505-simpleqa-final_run-reader-max-tool-calls-10-s2.jsonl",
        answers_sha256=(
            "9efac54c43df2ff2ce33199bf823e2ca4e7a9b0db452e5fe8fc3406e8e9e4b29"
        ),
        expected_n=1000,
        eval_file=(
            "25505-simpleqa-final_run-reader-max-tool-calls-10-s2_eval_results.json"
        ),
        eval_sha256=(
            "46e29ff7adbeb7f14e63318da03b00cd13ef31f3f0b3db2a79ededaaf346b25d"
        ),
    ),
    "sqav2": BenchSpec(
        bench="sqav2",
        answers_file="18996-sqav2-final_run-reader-max-tool-calls-10-s2.jsonl",
        answers_sha256=(
            "39261fea4e7932e0a457530f40a394616e2652f59065505c00bc7b0a99e4757d"
        ),
        expected_n=100,
        eval_file=None,
        eval_sha256=None,
    ),
}

_SNIPPET_RE = re.compile(
    r"<snippet\s+id=[\"']?([^\"'\s>]+)[\"']?\s*>(.*?)</snippet>",
    re.DOTALL | re.IGNORECASE,
)


class ConversionError(ValueError):
    """Raised on checksum mismatch, duplicate id, or missing question."""


def _norm_question(text: str) -> str:
    return " ".join(text.strip().split()).lower()


def resolve_source_file(
    filename: str,
    expected_sha256: str,
    *,
    source_dir: Path | None = None,
    verify: bool = True,
) -> tuple[Path, str]:
    """Return ``(local_path, sha256)`` from ``source_dir`` or pinned HF repo."""
    if source_dir is not None:
        path = source_dir / filename
        if not path.is_file():
            raise ConversionError(f"missing source file: {path}")
    else:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=DRTULU_REPO,
            filename=filename,
            repo_type=DRTULU_REPO_TYPE,
            revision=DRTULU_REVISION,
        )
        path = Path(downloaded)
    actual = sha256_file(path)
    if verify and actual != expected_sha256:
        raise ConversionError(
            f"{filename}: sha256 mismatch (got {actual}, expected {expected_sha256})"
        )
    return path, actual


# -- trace & snippet extraction ----------------------------------------------


def _parse_snippet_body(body: str) -> tuple[str, str]:
    """Extract ``(title, snippet_text)`` from a DR-Tulu ``<snippet>`` body."""
    cleaned = body.strip()
    if not cleaned:
        return "", ""
    lines = cleaned.splitlines()
    title = ""
    rest = cleaned
    if lines and lines[0].lower().startswith("title:"):
        title = lines[0].split(":", 1)[1].strip()
        rest = "\n".join(lines[1:]).strip()
    if rest.lower().startswith(("snippet:", "text:")):
        rest = rest.split(":", 1)[1].strip()
    return title, rest or cleaned


def extract_trace_snippets(full_traces: Mapping[str, Any] | None) -> dict[str, Row]:
    """Extract ``snippet_id -> {id, title, url, snippet}`` from ``full_traces``."""
    if not isinstance(full_traces, Mapping):
        return {}
    gt = str(full_traces.get("generated_text") or "")
    by_id: dict[str, Row] = {}

    # 1. Structured documents from full_traces.tool_calls (100% align on call_id-idx).
    for tc in full_traces.get("tool_calls") or []:
        if not isinstance(tc, Mapping):
            continue
        call_id = str(tc.get("call_id") or "").strip()
        if not call_id:
            continue
        for idx, doc in enumerate(tc.get("documents") or []):
            if not isinstance(doc, Mapping):
                continue
            sid = f"{call_id}-{idx}"
            title = str(doc.get("title") or "").strip()
            url = str(doc.get("url") or "").strip()
            snippet = str(doc.get("snippet") or doc.get("text") or "").strip()
            by_id[sid] = {
                "id": sid,
                "title": title,
                "url": url,
                "snippet": snippet,
            }

    # 2. Supplement with <snippet id="...">...</snippet> blocks in generated_text.
    for match in _SNIPPET_RE.finditer(gt):
        sid = match.group(1).strip()
        t_from_body, s_from_body = _parse_snippet_body(match.group(2))
        entry = by_id.get(sid)
        if entry is None:
            by_id[sid] = {
                "id": sid,
                "title": t_from_body,
                "url": "",
                "snippet": s_from_body,
            }
        else:
            if not entry["title"] and t_from_body:
                entry["title"] = t_from_body
            if not entry["snippet"] and s_from_body:
                entry["snippet"] = s_from_body
    return by_id


def _build_records_for_row(
    qid: str,
    bench: PublishedBench,
    item: PromptItem,
    row: Mapping[str, Any],
    provenance_tag: str,
) -> list[SFTRecord]:
    """Convert one DR-Tulu published row into our saved-answers ``SFTRecord``s."""
    full_traces = row.get("full_traces")
    traces_map = full_traces if isinstance(full_traces, Mapping) else {}
    raw_tool_calls = traces_map.get("tool_calls") or []
    snippets_by_id = extract_trace_snippets(traces_map)
    final_response = str(row.get("final_response") or "")
    meta: Row = {
        "sample_index": 0,
        "published_source": provenance_tag,
        "drtulu_example_id": str(row.get("example_id") or ""),
    }

    # 1. Minimal Manager record (keeps trajectory_reject_reason happy for ResearchQA).
    manager = SFTRecord(
        record_id=f"{qid}:manager:0",
        question_id=qid,
        role="manager",
        source=bench,
        origin="regen",
        teacher_model=DRTULU_MODEL_ID,
        messages=[
            ChatMessage(role="user", content=item.prompt),
            ChatMessage(role="assistant", content=f"1. {item.prompt}"),
        ],
        metadata=dict(meta),
    )

    # 2. Browser record capturing DR-Tulu's real tool calls & trace snippets.
    browser_msgs: list[ChatMessage] = [ChatMessage(role="user", content=item.prompt)]
    emitted_sids: set[str] = set()
    for tc_idx, tc in enumerate(raw_tool_calls):
        if not isinstance(tc, Mapping):
            continue
        call_id = str(tc.get("call_id") or f"tc-{tc_idx}")
        tool_name = str(tc.get("tool_name") or "drtulu_tool")
        query = str(tc.get("query") or "")
        docs = tc.get("documents") or []
        hits: list[Row] = []
        for doc_idx, _doc in enumerate(docs):
            sid = f"{call_id}-{doc_idx}"
            if sid in snippets_by_id:
                hits.append(snippets_by_id[sid])
                emitted_sids.add(sid)
        browser_msgs.append(
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(
                        id=call_id,
                        function=ToolCallFunction(
                            name=tool_name,
                            arguments=json.dumps({"query": query}, ensure_ascii=False),
                        ),
                    )
                ],
            )
        )
        browser_msgs.append(
            ChatMessage(
                role="tool",
                tool_call_id=call_id,
                content=json.dumps(hits, ensure_ascii=False),
            )
        )

    # Preserve any <snippet id="..."> blocks from generated_text not tied to tool_calls.
    extra_hits = [
        snippets_by_id[sid] for sid in snippets_by_id if sid not in emitted_sids
    ]
    if extra_hits:
        extra_call_id = "trace_snippets"
        browser_msgs.append(
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(
                        id=extra_call_id,
                        function=ToolCallFunction(
                            name="drtulu_trace_snippets",
                            arguments="{}",
                        ),
                    )
                ],
            )
        )
        browser_msgs.append(
            ChatMessage(
                role="tool",
                tool_call_id=extra_call_id,
                content=json.dumps(extra_hits, ensure_ascii=False),
            )
        )
    browser_msgs.append(
        ChatMessage(
            role="assistant",
            content=f"Collected {len(snippets_by_id)} snippets from DR-Tulu trace.",
        )
    )
    browser = SFTRecord(
        record_id=f"{qid}:browser:0",
        question_id=qid,
        role="browser",
        source=bench,
        origin="regen",
        teacher_model=DRTULU_MODEL_ID,
        messages=browser_msgs,
        metadata=dict(meta),
    )

    # 3. Synthesizer record holding DR-Tulu's exact published final_response.
    synthesizer = SFTRecord(
        record_id=f"{qid}:synthesizer:0",
        question_id=qid,
        role="synthesizer",
        source=bench,
        origin="regen",
        teacher_model=DRTULU_MODEL_ID,
        messages=[
            ChatMessage(role="user", content=item.prompt),
            ChatMessage(role="assistant", content=final_response),
        ],
        metadata=dict(meta),
    )
    return [manager, browser, synthesizer]


def _match_question_id(
    bench: PublishedBench,
    row: Mapping[str, Any],
    sqav2_by_question: Mapping[str, str],
) -> str | None:
    od = row.get("original_data")
    od_map = od if isinstance(od, Mapping) else {}
    if bench == "research_qa":
        orig_id = str(od_map.get("orig_id") or "").strip()
        if not orig_id:
            raise ConversionError(
                f"research_qa row missing original_data.orig_id: "
                f"example_id={row.get('example_id')!r}"
            )
        return f"research_qa-{orig_id}"
    if bench == "sqav2":
        raw_q = str(row.get("problem") or od_map.get("problem") or "").strip()
        if not raw_q:
            raise ConversionError(
                f"sqav2 row missing problem text: example_id={row.get('example_id')!r}"
            )
        norm = _norm_question(raw_q)
        qid = sqav2_by_question.get(norm)
        if qid is None:
            # Also try stripping SQAv2 instruction suffix if present.
            stripped = raw_q.replace(SQAV2_INSTRUCTION, "").strip()
            qid = sqav2_by_question.get(_norm_question(stripped))
        return qid
    # healthbench / simpleqa: "<bench>-" + their id
    their_id = str(
        row.get("example_id")
        or od_map.get("prompt_id")
        or od_map.get("id")
        or row.get("id")
        or ""
    ).strip()
    if not their_id:
        raise ConversionError(f"{bench} row missing example_id/id")
    return f"{bench}-{their_id}"


def convert_bench(
    bench: PublishedBench,
    *,
    sets_dir: Path,
    bench_dir: Path,
    source_dir: Path | None = None,
    verify: bool = True,
    allow_subset: bool = False,
) -> Row:
    """Convert DR-Tulu's published JSONL for ``bench`` into ``bench_dir/gen/``.

    Raises ``ConversionError`` on checksum mismatch, duplicate ids, or ANY
    missing question (zero silent drops).
    """
    spec = BENCH_SPECS[bench]
    set_path = sets_dir / f"{bench}.jsonl"
    if not set_path.is_file():
        raise ConversionError(f"missing benchmark set: {set_path}")
    items = read_prompt_map(set_path)
    if verify and not allow_subset and len(items) != spec.expected_n:
        raise ConversionError(
            f"{bench}: set has {len(items)} questions, expected {spec.expected_n}"
        )

    sqav2_by_question: dict[str, str] = {}
    if bench == "sqav2":
        for qid, item in items.items():
            qtext = str(item.metadata.get("question") or "").strip()
            if not qtext:
                qtext = item.prompt.replace(SQAV2_INSTRUCTION, "").strip()
            key = _norm_question(qtext)
            if key in sqav2_by_question:
                raise ConversionError("sqav2: duplicate normalized question in set")
            sqav2_by_question[key] = qid

    src_path, actual_sha = resolve_source_file(
        spec.answers_file,
        spec.answers_sha256,
        source_dir=source_dir,
        verify=verify,
    )

    matched: dict[str, Row] = {}
    with src_path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            matched_qid = _match_question_id(bench, row, sqav2_by_question)
            if matched_qid is None or matched_qid not in items:
                continue
            if "final_response" not in row:
                raise ConversionError(
                    f"{bench}: row {matched_qid!r} at line {line_no} "
                    "missing final_response"
                )
            if matched_qid in matched:
                raise ConversionError(
                    f"{bench}: duplicate matched question_id {matched_qid!r} "
                    f"at line {line_no}"
                )
            matched[matched_qid] = row

    missing = sorted(set(items) - set(matched))
    if missing:
        sample = ", ".join(missing[:5])
        raise ConversionError(
            f"{bench}: {len(missing)}/{len(items)} set questions missing from "
            f"{spec.answers_file} (first: {sample})"
        )

    gen_dir = bench_dir / "gen"
    gen_dir.mkdir(parents=True, exist_ok=True)
    provenance_tag = f"{DRTULU_REPO}@{DRTULU_REVISION[:12]}:{spec.answers_file}"

    records_lines: list[str] = []
    done_lines: list[str] = []
    n_empty = 0
    for qid, item in items.items():
        row = matched[qid]
        if not str(row.get("final_response") or "").strip():
            n_empty += 1
        for rec in _build_records_for_row(qid, bench, item, row, provenance_tag):
            records_lines.append(rec.model_dump_json() + "\n")
        done_lines.append(
            DoneEntry(
                sample_id=qid, question_id=qid, sample_index=0, status="ok"
            ).model_dump_json()
            + "\n"
        )

    rec_path = gen_dir / "records-00000.jsonl"
    done_path = gen_dir / "done.jsonl"
    gen_done_path = gen_dir / "GEN_DONE"
    atomic_write_text(rec_path, "".join(records_lines))
    atomic_write_text(done_path, "".join(done_lines))
    atomic_write_text(
        gen_done_path,
        "\n".join(
            [
                DRTULU_MODEL_ID,
                "published",
                DRTULU_REVISION,
                spec.answers_file,
                actual_sha,
                time.strftime("%Y-%m-%dT%H:%M:%S"),
            ]
        )
        + "\n",
    )

    provenance: Row = {
        "bench": bench,
        "label": DRTULU_LABEL,
        "model_id": DRTULU_MODEL_ID,
        "repo": DRTULU_REPO,
        "revision": DRTULU_REVISION,
        "answers_file": spec.answers_file,
        "answers_sha256": actual_sha,
        "verified": verify,
        "n_questions": len(items),
        "n_empty_final_response": n_empty,
        "note": DRTULU_NOTE,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    prov_path = gen_dir / "source_provenance.json"
    atomic_write_text(prov_path, json.dumps(provenance, indent=2) + "\n")
    if bench == "sqav2":
        for p in (rec_path, done_path, gen_done_path, prov_path):
            p.chmod(0o600)
    logger.info(
        "%s: converted %d published DR-Tulu answers -> %s (empty=%d)",
        bench,
        len(items),
        gen_dir,
        n_empty,
    )
    return provenance


# -- judge agreement ---------------------------------------------------------


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < 2:
        return None
    mx = statistics.fmean(xs)
    my = statistics.fmean(ys)
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    denom = math.sqrt(sum(a * a for a in dx) * sum(b * b for b in dy))
    if denom <= 1e-12:
        return None
    return sum(a * b for a, b in zip(dx, dy, strict=True)) / denom


def _average_ranks(vals: Sequence[float]) -> list[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < 2:
        return None
    return _pearson(_average_ranks(xs), _average_ranks(ys))


def _cohen_kappa_binary(xs: Sequence[bool], ys: Sequence[bool]) -> float | None:
    n = len(xs)
    if n == 0:
        return None
    po = sum(a == b for a, b in zip(xs, ys, strict=True)) / n
    px = sum(xs) / n
    py = sum(ys) / n
    pe = px * py + (1.0 - px) * (1.0 - py)
    if abs(1.0 - pe) <= 1e-12:
        return None
    return (po - pe) / (1.0 - pe)


def parse_drtulu_eval_results(
    bench: PublishedBench, data: Mapping[str, Any]
) -> tuple[dict[str, float], dict[str, str], float | None]:
    """Return ``(scores_by_qid, grades_by_qid, reported_headline)`` from their JSON."""
    reported = data.get("score")
    reported_f = float(reported) if isinstance(reported, int | float) else None
    per_ex = data.get("per_example_results")
    scores: dict[str, float] = {}
    grades: dict[str, str] = {}

    if bench == "research_qa":
        if not isinstance(per_ex, Mapping):
            raise ConversionError("research_qa eval_results: expected dict per_example")
        for orig_id, items in per_ex.items():
            if not isinstance(items, list) or not items:
                raise ConversionError(
                    f"research_qa eval_results: empty rubric list for {orig_id}"
                )
            vals: list[float] = []
            for entry in items:
                lbl = entry["score"] if isinstance(entry, Mapping) else entry
                if lbl not in COVERAGE_LABELS:
                    raise ConversionError(
                        f"research_qa eval_results: unknown label {lbl!r} for {orig_id}"
                    )
                vals.append((COVERAGE_LABELS[str(lbl)] - 1) / 4.0)
            scores[f"research_qa-{orig_id}"] = statistics.fmean(vals)
        return scores, grades, reported_f

    if not isinstance(per_ex, list):
        raise ConversionError(f"{bench} eval_results: expected list per_example")
    for entry in per_ex:
        if not isinstance(entry, Mapping) or not entry.get("id"):
            continue
        qid = f"{bench}-{entry['id']}"
        raw_score = entry.get("score")
        if bench == "simpleqa":
            scores[qid] = 1.0 if bool(raw_score) else 0.0
            m = entry.get("metrics") or {}
            if isinstance(m, Mapping):
                if m.get("is_correct"):
                    grades[qid] = "A"
                elif m.get("is_incorrect"):
                    grades[qid] = "B"
                else:
                    grades[qid] = "C"
        else:
            scores[qid] = float(raw_score) if raw_score is not None else 0.0
    return scores, grades, reported_f


def compute_judge_agreement(
    bench: PublishedBench,
    *,
    our_rows: Sequence[Mapping[str, Any]],
    their_eval_data: Mapping[str, Any],
    allow_partial: bool = False,
) -> Row:
    """Compare our per-question scores against DR-Tulu's published judge."""
    if bench not in AGREEMENT_BENCHES:
        raise ConversionError(
            f"judge agreement is supported for {AGREEMENT_BENCHES}, got {bench!r}"
        )
    their_scores, their_grades, reported = parse_drtulu_eval_results(
        bench, their_eval_data
    )
    our_scores: dict[str, float] = {}
    our_grades: dict[str, str] = {}
    for r in our_rows:
        qid = str(r["question_id"])
        our_scores[qid] = float(r.get("score") or 0.0)
        if r.get("grade") is not None:
            our_grades[qid] = str(r["grade"])

    missing_ours = sorted(set(their_scores) - set(our_scores))
    missing_theirs = sorted(set(our_scores) - set(their_scores))
    if not allow_partial and (missing_ours or missing_theirs):
        raise ConversionError(
            f"{bench}: judge agreement id mismatch "
            f"(missing_ours={len(missing_ours)}, missing_theirs={len(missing_theirs)})"
        )
    common = sorted(set(our_scores) & set(their_scores))
    if not common:
        raise ConversionError(f"{bench}: no common questions for judge agreement")

    xs = [our_scores[q] for q in common]
    ys = [their_scores[q] for q in common]
    diffs = [x - y for x, y in zip(xs, ys, strict=True)]
    abs_diffs = [abs(d) for d in diffs]

    our_mean = statistics.fmean(xs)
    their_mean = statistics.fmean(ys)
    r_pearson = _pearson(xs, ys)
    r_spearman = _spearman(xs, ys)

    out: Row = {
        "bench": bench,
        "n": len(common),
        "missing_ours": len(missing_ours),
        "missing_theirs": len(missing_theirs),
        "our_mean": round(our_mean, 4),
        "their_mean": round(their_mean, 4),
        "their_reported_score": round(reported, 4) if reported is not None else None,
        "mean_diff": round(our_mean - their_mean, 4),
        "mae": round(statistics.fmean(abs_diffs), 4),
        "pearson_r": round(r_pearson, 4) if r_pearson is not None else None,
        "spearman_rho": round(r_spearman, 4) if r_spearman is not None else None,
        "exact_agreement": round(sum(d <= 1e-6 for d in abs_diffs) / len(common), 4),
        "within_0_05": round(sum(d <= 0.05 for d in abs_diffs) / len(common), 4),
        "within_0_10": round(sum(d <= 0.10 for d in abs_diffs) / len(common), 4),
    }

    if bench == "healthbench":
        out["our_clipped_mean"] = round(clipped_mean(xs), 4)
        out["their_clipped_mean"] = round(clipped_mean(ys), 4)
        out["agreement"] = out["within_0_10"]
    elif bench == "simpleqa":
        ob = [x >= 0.5 for x in xs]
        tb = [y >= 0.5 for y in ys]
        bin_agree = sum(a == b for a, b in zip(ob, tb, strict=True)) / len(common)
        kappa = _cohen_kappa_binary(ob, tb)
        out["binary_agreement"] = round(bin_agree, 4)
        out["cohen_kappa"] = round(kappa, 4) if kappa is not None else None
        out["agreement"] = out["binary_agreement"]
        both_graded = [q for q in common if q in our_grades and q in their_grades]
        if both_graded:
            g_agree = sum(our_grades[q] == their_grades[q] for q in both_graded) / len(
                both_graded
            )
            conf = Counter(f"{our_grades[q]}->{their_grades[q]}" for q in both_graded)
            out["grade_agreement"] = round(g_agree, 4)
            out["grade_confusion"] = dict(sorted(conf.items()))
    else:
        out["agreement"] = out["within_0_10"]
    return out


def judge_agreement_for_bench(
    bench: PublishedBench,
    *,
    bench_dir: Path,
    source_dir: Path | None = None,
    verify: bool = True,
    allow_partial: bool = False,
) -> Row:
    """Load ``bench_dir/per_question.jsonl`` & DR-Tulu's eval JSON -> write report."""
    spec = BENCH_SPECS[bench]
    if spec.eval_file is None or spec.eval_sha256 is None:
        raise ConversionError(
            f"{bench}: no published eval_results file in {DRTULU_REPO}"
        )
    pq_path = bench_dir / "per_question.jsonl"
    if not pq_path.is_file():
        raise ConversionError(f"missing our graded file: {pq_path}")
    our_rows = [
        json.loads(line)
        for line in pq_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_path, eval_sha = resolve_source_file(
        spec.eval_file,
        spec.eval_sha256,
        source_dir=source_dir,
        verify=verify,
    )
    their_data = json.loads(eval_path.read_text(encoding="utf-8"))
    report = compute_judge_agreement(
        bench,
        our_rows=our_rows,
        their_eval_data=their_data,
        allow_partial=allow_partial,
    )
    report["source_repo"] = DRTULU_REPO
    report["source_revision"] = DRTULU_REVISION
    report["source_eval_file"] = spec.eval_file
    report["source_eval_sha256"] = eval_sha
    report["created"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    out_path = bench_dir / "judge_agreement.json"
    atomic_write_text(out_path, json.dumps(report, indent=2) + "\n")
    return report


# -- CLI ---------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("convert", help="Convert DR-Tulu published JSONL -> gen/")
    c.add_argument("--bench", choices=PUBLISHED_BENCHES, required=True)
    c.add_argument("--sets-dir", type=Path, default=Path("runs/data/eval_final"))
    c.add_argument("--bench-dir", type=Path, required=True)
    c.add_argument("--source-dir", type=Path, default=None)
    c.add_argument("--no-verify", action="store_true", help="skip pinned sha256/count")
    c.add_argument(
        "--allow-subset",
        action="store_true",
        help="allow subset in sets_dir (e.g. smoke LIMIT) while still checking sha256",
    )

    a = sub.add_parser("agreement", help="Compare our judge vs DR-Tulu eval_results")
    a.add_argument("--bench", choices=AGREEMENT_BENCHES, required=True)
    a.add_argument("--bench-dir", type=Path, required=True)
    a.add_argument("--source-dir", type=Path, default=None)
    a.add_argument("--no-verify", action="store_true")
    a.add_argument("--allow-partial", action="store_true")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        if args.cmd == "convert":
            out = convert_bench(
                args.bench,
                sets_dir=args.sets_dir,
                bench_dir=args.bench_dir,
                source_dir=args.source_dir,
                verify=not args.no_verify,
                allow_subset=args.allow_subset,
            )
        else:
            out = judge_agreement_for_bench(
                args.bench,
                bench_dir=args.bench_dir,
                source_dir=args.source_dir,
                verify=not args.no_verify,
                allow_partial=args.allow_partial,
            )
    except ConversionError as exc:
        logger.error("drtulu_published: %s", exc)
        return 1
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
