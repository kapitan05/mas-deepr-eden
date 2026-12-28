"""Final benchmarks for the thesis tables: FRAMES, ResearchQA, HealthBench,
SimpleQA, SQAv2. One model = one directory ``<root>/<model>/``::

    <bench>/gen/                 agentic runs (``sft.generate``, eval spec)
    <bench>/grades.cache.jsonl   finished per-question grades (resume)
    <bench>/per_question.jsonl   one row per question: status, score, details
    <bench>/results.json         aggregate metrics + protocol + provenance
    <bench>/telemetry/           judge calls (tokens, latency)

Protocols (DR-Tulu ``final_run``, agent/dr_agent/dataset_utils/load_dataset.py
@9d7b037; graders verbatim in ``prompts/eval_*.yaml``):

frames       all 824 (google/frames-benchmark, mas-deepr loader). ``acc``: the
             tracking rule (EM/F1 >= 0.9 on the FINAL ANSWER line, else judge
             majority of 3; = ``eval_ckpt grade``), so it continues the SFT
             curves. ``judge_correct``: the SimpleQA grader on the same line.
research_qa  DR-Tulu's official subset (= ResearchQA ``test_mini``, 776).
             ``coverage``: DR-Tulu's rubric-coverage judge (5 levels, batches
             of 10 rubric items, (x-1)/4 averaged). ``rubric_score``: the
             tracking binary rubric judge.
healthbench  oss_eval (5000), ``random.seed(42)`` shuffle, first 1000; prompt
             wrapped as DR-Tulu does; simple-evals per-rubric-item grader;
             per example sum(points met) / sum(positive points); overall and
             per tag = mean clipped to [0, 1].
simpleqa     simple_qa_test_set.csv (4326), ``random.seed(42)`` shuffle, first
             1000; simple-evals A/B/C grader on the FINAL ANSWER line (DR-Tulu
             grades its extracted ``\\boxed{}`` answer). ``correct`` = score.
sqav2        AstaBench ScholarQA-CS2 test (100, gated rubric file, pinned);
             AstaBench's own scorer (``tools/eval/sqav2_score.py``,
             astabench 0.3.1 as DR-Tulu); ``global_avg`` = mean of ingredient
             recall, answer precision, citation precision and recall.
             Conversion of our answers: ``sft/sqav2.py``.

Deviations (in every results.json): judge = self-hosted gpt-oss-120b at
temperature 0 (DR-Tulu: gpt-4.1, ResearchQA gpt-4.1-mini); single run, no
intervals; a question whose run failed or gave no answer scores 0 (SimpleQA:
NOT_ATTEMPTED) without a judge call; a judge reply that stays unparseable
after the retries is read leniently (counted in ``nonstrict/*``), else the
question is a grading error (counted 0; more than max(3, 2%) -> no results).

Subcommands: ``build-sets`` (CPU; pinned checksums), ``build-sqav2`` (CPU;
adds sqav2.jsonl to the sets + manifest), ``grade`` (one model x
bench, judge endpoint), ``summary`` (RESULTS.tsv over all models). Only ids,
counts and scores go to the console; answers stay in the files.
"""

import argparse
import ast
import asyncio
import contextlib
import csv
import hashlib
import json
import logging
import os
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache, partial
from pathlib import Path
from typing import Any, Literal

import yaml
from mas_deepr.evals.graders import (  # type: ignore[import-untyped, unused-ignore]
    extract_final_answer,
)

from mas_deepr_eden.sft import sqav2
from mas_deepr_eden.sft.eval_ckpt import (
    EvalConfig,
    _transport_failure,
    question_to_item,
    read_run_stats,
)
from mas_deepr_eden.sft.eval_ckpt import load_config as load_eval_config
from mas_deepr_eden.sft.filter import (
    FileScoreCache,
    FilterConfig,
    MasDeeprJudge,
    Trajectory,
    UnparseableVerdictError,
    final_answer_text,
    group_trajectories,
    n_tool_calls,
    read_prompt_map,
    read_records,
    score_trajectory,
    scoring_fingerprint,
    trajectory_reject_reason,
)
from mas_deepr_eden.sft.generate import DoneEntry, atomic_write_text
from mas_deepr_eden.sft.schema import PromptItem, RubricItem, SFTRecord
from mas_deepr_eden.thinking import split_thinking

logger = logging.getLogger(__name__)

Row = dict[str, Any]
Bench = Literal["frames", "research_qa", "healthbench", "simpleqa", "sqav2"]
BENCHES: tuple[Bench, ...] = (
    "frames",
    "research_qa",
    "healthbench",
    "simpleqa",
    "sqav2",
)
PROTOCOL_VERSION = "final-v1"
FINAL_RUN_N = 1000
FINAL_RUN_SEED = 42
RQA_BATCH = 10  # DR-Tulu scripts/evaluate.py: compute_coverage(batch_size=10)

# Inputs and DR-Tulu final_run selections, checked 2026-12-27 against the
# upstream files (sha256 of the file / of the newline-joined id list).
SIMPLEQA_CSV_SHA256 = "feee3f7e7db3617e94e8fcf1977b756ec420ef8568f4e0fcbbe0e92e9d5fc032"
HEALTHBENCH_OSS_SHA256 = (
    "e99dd3c6372c10d6fcc5e385c5fae69d0dd40392dae56836ef9493ae324ecd2f"
)
# rl-research/researchqa_official_subset_ids, sorted (= test_mini ids).
RQA_OFFICIAL_IDS_SHA256 = (
    "c9392a384f218e5a60aebb7517c646b0c8ce497f0a7f0997c74a7b05de2189a7"
)
HEALTHBENCH_SELECTED_SHA256 = (
    "d9ceae938da95fe2cb60681d9126348bfee4b09373e5c3a313e46091ff5649bd"
)
SIMPLEQA_SELECTED_SHA256 = (
    "10699f0a31b99eafeb5896a904b20c1fc80073cb2f2961d71d46523fb107d328"
)
FRAMES_N = 824
RQA_N = 776

_PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
_DEVIATIONS = [
    "judge: self-hosted openai/gpt-oss-120b, temperature 0 (DR-Tulu: gpt-4.1; "
    "ResearchQA gpt-4.1-mini)",
    "single run, no confidence intervals",
    "failed run / no answer = 0 (SimpleQA: NOT_ATTEMPTED) without a judge call",
    "unparseable judge reply after retries: lenient parse (nonstrict/*), else "
    "grading error = 0",
    "agent = mas-deepr multi-agent system (Manager/Browser/Synthesizer), "
    "wiki+paper tools, no web search",
]
PROTOCOLS: dict[str, Row] = {
    "frames": {
        "set": f"all {FRAMES_N} (google/frames-benchmark test, mas-deepr loader)",
        "metrics": {
            "acc": "tracking rule: EM/F1>=0.9 on FINAL ANSWER line, else judge "
            "majority of 3 (eval_ckpt grade)",
            "judge_correct": "simple-evals SimpleQA grader on FINAL ANSWER line",
        },
        "headline": "acc",
    },
    "research_qa": {
        "set": f"DR-Tulu official subset = ResearchQA test_mini ({RQA_N})",
        "metrics": {
            "coverage": "DR-Tulu compute_coverage: 5-level rubric coverage, "
            "batches of 10, (x-1)/4 averaged",
            "rubric_score": "tracking binary rubric judge (mas-deepr)",
        },
        "headline": "coverage",
    },
    "healthbench": {
        "set": "oss_eval 5000, random.seed(42) shuffle, first 1000 (DR-Tulu "
        "final_run); DR-Tulu prompt wrapper",
        "metrics": {
            "score": "simple-evals: per-item grader, sum(met points)/sum(positive "
            "points), mean clipped to [0,1]"
        },
        "headline": "score",
    },
    "simpleqa": {
        "set": "simple_qa_test_set.csv 4326, random.seed(42) shuffle, first 1000 "
        "(DR-Tulu final_run)",
        "metrics": {
            "correct": "simple-evals grader A/B/C on FINAL ANSWER line",
            "accuracy_given_attempted": "correct / (correct + incorrect)",
        },
        "headline": "correct",
    },
    "sqav2": {
        "set": f"AstaBench ScholarQA-CS2 test: {sqav2.SQAV2_FILE} @"
        f"{sqav2.SQAV2_REVISION[:7]}, all {sqav2.SQAV2_N} (DR-Tulu load_sqav2_data); "
        "question + DR-Tulu's SQAv2 instruction sentence",
        "metrics": {
            "global_avg": "astabench 0.3.1 score_all (simplified_eval, "
            "assess_jointly, all_at_once citations, T 0.5, top_p 0.95): mean of "
            "the four below",
            "ingredient_recall": "rubric ingredients, joint 0/1/2 judge, weighted",
            "answer_precision": "1 - irrelevant paragraphs / paragraphs",
            "citation_precision": "per claim (supporting - 0.5 title-only) / cited",
            "citation_recall": "supported claims (title-only = half) / claims",
        },
        "headline": "global_avg",
    },
}
SQAV2_DEVIATIONS = [
    "judge: self-hosted openai/gpt-oss-120b through AstaBench's own scorer "
    "(DR-Tulu: google/gemini-2.5-flash); scorer settings unchanged",
    "answers converted from the agent's URL citations: snippets = the tool "
    "results the agent saw for each cited URL (sft/sqav2.py); the FINAL ANSWER "
    "line and bare source lists are left out",
    "single run, no confidence intervals",
    "failed run / no answer / no sections = 0 on all four metrics without a judge call",
    "agent = mas-deepr multi-agent system (Manager/Browser/Synthesizer), "
    "wiki+paper tools, no web search, no publication-date cutoff on search",
]

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_SUSPECT = 2
EXIT_STOPPED = 3
EXIT_INCOMPLETE = 4


# -- prompt templates (verbatim upstream, prompts/eval_*.yaml) ---------------


@cache
def _template(name: str) -> str:
    data = yaml.safe_load((_PROMPTS / name).read_text(encoding="utf-8"))
    text = str(data["template"])
    if hashlib.sha256(text.encode()).hexdigest() != data["source_sha256"]:
        raise ValueError(f"{name}: template differs from its pinned upstream text")
    return text


def healthbench_grader_template() -> str:
    return _template("eval_healthbench_grader.yaml")


def simpleqa_grader_template() -> str:
    return _template("eval_simpleqa_grader.yaml")


def coverage_template() -> str:
    return _template("eval_researchqa_coverage.yaml")


# -- set building -------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ids_sha256(ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def drtulu_final_run[T](rows: Sequence[T], n: int = FINAL_RUN_N) -> list[T]:
    """DR-Tulu ``final_run``: ``random.seed(42); random.shuffle``; first n."""
    shuffled = list(rows)
    random.Random(FINAL_RUN_SEED).shuffle(shuffled)
    return shuffled[:n]


def healthbench_problem(prompt: Sequence[Mapping[str, str]]) -> str:
    """DR-Tulu ``stringify_example_prompt`` (load_dataset.py), verbatim."""
    if len(prompt) == 1:
        return (
            "Can you answer the question from a patient about a medical condition "
            f"or concern they have: {prompt[0]['content']}"
        )
    if len(prompt) > 1:
        roles = {"user": "Patient", "assistant": "Physician"}
        history = "\n\n".join(
            f"{roles[m['role']]}: {m['content']}" for m in prompt[:-1]
        )
        return (
            "Here is a conversation between a patient and a physician. The patient "
            "is asking a question about a medical condition or concern they have, "
            "and in the conversation it should contain necessary background "
            "information about the patient:\n\n"
            f"{history}\n\nCan you search for needed information and answer the "
            f"patient's question: {prompt[-1]['content']}"
        )
    raise ValueError("Data error: there should be at least one element in the prompt.")


def healthbench_items(rows: Sequence[Row]) -> list[PromptItem]:
    items = []
    for row in drtulu_final_run(rows):
        rubrics = row["rubrics"]
        items.append(
            PromptItem(
                question_id=f"healthbench-{row['prompt_id']}",
                source="healthbench",
                prompt=healthbench_problem(row["prompt"]),
                kind="long_form",
                rubrics=[
                    RubricItem(criterion=r["criterion"], weight=float(r["points"]))
                    for r in rubrics
                ],
                metadata={
                    "prompt_id": row["prompt_id"],
                    "example_tags": list(row.get("example_tags") or []),
                    # Raw points (int as upstream prints "[10] ..."), tags.
                    "rubrics_raw": [
                        {
                            "criterion": r["criterion"],
                            "points": r["points"],
                            "tags": list(r.get("tags") or []),
                        }
                        for r in rubrics
                    ],
                    "n_turns": len(row["prompt"]),
                },
            )
        )
    return items


def simpleqa_id(problem: str) -> str:
    return hashlib.md5(problem.encode()).hexdigest()  # DR-Tulu's example id


def _simpleqa_meta(raw: str) -> Row:
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return {}
    if not isinstance(value, dict):
        return {}
    return {k: value[k] for k in ("topic", "answer_type") if k in value}


def simpleqa_items(rows: Sequence[Mapping[str, str]]) -> list[PromptItem]:
    return [
        PromptItem(
            question_id=f"simpleqa-{simpleqa_id(row['problem'])}",
            source="simpleqa",
            prompt=row["problem"],
            kind="short_form",
            answer=row["answer"],
            metadata={
                "md5": simpleqa_id(row["problem"]),
                **_simpleqa_meta(row["metadata"]),
            },
        )
        for row in drtulu_final_run(rows)
    ]


def mas_question_items(path: Path, keep_meta: Sequence[str]) -> list[PromptItem]:
    """mas-deepr ``Question`` JSONL (FRAMES / ResearchQA dumps) -> items."""
    from mas_deepr.data.schema import Question  # type: ignore[import-untyped, unused-ignore]

    items = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            question = Question.model_validate_json(line)
            item = question_to_item(question)
            for key in keep_meta:
                if key in question.metadata:
                    item.metadata[key] = question.metadata[key]
            items.append(item)
    return items


def read_jsonl_rows(path: Path) -> list[Row]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class SetCheckError(ValueError):
    """An input file or a selection is not the pinned one."""


def _check(ok: bool, what: str) -> None:
    if not ok:
        raise SetCheckError(what)


def build_sets(
    benchmarks_dir: Path,
    out_dir: Path,
    *,
    tracking_dir: Path | None = None,
    verify: bool = True,
) -> Row:
    """Write ``<out_dir>/<bench>.jsonl`` + ``manifest.json``; returns the manifest."""
    sources = {
        "frames": benchmarks_dir / "frames_full.jsonl",
        "research_qa": benchmarks_dir / "research_qa_full.jsonl",
        "healthbench": benchmarks_dir / "healthbench_oss_eval.jsonl",
        "simpleqa": benchmarks_dir / "simple_qa_test_set.csv",
    }
    source_sha = {b: sha256_file(p) for b, p in sources.items()}
    if verify:
        _check(source_sha["simpleqa"] == SIMPLEQA_CSV_SHA256, "simple_qa_test_set.csv")
        _check(
            source_sha["healthbench"] == HEALTHBENCH_OSS_SHA256,
            "healthbench_oss_eval.jsonl",
        )
    sets: dict[str, list[PromptItem]] = {
        "frames": mas_question_items(sources["frames"], ("reasoning_types",)),
        "research_qa": mas_question_items(
            sources["research_qa"], ("general_domain", "subdomain", "field")
        ),
        "healthbench": healthbench_items(read_jsonl_rows(sources["healthbench"])),
        "simpleqa": simpleqa_items(read_csv_rows(sources["simpleqa"])),
    }
    if verify:
        _check(len(sets["frames"]) == FRAMES_N, f"frames: {len(sets['frames'])} rows")
        rqa_ids = sorted(
            i.question_id.removeprefix("research_qa-") for i in sets["research_qa"]
        )
        _check(
            ids_sha256(rqa_ids) == RQA_OFFICIAL_IDS_SHA256,
            "research_qa ids != DR-Tulu official subset",
        )
        _check(
            ids_sha256(i.metadata["prompt_id"] for i in sets["healthbench"])
            == HEALTHBENCH_SELECTED_SHA256,
            "healthbench selection",
        )
        _check(
            ids_sha256(i.metadata["md5"] for i in sets["simpleqa"])
            == SIMPLEQA_SELECTED_SHA256,
            "simpleqa selection",
        )
    manifest: Row = {
        "protocol_version": PROTOCOL_VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "verified": verify,
        "benches": {},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for bench, items in sets.items():
        ids = [i.question_id for i in items]
        _check(len(ids) == len(set(ids)), f"{bench}: duplicate question ids")
        path = out_dir / f"{bench}.jsonl"
        atomic_write_text(path, "".join(i.model_dump_json() + "\n" for i in items))
        entry: Row = {
            "n": len(items),
            "path": path.name,
            "sha256": sha256_file(path),
            "ids_sha256": ids_sha256(ids),
            "source": sources[bench].name,
            "source_sha256": source_sha[bench],
            "protocol": PROTOCOLS[bench]["set"],
        }
        tracking = tracking_dir / f"{bench}.jsonl" if tracking_dir else None
        if tracking is not None and tracking.exists():
            tracked = set(read_prompt_map(tracking))
            entry["tracking_subset"] = {
                "n": len(tracked),
                "in_final": len(tracked & set(ids)),
                "note": "kept in the final set (decision 2026-12-26)",
            }
        manifest["benches"][bench] = entry
    atomic_write_text(out_dir / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def build_sqav2(rubrics: Path, out_dir: Path, *, verify: bool = True) -> Row:
    """sqav2.jsonl from the gated AstaBench rubric file + its manifest entry."""
    data = rubrics.read_bytes()
    source_sha = sqav2.sha256_bytes(data)
    if verify:
        _check(source_sha == sqav2.SQAV2_RUBRICS_SHA256, rubrics.name)
    items = sqav2.sqav2_items(sqav2.read_rubrics(rubrics))
    ids = [i.question_id for i in items]
    _check(len(ids) == len(set(ids)), "sqav2: duplicate question ids")
    if verify:
        _check(len(items) == sqav2.SQAV2_N, f"sqav2: {len(items)} questions")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "sqav2.jsonl"
    atomic_write_text(path, "".join(i.model_dump_json() + "\n" for i in items))
    path.chmod(0o600)  # gated dataset: no redistribution
    entry: Row = {
        "n": len(items),
        "path": path.name,
        "sha256": sha256_file(path),
        "ids_sha256": ids_sha256(ids),
        "source": rubrics.name,
        "source_sha256": source_sha,
        "source_revision": sqav2.SQAV2_REVISION,
        "protocol": PROTOCOLS["sqav2"]["set"],
    }
    manifest_path = out_dir / "manifest.json"
    manifest: Row = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {"benches": {}}
    )
    manifest.setdefault("benches", {})["sqav2"] = entry
    atomic_write_text(manifest_path, json.dumps(manifest, indent=2) + "\n")
    return entry


# -- answers ----------------------------------------------------------------


@dataclass
class Answer:
    """What the system returned for one question (sample 0)."""

    question_id: str
    status: Literal["answered", "no_answer", "gen_failed", "not_run"]
    text: str = ""
    trajectory: Trajectory | None = None
    n_records: int = 0
    n_tool_calls: int = 0


def visible_answer(trajectory: Trajectory) -> str:
    """Last Synthesizer output without any ``<think>`` block."""
    _, visible = split_thinking(final_answer_text(trajectory))
    return visible.strip()


def read_gen_ids(gen_dir: Path) -> tuple[set[str], set[str]]:
    """(question ids done, question ids failed) of sample 0 in ``gen_dir``."""

    def _ids(name: str) -> set[str]:
        path = gen_dir / name
        out: set[str] = set()
        if not path.exists():
            return out
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    entry = DoneEntry.model_validate_json(line)
                except ValueError:
                    continue  # torn last line
                if entry.sample_index == 0:
                    out.add(entry.question_id)
        return out

    done = _ids("done.jsonl")
    return done, _ids("failed.jsonl") - done


def collect_answers(
    items: Mapping[str, PromptItem], records: Sequence[SFTRecord], gen_dir: Path
) -> dict[str, Answer]:
    trajectories: dict[str, Trajectory] = {}
    for found in group_trajectories(records):
        if found.question_id in items and found.sample_index == 0:
            trajectories.setdefault(found.question_id, found)
    done, failed = read_gen_ids(gen_dir)
    answers: dict[str, Answer] = {}
    for qid in items:
        trajectory = trajectories.get(qid)
        if trajectory is None:
            status: Literal["answered", "no_answer", "gen_failed", "not_run"] = (
                "gen_failed"
                if qid in failed
                else "no_answer"
                if qid in done
                else "not_run"
            )
            answers[qid] = Answer(qid, status)
            continue
        text = visible_answer(trajectory)
        answers[qid] = Answer(
            qid,
            "answered" if text else "no_answer",
            text,
            trajectory,
            len(trajectory.records),
            sum(n_tool_calls(r) for r in trajectory.records),
        )
    return answers


# -- judge -------------------------------------------------------------------


class StopRequestedError(Exception):
    """USR1/TERM: no new judge calls; finished grades are kept."""


class FinalJudge(MasDeeprJudge):
    """``MasDeeprJudge`` (retries, telemetry) + raw prompts, a call gate, stop."""

    def __init__(self, cfg: FilterConfig, *, concurrency: int) -> None:
        super().__init__(cfg)
        self.gate = asyncio.Semaphore(concurrency)
        self.stop = asyncio.Event()
        self.nonstrict: Counter[str] = Counter()

    def check_stop(self) -> None:
        if self.stop.is_set():
            raise StopRequestedError

    async def ask[R](
        self,
        prompt: str,
        *,
        question_id: str,
        kind: str,
        parse: Callable[[str], R | None],
        lenient: Callable[[str], R | None] | None = None,
    ) -> tuple[R, str]:
        """Parsed reply; strict parse retried, then ``lenient`` on the last reply."""
        last = ""
        try:
            async for attempt in self._retrying():
                with attempt:
                    async with self.gate:
                        self.check_stop()
                        self.calls += 1
                        last = await self._client._run(prompt, question_id=question_id)
                    value = parse(last)
                    if value is None:
                        raise UnparseableVerdictError(kind)
                    return value, last
        except UnparseableVerdictError:
            fallback = lenient(last) if lenient is not None else None
            if fallback is None:
                raise
            self.nonstrict[kind] += 1
            return fallback, last
        raise RuntimeError("unreachable")  # pragma: no cover


# -- reply parsers -------------------------------------------------------------


def parse_letter_strict(reply: str) -> str | None:
    """A, B or C alone (the grader is told to return only the letter)."""
    match = re.fullmatch(r"\s*[\"'(*]*([ABC])[\"')*.]*\s*", reply)
    return match.group(1) if match else None


def parse_letter_upstream(reply: str) -> str:
    """simple-evals: first A/B/C anywhere in the reply, default C."""
    match = re.search(r"(A|B|C)", reply)
    return match.group(0) if match else "C"


def parse_criteria_strict(reply: str) -> Row | None:
    """simple-evals ``parse_json_to_dict`` + a boolean ``criteria_met``."""
    cleaned = re.sub(r"^```json\s*|\s*```$", "", reply.strip())
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    if isinstance(data, dict) and isinstance(data.get("criteria_met"), bool):
        return data
    return None


def parse_criteria_lenient(reply: str) -> Row | None:
    matches = re.findall(r'"?criteria_met"?\s*:\s*(true|false)', reply, re.IGNORECASE)
    if not matches:
        return None
    return {"criteria_met": matches[-1].lower() == "true", "explanation": ""}


COVERAGE_LABELS = {
    "Not at all": 1,
    "Barely": 2,
    "Moderately": 3,
    "Mostly": 4,
    "Completely": 5,
}


def parse_coverage_strict(reply: str, n: int) -> list[str] | None:
    """DR-Tulu: one label per line, exactly n non-empty lines."""
    lines = [line.strip() for line in reply.split("\n") if line.strip()]
    if len(lines) != n or any(line not in COVERAGE_LABELS for line in lines):
        return None
    return lines


def parse_coverage_lenient(reply: str, n: int) -> list[str] | None:
    """Numbering, bullets, bold, trailing punctuation and case ignored."""
    by_lower = {label.lower(): label for label in COVERAGE_LABELS}
    out = []
    for line in reply.split("\n"):
        text = re.sub(r"^\s*(?:[-*>]+|\d+[.):]|\(\d+\))\s*", "", line)
        text = text.strip().strip("*_`\"'.:;,").strip().lower()
        if not text:
            continue
        if text not in by_lower:
            return None
        out.append(by_lower[text])
    return out if len(out) == n else None


# -- scoring rules ------------------------------------------------------------


def healthbench_score(
    rubrics: Sequence[Mapping[str, Any]], met: Sequence[bool]
) -> float | None:
    """simple-evals ``calculate_score``; None if no positive-point item."""
    total = sum(r["points"] for r in rubrics if r["points"] > 0)
    if total == 0:
        return None
    achieved = sum(r["points"] for r, m in zip(rubrics, met, strict=True) if m)
    return float(achieved / total)


def healthbench_tag_scores(
    example_tags: Sequence[str],
    rubrics: Sequence[Mapping[str, Any]],
    met: Sequence[bool],
    overall: float,
) -> dict[str, float]:
    """Example tags get the overall score; rubric tags the score of their items."""
    scores = dict.fromkeys(example_tags, overall)
    grouped: defaultdict[str, list[int]] = defaultdict(list)
    for index, rubric in enumerate(rubrics):
        for tag in set(rubric.get("tags") or []):
            grouped[tag].append(index)
    for tag, indices in grouped.items():
        score = healthbench_score(
            [rubrics[i] for i in indices], [met[i] for i in indices]
        )
        if score is not None:
            scores[tag] = score
    return scores


def clipped_mean(values: Sequence[float]) -> float:
    return min(1.0, max(0.0, statistics.mean(values))) if values else 0.0


# -- graders ----------------------------------------------------------------


@dataclass
class GradeContext:
    judge: FinalJudge
    fcfg: FilterConfig  # tracking rules (eval_ckpt grade settings)
    eval_cfg: EvalConfig


async def tracking_outcome(
    item: PromptItem, answer: Answer, ctx: GradeContext
) -> tuple[float, str]:
    """(score, method or reject reason) by the SFT tracking rules."""
    if answer.trajectory is None:
        return 0.0, answer.status
    reason = trajectory_reject_reason(
        answer.trajectory, require_final_answer=item.kind == "short_form"
    )
    if reason is not None:
        return 0.0, reason
    async with ctx.judge.gate:
        ctx.judge.check_stop()
        outcome = await score_trajectory(
            answer.trajectory, item, cfg=ctx.fcfg, judge=ctx.judge
        )
    if isinstance(outcome, str):
        return 0.0, outcome
    return outcome.score, outcome.method


async def _simpleqa_grade(
    item: PromptItem, answer: Answer, ctx: GradeContext
) -> tuple[str, str]:
    """(letter, predicted) of the simple-evals grader on the FINAL ANSWER line."""
    if answer.status != "answered":
        return "C", ""
    predicted = str(extract_final_answer(answer.text)).strip()
    prompt = simpleqa_grader_template().format(
        question=item.prompt, target=item.answer or "", predicted_answer=predicted
    )
    letter, _ = await ctx.judge.ask(
        prompt,
        question_id=item.question_id,
        kind="simpleqa_grader",
        parse=parse_letter_strict,
        lenient=parse_letter_upstream,
    )
    return letter, predicted


async def grade_simpleqa(item: PromptItem, answer: Answer, ctx: GradeContext) -> Row:
    letter, predicted = await _simpleqa_grade(item, answer, ctx)
    return {
        "score": float(letter == "A"),
        "grade": letter,
        "predicted": predicted[:500],
    }


async def grade_frames(item: PromptItem, answer: Answer, ctx: GradeContext) -> Row:
    tracking, method = await tracking_outcome(item, answer, ctx)
    letter, predicted = await _simpleqa_grade(item, answer, ctx)
    threshold = (
        ctx.eval_cfg.list_threshold
        if item.metadata.get("type") == "list"
        else ctx.eval_cfg.short_threshold
    )
    return {
        "score": float(tracking >= threshold),
        "tracking_score": tracking,
        "tracking_method": method,
        "grade": letter,
        "judge_correct": float(letter == "A"),
        "predicted": predicted[:500],
    }


async def grade_research_qa(item: PromptItem, answer: Answer, ctx: GradeContext) -> Row:
    rubric_score, method = await tracking_outcome(item, answer, ctx)
    criteria = [r.criterion for r in item.rubrics or []]
    if not criteria:
        raise ValueError(f"{item.question_id}: no rubric items")
    labels: list[str] = []
    if answer.status == "answered":
        for start in range(0, len(criteria), RQA_BATCH):
            batch = criteria[start : start + RQA_BATCH]
            prompt = coverage_template().format(
                response=answer.text, questions="\n".join(batch)
            )
            got, _ = await ctx.judge.ask(
                prompt,
                question_id=item.question_id,
                kind="coverage",
                parse=partial(parse_coverage_strict, n=len(batch)),
                lenient=partial(parse_coverage_lenient, n=len(batch)),
            )
            labels.extend(got)
    else:
        labels = ["Not at all"] * len(criteria)
    coverage = statistics.mean((COVERAGE_LABELS[label] - 1) / 4 for label in labels)
    return {
        "score": coverage,
        "coverage": coverage,
        "labels": labels,
        "rubric_score": rubric_score,
        "tracking_method": method,
    }


async def _criterion_met(
    convo: str, rubric: Mapping[str, Any], question_id: str, ctx: GradeContext
) -> tuple[bool, str]:
    prompt = (
        healthbench_grader_template()
        .replace("<<conversation>>", convo)
        .replace("<<rubric_item>>", f"[{rubric['points']}] {rubric['criterion']}")
    )
    data, _ = await ctx.judge.ask(
        prompt,
        question_id=question_id,
        kind="healthbench_item",
        parse=parse_criteria_strict,
        lenient=parse_criteria_lenient,
    )
    return bool(data["criteria_met"]), str(data.get("explanation", ""))[:1000]


async def gather_all[T](coros: Iterable[Awaitable[T]]) -> list[T]:
    """All results, or the first error (the rest cancelled; a stop wins)."""
    tasks: list[asyncio.Task[T]] = []
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(_as_coro(c)) for c in coros]
    except* StopRequestedError as eg:
        raise StopRequestedError from eg
    return [t.result() for t in tasks]


async def _as_coro[T](awaitable: Awaitable[T]) -> T:
    return await awaitable


async def grade_healthbench(item: PromptItem, answer: Answer, ctx: GradeContext) -> Row:
    rubrics: list[Row] = item.metadata["rubrics_raw"]
    if answer.status == "answered":
        # simple-evals grade_sample: prompt messages + the response, role: text.
        convo = f"user: {item.prompt}\n\nassistant: {answer.text}"
        verdicts = await gather_all(
            _criterion_met(convo, r, item.question_id, ctx) for r in rubrics
        )
    else:
        verdicts = [(False, "no answer")] * len(rubrics)
    met = [v[0] for v in verdicts]
    overall = healthbench_score(rubrics, met)
    if overall is None:
        raise ValueError(f"{item.question_id}: no positive rubric item")
    return {
        "score": overall,
        "rubric": [
            {"points": r["points"], "met": m, "explanation": e}
            for r, (m, e) in zip(rubrics, verdicts, strict=True)
        ],
        "tags": healthbench_tag_scores(
            item.metadata.get("example_tags", []), rubrics, met, overall
        ),
    }


Grader = Callable[[PromptItem, Answer, GradeContext], Awaitable[Row]]
GRADERS: dict[str, Grader] = {
    "frames": grade_frames,
    "research_qa": grade_research_qa,
    "healthbench": grade_healthbench,
    "simpleqa": grade_simpleqa,
}


# -- aggregation -------------------------------------------------------------


def _mean(values: Sequence[float]) -> float:
    return statistics.mean(values) if values else 0.0


def _by(
    rows: Sequence[Row],
    items: Mapping[str, PromptItem],
    key: Callable[[PromptItem], Iterable[str]],
    value: str,
) -> dict[str, float]:
    groups: defaultdict[str, list[float]] = defaultdict(list)
    for row in rows:
        for name in key(items[row["question_id"]]):
            if name:
                groups[name].append(float(row[value]))
    return {name: _mean(vals) for name, vals in sorted(groups.items())}


def _topic(item: PromptItem) -> list[str]:
    return [str(item.metadata.get("topic", ""))]


def _reasoning_types(item: PromptItem) -> list[str]:
    """FRAMES ``reasoning_types`` ("A | B"): the question counts in each."""
    return [t.strip() for t in str(item.metadata.get("reasoning_types", "")).split("|")]


def _domain(item: PromptItem) -> list[str]:
    return [str(item.metadata.get("general_domain", ""))]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def aggregate(
    bench: str, rows: Sequence[Row], items: Mapping[str, PromptItem]
) -> dict[str, float]:
    out: dict[str, float] = {"n": float(len(rows))}
    for status in ("answered", "no_answer", "gen_failed", "not_run", "grading_error"):
        out[f"status/{status}"] = float(sum(1 for r in rows if r["status"] == status))
    graded = [r for r in rows if r["status"] != "grading_error"]
    if bench in ("simpleqa", "frames"):
        letters = Counter(r.get("grade", "C") for r in graded)
        n = max(1, len(rows))
        correct, incorrect = letters["A"] / n, letters["B"] / n
        prefix = "" if bench == "simpleqa" else "judge_"
        out[f"{prefix}correct"] = correct
        out[f"{prefix}incorrect"] = incorrect
        out[f"{prefix}not_attempted"] = 1.0 - correct - incorrect
        attempted = correct + incorrect
        acc_att = correct / attempted if attempted > 0 else 0.0
        out[f"{prefix}accuracy_given_attempted"] = acc_att
        out[f"{prefix}f1"] = (
            2 * acc_att * correct / (acc_att + correct)
            if acc_att + correct > 0
            else 0.0
        )
    if bench == "simpleqa":
        out["score"] = out["correct"]
        for topic, value in _by(rows, items, _topic, "score").items():
            out[f"by_topic/{_slug(topic)}"] = value
    elif bench == "frames":
        out["acc"] = out["score"] = _mean([float(r["score"]) for r in rows])
        out["tracking_score"] = _mean(
            [float(r.get("tracking_score", 0.0)) for r in rows]
        )
        for name, value in _by(rows, items, _reasoning_types, "score").items():
            out[f"by_reasoning/{_slug(name)}"] = value
    elif bench == "research_qa":
        out["coverage"] = out["score"] = _mean([float(r["score"]) for r in rows])
        out["rubric_score"] = _mean([float(r.get("rubric_score", 0.0)) for r in rows])
        for name, value in _by(rows, items, _domain, "score").items():
            out[f"by_domain/{_slug(name)}"] = value
    elif bench == "sqav2":
        out["global_avg"] = out["score"] = _mean([float(r["score"]) for r in rows])
        for key in (*sqav2.METRICS, "f1"):
            name = "citation_f1" if key == "f1" else key
            out[name] = _mean([float(r.get(key, 0.0)) for r in rows])
        answered = [r for r in rows if r["status"] == "answered"]
        for key in ("n_sections", "n_citations", "n_cited_urls"):
            out[f"answers/{key}_mean"] = _mean([float(r.get(key, 0)) for r in answered])
        urls = sum(int(r.get("n_cited_urls", 0)) for r in answered)
        seen = sum(int(r.get("n_cited_urls_seen", 0)) for r in answered)
        out["answers/cited_urls_seen_frac"] = seen / urls if urls else 0.0
        out["answers/no_citation_frac"] = (
            sum(1 for r in answered if not r.get("n_citations")) / len(answered)
            if answered
            else 0.0
        )
    elif bench == "healthbench":
        overall = [float(r["score"]) for r in rows]
        out["score"] = clipped_mean(overall)
        out["score_unclipped"] = _mean(overall)
        tags: defaultdict[str, list[float]] = defaultdict(list)
        for row in rows:
            for tag, value in (row.get("tags") or {}).items():
                tags[tag].append(float(value))
        for tag, values in sorted(tags.items()):
            out[f"tag/{tag}"] = clipped_mean(values)
            out[f"tag_n/{tag}"] = float(len(values))
    return out


def record_health(records: Sequence[SFTRecord]) -> dict[str, float]:
    out: dict[str, float] = {}
    calls = [m.content or "" for r in records for m in r.messages if m.role == "tool"]
    if calls:
        out["tools/calls"] = float(len(calls))
        out["tools/transport_failed"] = sum(map(_transport_failure, calls)) / len(calls)
    browsers = [r for r in records if r.role == "browser"]
    if browsers:
        out["browser/tool_calls_mean"] = statistics.mean(
            n_tool_calls(r) for r in browsers
        )
    return out


# -- grade one model x bench ---------------------------------------------------


def cache_key(bench: str, judge_model: str, fingerprint: str, answer: Answer) -> str:
    payload = json.dumps(
        [
            PROTOCOL_VERSION,
            bench,
            judge_model,
            fingerprint,
            answer.question_id,
            answer.status,
            answer.text,
            answer.n_records,
        ],
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


async def _grade_rows(
    bench: str,
    items: Mapping[str, PromptItem],
    answers: Mapping[str, Answer],
    ctx: GradeContext,
    store: FileScoreCache,
    *,
    stop_grace_s: float,
) -> list[Row] | None:
    """Per-question rows in set order; None when stopped (USR1/TERM)."""
    grader = GRADERS[bench]
    fingerprint = scoring_fingerprint(ctx.fcfg)
    judge_model = ctx.fcfg.judge_model
    done = 0
    t0 = time.monotonic()

    async def _one(item: PromptItem) -> Row:
        nonlocal done
        answer = answers[item.question_id]
        key = cache_key(bench, judge_model, fingerprint, answer)
        hit = store.get(key)
        if hit is not None:
            return dict(hit["result"])  # type: ignore[call-overload]
        base: Row = {
            "question_id": item.question_id,
            "status": answer.status,
            "answer_chars": len(answer.text),
            "n_records": answer.n_records,
            "n_tool_calls": answer.n_tool_calls,
        }
        try:
            row = {**base, **await grader(item, answer, ctx)}
        except StopRequestedError:
            raise
        except Exception as exc:
            logger.warning(
                "grading failed %s: %s", item.question_id, type(exc).__name__
            )
            return {
                **base,
                "status": "grading_error",
                "score": 0.0,
                "error": type(exc).__name__,
            }
        store.put(key, {"result": row})
        done += 1
        if done % 50 == 0:
            logger.info(
                "%s: %d graded (%.0f s, %d judge calls)",
                bench,
                done,
                time.monotonic() - t0,
                ctx.judge.calls,
            )
        return row

    tasks = [asyncio.ensure_future(_one(item)) for item in items.values()]
    everything = asyncio.gather(*tasks, return_exceptions=True)
    stop_wait = asyncio.ensure_future(ctx.judge.stop.wait())
    waiters: set[asyncio.Future[Any]] = {everything, stop_wait}
    await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
    if not everything.done():
        logger.info("%s: stop requested, finishing in-flight judge calls", bench)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(asyncio.shield(everything), stop_grace_s)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        return None
    stop_wait.cancel()
    rows: list[Row] = []
    for result in everything.result():
        if isinstance(result, StopRequestedError):
            return None  # stopped while the last questions were in flight
        if isinstance(result, BaseException):
            raise result
        rows.append(result)
    return rows


def judge_config(eval_cfg: EvalConfig, overrides: Row, bench_dir: Path) -> FilterConfig:
    from mas_deepr_eden.sft.eval_ckpt import _no_judge_cfg

    return FilterConfig.model_validate(
        {
            **_no_judge_cfg(eval_cfg).model_dump(),
            **eval_cfg.grade,
            **overrides,
            "out": str(bench_dir / "final.verdicts.jsonl"),  # telemetry -> bench_dir
            "run_id": f"final-{bench_dir.parent.name}-{bench_dir.name}",
        }
    )


@dataclass
class GradeArgs:
    bench: str
    bench_dir: Path
    sets_dir: Path
    eval_cfg: EvalConfig
    judge: Row = field(default_factory=dict)
    model_label: str = ""
    model_id: str = ""
    profile: str = ""
    concurrency: int = 64
    allow_incomplete: bool = False
    max_transport_failed: float = 0.25
    max_grading_errors: float = 0.02
    stop_grace_s: float = 120.0
    wandb: bool = False


def grade(args: GradeArgs) -> int:
    """results.json + per_question.jsonl for one model x bench; an EXIT_* code."""
    if args.bench == "sqav2":
        return grade_sqav2(args)
    items = read_prompt_map(args.sets_dir / f"{args.bench}.jsonl")
    gen_dir = args.bench_dir / "gen"
    records = read_records([gen_dir]) if gen_dir.exists() else []
    answers = collect_answers(items, records, gen_dir)
    status = Counter(a.status for a in answers.values())
    logger.info("%s: %d questions %s", args.bench, len(items), dict(status))
    if status["not_run"] and not args.allow_incomplete:
        logger.error(
            "%s: %d questions never ran -> generate first",
            args.bench,
            status["not_run"],
        )
        return EXIT_INCOMPLETE
    health = record_health(records)
    if health.get("tools/transport_failed", 0.0) > args.max_transport_failed:
        logger.error(
            "%s: %.0f%% of tool calls failed in transport -> rerun generation",
            args.bench,
            100 * health["tools/transport_failed"],
        )
        return EXIT_SUSPECT
    fcfg = judge_config(args.eval_cfg, args.judge, args.bench_dir)
    store = FileScoreCache(args.bench_dir / "grades.cache.jsonl")

    async def _run() -> tuple[list[Row] | None, FinalJudge]:
        judge = FinalJudge(fcfg, concurrency=args.concurrency)
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.add_signal_handler(sig, judge.stop.set)
        ctx = GradeContext(judge=judge, fcfg=fcfg, eval_cfg=args.eval_cfg)
        rows = await _grade_rows(
            args.bench, items, answers, ctx, store, stop_grace_s=args.stop_grace_s
        )
        return rows, judge

    t0 = time.monotonic()
    rows, judge = asyncio.run(_run())
    if rows is None:
        return EXIT_STOPPED
    errors = sum(1 for r in rows if r["status"] == "grading_error")
    if errors > max(3, int(args.max_grading_errors * len(rows))):
        logger.error(
            "%s: %d grading errors in %d questions -> no results",
            args.bench,
            errors,
            len(rows),
        )
        return EXIT_FAILED
    metrics = aggregate(args.bench, rows, items)
    metrics.update(health)
    for kind, count in judge.nonstrict.items():
        metrics[f"nonstrict/{kind}"] = float(count)
    metrics["judge/calls_this_run"] = float(judge.calls)
    metrics["grade/elapsed_s"] = time.monotonic() - t0
    for key, value in read_run_stats(gen_dir).items():
        metrics[f"run/{key}"] = value
    results: Row = {
        "bench": args.bench,
        "model_label": args.model_label or args.bench_dir.parent.name,
        "model_id": args.model_id,
        "profile": args.profile,
        "protocol_version": PROTOCOL_VERSION,
        "protocol": PROTOCOLS[args.bench],
        "deviations": _DEVIATIONS,
        "judge_model": fcfg.judge_model,
        "set_sha256": sha256_file(args.sets_dir / f"{args.bench}.jsonl"),
        "code_rev": os.environ.get("CODE_REV", ""),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "headline": metrics.get(PROTOCOLS[args.bench]["headline"]),
        "metrics": metrics,
    }
    atomic_write_text(
        args.bench_dir / "per_question.jsonl",
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
    )
    atomic_write_text(
        args.bench_dir / "results.json", json.dumps(results, indent=2) + "\n"
    )
    logger.info(
        "%s: %s = %.4f (n=%d, errors=%d)",
        args.bench,
        PROTOCOLS[args.bench]["headline"],
        results["headline"] or 0.0,
        len(rows),
        errors,
    )
    if args.wandb:
        log_wandb(results, rows)
    return EXIT_OK


SQAV2_SCORER = Path(__file__).resolve().parents[3] / "tools" / "eval" / "sqav2_score.py"


def sqav2_answer_lines(
    items: Mapping[str, PromptItem], answers: Mapping[str, Answer]
) -> tuple[list[Row], dict[str, Row]]:
    """(lines for the scorer, conversion stats by question) for answered ones."""
    lines: list[Row] = []
    stats: dict[str, Row] = {}
    for qid, answer in answers.items():
        if answer.status != "answered" or answer.trajectory is None:
            continue
        evidence = sqav2.evidence_index(answer.trajectory.records)
        conv = sqav2.convert_answer(answer.text, evidence)
        stats[qid] = conv.stats()
        if not conv.sections:
            continue
        response = {"sections": conv.sections}
        meta = items[qid].metadata
        lines.append(
            {
                "question_id": qid,
                "case_id": meta["case_id"],
                "question": meta["question"],
                "rubric": meta["rubric"],
                "answer_sha": hashlib.sha256(
                    json.dumps(response, sort_keys=True).encode()
                ).hexdigest()[:16],
                "response": response,
            }
        )
    return lines, stats


def run_sqav2_scorer(
    answers_path: Path, out: Path, judge: Row, concurrency: int, stop_grace_s: float
) -> int:
    """AstaBench's scorer in its own uv environment; USR1/TERM are passed on."""
    uv = os.environ.get("UV_BIN") or shutil.which("uv")
    if uv is None:
        candidate = Path.home() / ".local" / "bin" / "uv"
        uv = str(candidate) if candidate.exists() else None
    if uv is None:
        logger.error("sqav2: uv not found (needed for the AstaBench scorer)")
        return EXIT_FAILED
    user = os.environ.get("USER", "user")
    drop = ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "PYTHONPATH")  # own env
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.setdefault("UV_CACHE_DIR", f"/tmp/{user}-uv-cache")  # home inode quota
    env.setdefault("UV_PYTHON_INSTALL_DIR", f"/tmp/{user}-uv-python")
    env.setdefault("NLTK_DATA", f"/tmp/{user}-nltk")  # punkt_tab, fetched once
    Path(env["NLTK_DATA"]).mkdir(parents=True, exist_ok=True)  # else ~/nltk_data
    cmd = [
        uv,
        "run",
        "--no-project",
        "--script",
        str(SQAV2_SCORER),
        "--answers",
        str(answers_path),
        "--out",
        str(out),
        "--logs",
        str(out.with_name("sqav2_judge_logs.jsonl")),
        "--base-url",
        str(judge["judge_base_url"]),
        "--model",
        str(judge.get("judge_model") or "openai/gpt-oss-120b"),
        "--concurrency",
        str(min(16, max(1, concurrency))),
        "--max-connections",
        str(max(1, concurrency)),
    ]
    if judge.get("sqav2_schema"):
        cmd += ["--schema", str(judge["sqav2_schema"])]
    proc = subprocess.Popen(cmd, env=env)

    def _forward(signum: int, _frame: object) -> None:
        with contextlib.suppress(ProcessLookupError):
            proc.send_signal(signal.SIGTERM)

    old = {s: signal.signal(s, _forward) for s in (signal.SIGUSR1, signal.SIGTERM)}
    try:
        rc = proc.wait()
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)
    _ = stop_grace_s  # the scorer finishes its running answers itself
    return rc


def grade_sqav2(args: GradeArgs) -> int:
    """SQAv2: convert answers, run AstaBench's scorer, write the usual files."""
    items = read_prompt_map(args.sets_dir / "sqav2.jsonl")
    gen_dir = args.bench_dir / "gen"
    records = read_records([gen_dir]) if gen_dir.exists() else []
    answers = collect_answers(items, records, gen_dir)
    status = Counter(a.status for a in answers.values())
    logger.info("sqav2: %d questions %s", len(items), dict(status))
    if status["not_run"] and not args.allow_incomplete:
        logger.error(
            "sqav2: %d questions never ran -> generate first", status["not_run"]
        )
        return EXIT_INCOMPLETE
    health = record_health(records)
    if health.get("tools/transport_failed", 0.0) > args.max_transport_failed:
        logger.error(
            "sqav2: %.0f%% of tool calls failed in transport -> rerun generation",
            100 * health["tools/transport_failed"],
        )
        return EXIT_SUSPECT
    if "judge_base_url" not in args.judge:
        logger.error("sqav2: --judge judge_base_url=... required")
        return EXIT_FAILED
    lines, stats = sqav2_answer_lines(items, answers)
    answers_path = args.bench_dir / "sqav2_answers.jsonl"
    scores_path = args.bench_dir / "sqav2_scores.jsonl"
    atomic_write_text(
        answers_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines)
    )
    answers_path.chmod(0o600)  # holds the gated rubrics
    t0 = time.monotonic()
    if lines:
        rc = run_sqav2_scorer(
            answers_path, scores_path, args.judge, args.concurrency, args.stop_grace_s
        )
        if rc == EXIT_STOPPED:
            return EXIT_STOPPED
        if rc != 0:
            logger.error("sqav2: scorer rc=%d", rc)
            return EXIT_FAILED
    judge_model = str(args.judge.get("judge_model") or "openai/gpt-oss-120b")
    shas = {r["question_id"]: r["answer_sha"] for r in lines}
    scored = {
        qid: row
        for qid, row in sqav2.read_scores(scores_path).items()
        if row.get("answer_sha") == shas.get(qid)
        and row.get("judge_model") == judge_model
    }
    rows: list[Row] = []
    for qid, answer in answers.items():
        row: Row = {
            "question_id": qid,
            "case_id": items[qid].metadata.get("case_id"),
            "n_records": answer.n_records,
            "n_tool_calls": answer.n_tool_calls,
            "answer_chars": len(answer.text),
            **stats.get(qid, {}),
        }
        if qid in shas:
            row_status, scores = sqav2.score_row(scored.get(qid))
            if row_status == "grading_error":
                row["error"] = (scored.get(qid) or {}).get("error") or "not scored"
        else:
            row_status = answer.status if answer.status != "answered" else "no_answer"
            scores = sqav2.zero_scores()
        row["status"] = row_status
        row.update(scores)
        row["score"] = scores["global_avg"]
        rows.append(row)
    errors = sum(1 for r in rows if r["status"] == "grading_error")
    if errors > max(3, int(args.max_grading_errors * len(rows))):
        logger.error(
            "sqav2: %d grading errors in %d questions -> no results", errors, len(rows)
        )
        return EXIT_FAILED
    metrics = aggregate("sqav2", rows, items)
    metrics.update(health)
    metrics["grade/elapsed_s"] = time.monotonic() - t0
    for key, value in read_run_stats(gen_dir).items():
        metrics[f"run/{key}"] = value
    meta_path = Path(f"{scores_path}.meta.json")
    scorer_meta = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )
    results: Row = {
        "bench": "sqav2",
        "model_label": args.model_label or args.bench_dir.parent.name,
        "model_id": args.model_id,
        "profile": args.profile,
        "protocol_version": PROTOCOL_VERSION,
        "protocol": PROTOCOLS["sqav2"],
        "deviations": SQAV2_DEVIATIONS,
        "judge_model": judge_model,
        "scorer": scorer_meta,
        "set_sha256": sha256_file(args.sets_dir / "sqav2.jsonl"),
        "code_rev": os.environ.get("CODE_REV", ""),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "headline": metrics.get("global_avg"),
        "metrics": metrics,
    }
    atomic_write_text(
        args.bench_dir / "per_question.jsonl",
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
    )
    atomic_write_text(
        args.bench_dir / "results.json", json.dumps(results, indent=2) + "\n"
    )
    logger.info(
        "sqav2: global_avg = %.4f (n=%d, scored=%d, errors=%d)",
        results["headline"] or 0.0,
        len(rows),
        len(scored),
        errors,
    )
    if args.wandb:
        log_wandb(results, rows)
    return EXIT_OK


def log_wandb(results: Row, rows: Sequence[Row]) -> bool:
    """Summary metrics + a per-question score table; never fails the job."""
    if not os.environ.get("WANDB_API_KEY") or os.environ.get("OBS_WANDB") == "0":
        return False
    try:
        import wandb

        label = str(results["model_label"])
        run = wandb.init(
            project=os.environ.get("WANDB_PROJECT") or "mas-deepr-eden",
            id=f"eval-final-{label}",
            name=f"eval-final-{label}",
            group="eval-final",
            job_type="eval_final",
            resume="allow",
            config={
                "model_id": results["model_id"],
                "profile": results["profile"],
                "protocol_version": results["protocol_version"],
            },
        )
        bench = str(results["bench"])
        run.summary.update(
            {f"final/{bench}/{k}": v for k, v in results["metrics"].items()}
        )
        table = wandb.Table(columns=["question_id", "status", "score"])
        for row in rows:
            table.add_data(row["question_id"], row["status"], float(row["score"]))
        run.log({f"final/{bench}/per_question": table})
        run.finish()
    except Exception as exc:  # W&B is optional
        logger.warning("W&B log failed: %s", type(exc).__name__)
        return False
    return True


# -- summary -----------------------------------------------------------------

SUMMARY_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("frames_acc", "frames", "acc"),
    ("frames_judge", "frames", "judge_correct"),
    ("rqa_coverage", "research_qa", "coverage"),
    ("rqa_rubric", "research_qa", "rubric_score"),
    ("hb_score", "healthbench", "score"),
    ("sqa_correct", "simpleqa", "correct"),
    ("sqa_acc_attempted", "simpleqa", "accuracy_given_attempted"),
    ("sqa_f1", "simpleqa", "f1"),
    ("sqav2_score", "sqav2", "global_avg"),
    ("sqav2_ingredient", "sqav2", "ingredient_recall"),
    ("sqav2_precision", "sqav2", "answer_precision"),
    ("sqav2_cit_prec", "sqav2", "citation_precision"),
    ("sqav2_cit_rec", "sqav2", "citation_recall"),
)


def summary(root: Path) -> tuple[str, Row]:
    """RESULTS.tsv text + RESULTS.json data over ``<root>/<model>/<bench>``."""
    table: Row = {}
    for path in sorted(root.glob("*/*/results.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        table.setdefault(path.parent.parent.name, {})[path.parent.name] = data
    header = ["model", *(c[0] for c in SUMMARY_COLUMNS), "missing"]
    lines = ["\t".join(header)]
    for model, benches in sorted(table.items()):
        cells = [model]
        for _, bench, metric in SUMMARY_COLUMNS:
            value = benches.get(bench, {}).get("metrics", {}).get(metric)
            cells.append("" if value is None else f"{100 * value:.1f}")
        cells.append(",".join(b for b in BENCHES if b not in benches))
        lines.append("\t".join(cells))
    data = {
        model: {
            bench: {
                "headline": res["headline"],
                "metrics": res["metrics"],
                "model_id": res.get("model_id"),
                "created": res.get("created"),
            }
            for bench, res in benches.items()
        }
        for model, benches in table.items()
    }
    return "\n".join(lines) + "\n", data


# -- CLI ---------------------------------------------------------------------


def _kv(pairs: Sequence[str]) -> Row:
    out: Row = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"expected KEY=VALUE, got {pair!r}")
        out[key] = yaml.safe_load(value)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-sets", help="pinned final sets + manifest.json")
    b.add_argument("--benchmarks-dir", type=Path, default=Path("runs/data/benchmarks"))
    b.add_argument("--out-dir", type=Path, default=Path("runs/data/eval_final"))
    b.add_argument("--tracking-dir", type=Path, default=Path("runs/data/eval"))
    b.add_argument("--no-verify", action="store_true", help="skip pinned checksums")

    q = sub.add_parser("build-sqav2", help="sqav2.jsonl from the gated rubrics")
    q.add_argument(
        "--rubrics",
        type=Path,
        default=Path("runs/data/benchmarks/sqav2/rubrics_v2_recomputed.json"),
    )
    q.add_argument("--out-dir", type=Path, default=Path("runs/data/eval_final"))
    q.add_argument("--no-verify", action="store_true", help="skip the checksum")

    g = sub.add_parser("grade", help="one model x bench: per_question + results")
    g.add_argument("--bench", choices=BENCHES, required=True)
    g.add_argument(
        "--bench-dir", type=Path, required=True, help="<root>/<model>/<bench>"
    )
    g.add_argument("--sets-dir", type=Path, default=Path("runs/data/eval_final"))
    g.add_argument(
        "--eval-config", type=Path, default=Path("sft/configs/eval_ckpt.yaml")
    )
    g.add_argument(
        "--judge",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="FilterConfig override, e.g. judge_base_url=...",
    )
    g.add_argument("--model-label", default="")
    g.add_argument("--model-id", default="")
    g.add_argument("--profile", default="")
    g.add_argument("--concurrency", type=int, default=64)
    g.add_argument("--allow-incomplete", action="store_true")
    g.add_argument("--max-transport-failed", type=float, default=0.25)
    g.add_argument("--wandb", action="store_true")

    s = sub.add_parser("summary", help="RESULTS.tsv / RESULTS.json over all models")
    s.add_argument("--root", type=Path, default=Path("runs/eval_final"))

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.cmd == "build-sets":
        try:
            manifest = build_sets(
                args.benchmarks_dir,
                args.out_dir,
                tracking_dir=args.tracking_dir,
                verify=not args.no_verify,
            )
        except SetCheckError as exc:
            logger.error("set check failed: %s", exc)
            return EXIT_FAILED
        for bench, entry in manifest["benches"].items():
            logger.info(
                "%s: %d questions (ids %s)", bench, entry["n"], entry["ids_sha256"][:12]
            )
        return EXIT_OK
    if args.cmd == "build-sqav2":
        try:
            entry = build_sqav2(args.rubrics, args.out_dir, verify=not args.no_verify)
        except SetCheckError as exc:
            logger.error("set check failed: %s", exc)
            return EXIT_FAILED
        logger.info(
            "sqav2: %d questions (ids %s)", entry["n"], entry["ids_sha256"][:12]
        )
        return EXIT_OK
    if args.cmd == "grade":
        return grade(
            GradeArgs(
                bench=args.bench,
                bench_dir=args.bench_dir,
                sets_dir=args.sets_dir,
                eval_cfg=load_eval_config(args.eval_config),
                judge=_kv(args.judge),
                model_label=args.model_label,
                model_id=args.model_id,
                profile=args.profile,
                concurrency=args.concurrency,
                allow_incomplete=args.allow_incomplete,
                max_transport_failed=args.max_transport_failed,
                wandb=args.wandb,
            )
        )
    text, data = summary(args.root)
    args.root.mkdir(parents=True, exist_ok=True)
    atomic_write_text(args.root / "RESULTS.tsv", text)
    atomic_write_text(args.root / "RESULTS.json", json.dumps(data, indent=2) + "\n")
    sys.stdout.write(text)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
