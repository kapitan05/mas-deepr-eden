"""Tests for DR-Tulu-8B published-answers converter, SQAv2 citations, judge
agreement, resume-after-stop grading, and W1 task manifests.

Strictly synthetic fake files and fake judges: never includes real SQAv2
rubrics or answers.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pytest
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt

from mas_deepr_eden.queue.board import parse_task
from mas_deepr_eden.queue.schema import TaskSpec
from mas_deepr_eden.sft import drtulu_published as dp
from mas_deepr_eden.sft import eval_final as ef
from mas_deepr_eden.sft import filter as filter_mod
from mas_deepr_eden.sft import sqav2
from mas_deepr_eden.sft.eval_ckpt import EvalConfig
from mas_deepr_eden.sft.schema import PromptItem, RubricItem
from tests.sft import fake_openai_judge

REPO_ROOT = Path(__file__).resolve().parents[2]


# -- synthetic fixtures -------------------------------------------------------


class _FakeJudgeClient:
    """In-memory fake judge compatible with ``FinalJudge`` / ``MasDeeprJudge``."""

    def __init__(self, *, stop_after: int | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self.kinds: Counter[str] = Counter()
        self.stop_after = stop_after
        self.stop_event: asyncio.Event | None = None

    async def _run(self, prompt: str, *, question_id: str | None = None) -> str:
        qid = str(question_id or "")
        self.calls.append((qid, prompt[:60]))
        if (
            self.stop_after is not None
            and len(self.calls) >= self.stop_after
            and self.stop_event is not None
        ):
            self.stop_event.set()
        if "Your job is to look at a conversation and a rubric item" in prompt:
            self.kinds["hb"] += 1
            rubric_block = prompt.split("# Rubric item", 1)[1].split(
                "# Instructions", 1
            )[0]
            met = "GOOD" in rubric_block
            return json.dumps({"criteria_met": met, "explanation": "synthetic"})
        if "Please judge the following questions based on the response" in prompt:
            self.kinds["coverage"] += 1
            qs = prompt.split("Questions:\n", 1)[1].split("\n\nOutput:", 1)[0]
            n = len([line for line in qs.splitlines() if line.strip()])
            return "\n".join(["Mostly"] * n)
        if 'Just return the letters "A", "B", or "C"' in prompt:
            self.kinds["simpleqa"] += 1
            tail = prompt.rsplit("Question:", 1)[1]
            gold = tail.split("Gold target: ", 1)[1].split("\n", 1)[0].strip()
            pred = tail.split("Predicted answer: ", 1)[1].split("\n", 1)[0].strip()
            if not pred or pred.lower() == "unknown":
                return "C"
            return "A" if pred.lower() == gold.lower() else "B"
        self.kinds["other"] += 1
        return json.dumps({"correct": True})

    async def grade_research_rubrics(self, **_kwargs: Any) -> tuple[float, list[Any]]:
        self.kinds["rqa_track"] += 1
        return 0.5, []


def _patch_judge_attrs(
    judge: Any, cfg: filter_mod.FilterConfig, client: _FakeJudgeClient
) -> None:
    judge._client = client
    judge._attempts = cfg.judge_retry_attempts
    judge.notes = defaultdict(list)
    judge._votes = cfg.judge_votes
    judge.calls = 0
    judge._long_pass = cfg.long_pass


@pytest.fixture
def fake_judge(monkeypatch: pytest.MonkeyPatch) -> list[_FakeJudgeClient]:
    clients: list[_FakeJudgeClient] = []

    def _init(self: filter_mod.MasDeeprJudge, cfg: filter_mod.FilterConfig) -> None:
        client = _FakeJudgeClient()
        clients.append(client)
        _patch_judge_attrs(self, cfg, client)

    def _retrying(self: filter_mod.MasDeeprJudge) -> AsyncRetrying:
        return AsyncRetrying(
            retry=retry_if_exception(filter_mod._retry_judge),
            stop=stop_after_attempt(self._attempts),
            reraise=True,
        )

    monkeypatch.setattr(filter_mod.MasDeeprJudge, "__init__", _init)
    monkeypatch.setattr(filter_mod.MasDeeprJudge, "_retrying", _retrying)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    return clients


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def _write_items(sets_dir: Path, bench: str, items: list[PromptItem]) -> None:
    sets_dir.mkdir(parents=True, exist_ok=True)
    (sets_dir / f"{bench}.jsonl").write_text(
        "".join(i.model_dump_json() + "\n" for i in items),
        encoding="utf-8",
    )


def _hb_items(n: int = 3) -> list[PromptItem]:
    return [
        PromptItem(
            question_id=f"healthbench-hb{i}",
            source="healthbench",
            prompt=f"Patient asks synthetic medical question {i}",
            kind="long_form",
            rubrics=[
                RubricItem(criterion="GOOD advice", weight=10.0),
                RubricItem(criterion="EXTRA detail", weight=5.0),
            ],
            metadata={
                "prompt_id": f"hb{i}",
                "example_tags": ["theme:hedging"],
                "rubrics_raw": [
                    {"criterion": "GOOD advice", "points": 10, "tags": ["axis:acc"]},
                    {"criterion": "EXTRA detail", "points": 5, "tags": ["axis:comp"]},
                ],
            },
        )
        for i in range(n)
    ]


def _rqa_items(n: int = 3) -> list[PromptItem]:
    return [
        PromptItem(
            question_id=f"research_qa-orig-{i}",
            source="research_qa",
            prompt=f"Synthetic research question {i}",
            kind="long_form",
            rubrics=[
                RubricItem(criterion=f"Covers point {k}?", weight=1.0) for k in range(3)
            ],
            metadata={"general_domain": "Computer Science"},
        )
        for i in range(n)
    ]


def _sqa_items(n: int = 4) -> list[PromptItem]:
    golds = ["Paris", "Berlin", "Tokyo", "Ottawa"]
    return [
        PromptItem(
            question_id=f"simpleqa-sq{i}",
            source="simpleqa",
            prompt=f"What is capital {i}?",
            kind="short_form",
            answer=golds[i % len(golds)],
            metadata={"md5": f"sq{i}", "topic": "Geography"},
        )
        for i in range(n)
    ]


def _sqav2_rubric(case_id: str, question: str) -> dict[str, Any]:
    return {
        "question": question,
        "case_id": case_id,
        "annotator": "synthetic",
        "exp": "unit",
        "ingredients": [
            {
                "name": "crit_0",
                "criterion": "Synthetic criterion A",
                "weight": 0.6,
                "examples": ["alpha"],
            },
            {
                "name": "crit_1",
                "criterion": "Synthetic criterion B",
                "weight": 0.4,
                "examples": ["beta"],
            },
        ],
    }


def _drtulu_trace(
    call_id: str, docs: list[dict[str, str]], extra_xml: str = ""
) -> dict[str, Any]:
    xml_parts = [
        f'<snippet id="{call_id}-{i}">Title: {d.get("title", "")}\n'
        f"Snippet: {d.get('snippet', '')}</snippet>"
        for i, d in enumerate(docs)
    ]
    return {
        "generated_text": "<think>plan</think>\n" + "\n".join(xml_parts) + extra_xml,
        "tool_calls": [
            {
                "tool_name": "snippet_search",
                "call_id": call_id,
                "query": "synthetic query",
                "documents": docs,
            }
        ],
        "tool_call_count": 1,
        "total_tokens": 120,
        "stopped_reason": "eos",
    }


# -- pinned metadata & checksums ----------------------------------------------


def test_pinned_specs_have_expected_counts_and_valid_hashes() -> None:
    assert set(dp.BENCH_SPECS) == {"healthbench", "research_qa", "simpleqa", "sqav2"}
    assert "frames" not in dp.BENCH_SPECS
    assert len(dp.DRTULU_REVISION) == 40
    assert {b: s.expected_n for b, s in dp.BENCH_SPECS.items()} == {
        "healthbench": 1000,
        "research_qa": 776,
        "simpleqa": 1000,
        "sqav2": 100,
    }
    for bench, spec in dp.BENCH_SPECS.items():
        assert len(spec.answers_sha256) == 64
        int(spec.answers_sha256, 16)
        if bench == "sqav2":
            assert spec.eval_file is None and spec.eval_sha256 is None
        else:
            assert spec.eval_file and spec.eval_sha256 and len(spec.eval_sha256) == 64
            int(spec.eval_sha256, 16)


def test_resolve_source_file_verifies_sha256(tmp_path: Path) -> None:
    f = tmp_path / "sample.jsonl"
    f.write_bytes(b'{"ok": 1}\n')
    good_sha = hashlib.sha256(b'{"ok": 1}\n').hexdigest()
    path, actual = dp.resolve_source_file(
        "sample.jsonl", good_sha, source_dir=tmp_path, verify=True
    )
    assert path == f and actual == good_sha
    with pytest.raises(dp.ConversionError, match="sha256 mismatch"):
        dp.resolve_source_file(
            "sample.jsonl", "0" * 64, source_dir=tmp_path, verify=True
        )
    with pytest.raises(dp.ConversionError, match="missing source file"):
        dp.resolve_source_file("nope.jsonl", good_sha, source_dir=tmp_path, verify=True)


# -- converter tests across all 4 benches + missing-question failures ---------


def test_convert_healthbench_researchqa_simpleqa_and_missing_fails(
    tmp_path: Path,
) -> None:
    sets = tmp_path / "sets"
    src = tmp_path / "drtulu"

    # 1. HealthBench
    hb_items = _hb_items(3)
    _write_items(sets, "healthbench", hb_items)
    hb_rows = [
        {
            "example_id": f"hb{i}",
            "problem": hb_items[i].prompt,
            "final_response": f"Synthetic clinical response {i}",
            "full_traces": _drtulu_trace(f"c{i}", [{"title": "T", "snippet": "S"}]),
        }
        for i in range(3)
    ]
    _write_jsonl(src / dp.BENCH_SPECS["healthbench"].answers_file, hb_rows)
    out_hb = tmp_path / "out" / "healthbench"
    prov = dp.convert_bench(
        "healthbench", sets_dir=sets, bench_dir=out_hb, source_dir=src, verify=False
    )
    assert prov["n_questions"] == 3 and prov["n_empty_final_response"] == 0
    assert (out_hb / "gen" / "GEN_DONE").is_file()
    assert (out_hb / "gen" / "source_provenance.json").is_file()
    recs = filter_mod.read_records([out_hb / "gen"])
    assert len(recs) == 9  # 3 questions x (manager, browser, synthesizer)

    # Missing 1 HealthBench question -> ConversionError (no silent drops!)
    _write_jsonl(src / dp.BENCH_SPECS["healthbench"].answers_file, hb_rows[:2])
    with pytest.raises(dp.ConversionError, match="1/3 set questions missing"):
        dp.convert_bench(
            "healthbench",
            sets_dir=sets,
            bench_dir=tmp_path / "out_miss_hb",
            source_dir=src,
            verify=False,
        )

    # 2. ResearchQA (matched via original_data.orig_id, NOT example_id)
    rqa_items = _rqa_items(3)
    _write_items(sets, "research_qa", rqa_items)
    rqa_rows = [
        {
            "example_id": f"unrelated-idx-{i}",
            "original_data": {"orig_id": f"orig-{i}"},
            "problem": rqa_items[i].prompt,
            "final_response": f"Synthetic research answer {i}",
            "full_traces": _drtulu_trace(f"r{i}", [{"title": "P", "snippet": "S"}]),
        }
        for i in range(3)
    ]
    _write_jsonl(src / dp.BENCH_SPECS["research_qa"].answers_file, rqa_rows)
    out_rqa = tmp_path / "out" / "research_qa"
    prov_rqa = dp.convert_bench(
        "research_qa", sets_dir=sets, bench_dir=out_rqa, source_dir=src, verify=False
    )
    assert prov_rqa["n_questions"] == 3

    # Missing original_data.orig_id -> ConversionError
    bad_rqa = [{**rqa_rows[0], "original_data": {}}]
    _write_jsonl(src / dp.BENCH_SPECS["research_qa"].answers_file, bad_rqa)
    with pytest.raises(dp.ConversionError, match=r"original_data\.orig_id"):
        dp.convert_bench(
            "research_qa",
            sets_dir=sets,
            bench_dir=tmp_path / "out_bad_rqa",
            source_dir=src,
            verify=False,
        )

    # 3. SimpleQA + duplicate id failure + missing final_response key failure
    sqa_items = _sqa_items(3)
    _write_items(sets, "simpleqa", sqa_items)
    sqa_rows = [
        {
            "example_id": f"sq{i}",
            "problem": sqa_items[i].prompt,
            "final_response": "Paris",
            "full_traces": _drtulu_trace(f"s{i}", []),
        }
        for i in range(3)
    ]
    _write_jsonl(src / dp.BENCH_SPECS["simpleqa"].answers_file, sqa_rows)
    prov_sqa = dp.convert_bench(
        "simpleqa",
        sets_dir=sets,
        bench_dir=tmp_path / "out" / "simpleqa",
        source_dir=src,
        verify=False,
    )
    assert prov_sqa["n_questions"] == 3

    _write_jsonl(
        src / dp.BENCH_SPECS["simpleqa"].answers_file, [*sqa_rows, sqa_rows[0]]
    )
    with pytest.raises(dp.ConversionError, match="duplicate matched question_id"):
        dp.convert_bench(
            "simpleqa",
            sets_dir=sets,
            bench_dir=tmp_path / "out_dup_sqa",
            source_dir=src,
            verify=False,
        )

    no_fr = [{k: v for k, v in sqa_rows[0].items() if k != "final_response"}]
    _write_jsonl(src / dp.BENCH_SPECS["simpleqa"].answers_file, no_fr)
    with pytest.raises(dp.ConversionError, match="missing final_response"):
        dp.convert_bench(
            "simpleqa",
            sets_dir=sets,
            bench_dir=tmp_path / "out_nofr_sqa",
            source_dir=src,
            verify=False,
        )


def test_convert_verify_enforces_expected_count(tmp_path: Path) -> None:
    sets = tmp_path / "sets"
    src = tmp_path / "drtulu"
    _write_items(sets, "simpleqa", _sqa_items(2))
    _write_jsonl(src / dp.BENCH_SPECS["simpleqa"].answers_file, [])
    with pytest.raises(dp.ConversionError, match="expected 1000"):
        dp.convert_bench(
            "simpleqa",
            sets_dir=sets,
            bench_dir=tmp_path / "out",
            source_dir=src,
            verify=True,
        )


# -- SQAv2 matching & <cite id=...> -> AstaBench sections ---------------------


def test_convert_sqav2_matches_by_question_and_converts_citations(
    tmp_path: Path,
) -> None:
    sets = tmp_path / "sets"
    src = tmp_path / "drtulu"
    r0 = _sqav2_rubric("case-a", "How do synthetic retrievers rank papers?")
    r1 = _sqav2_rubric("case-b", "Why do citation models drift?")
    items = sqav2.sqav2_items([r0, r1])
    _write_items(sets, "sqav2", items)

    long_snippet = "A" * 2200 + " unique-tail-evidence"
    answer_0 = (
        "## Overview\n\n"
        'Retrievers combine lexical and dense cues <cite id="c1-0, c1-1">'
        "for higher recall</cite>. Nested check: "
        '<cite id="c1-0">outer <cite id="xml-9">inner claim</cite></cite>.\n\n'
        "## Caveats\n\n"
        'Unseen paper reference <cite id="hallucinated-id">needs verification</cite>.'
    )
    rows = [
        {
            "example_id": "any-0",
            # Different casing & extra spaces to test normalization
            "problem": "  how do   synthetic retrievers rank papers? ",
            "final_response": answer_0,
            "full_traces": _drtulu_trace(
                "c1",
                [
                    {
                        "title": "Dense Retrieval Survey",
                        "url": "https://example.org/dense",
                        "snippet": long_snippet,
                    },
                    {
                        "title": "Lexical Methods",
                        "url": "",
                        "snippet": "BM25 baseline snippet.",
                    },
                ],
                extra_xml='\n<snippet id="xml-9">Title: XML Only Paper\n'
                "Snippet: Evidence only present in generated_text XML.</snippet>",
            ),
        },
        {
            "example_id": "any-1",
            "problem": f"{r1['question']}\n\n{sqav2.SQAV2_INSTRUCTION}",
            "final_response": (
                '## Drift\n\n<cite id="c2-0">Drift happens over time.</cite>'
            ),
            "full_traces": _drtulu_trace(
                "c2", [{"title": "Drift Paper", "snippet": "Temporal shift data."}]
            ),
        },
    ]
    _write_jsonl(src / dp.BENCH_SPECS["sqav2"].answers_file, rows)
    out = tmp_path / "out" / "sqav2"
    prov = dp.convert_bench(
        "sqav2", sets_dir=sets, bench_dir=out, source_dir=src, verify=False
    )
    assert prov["n_questions"] == 2
    assert (out / "gen" / "records-00000.jsonl").stat().st_mode & 0o777 == 0o600

    # Verify eval_final.sqav2_answer_lines converts them directly to AstaBench format
    recs = filter_mod.read_records([out / "gen"])
    item_map = filter_mod.read_prompt_map(sets / "sqav2.jsonl")
    answers = ef.collect_answers(item_map, recs, out / "gen")
    lines, stats = ef.sqav2_answer_lines(item_map, answers)
    assert len(lines) == 2
    by_qid = {line["question_id"]: line for line in lines}
    sec0 = by_qid["sqav2-case-a"]["response"]["sections"]
    assert [s["title"] for s in sec0] == ["# Overview", "# Caveats"]
    assert "<cite" not in json.dumps(sec0).lower()
    # c1-0, c1-1, xml-9 all resolved with full snippets; hallucinated-id title-only
    cites_overview = {c["metadata"]["snippet_id"]: c for c in sec0[0]["citations"]}
    assert set(cites_overview) == {"c1-0", "c1-1", "xml-9"}
    assert "unique-tail-evidence" in cites_overview["c1-0"]["snippets"][0]
    assert cites_overview["c1-0"]["title"] == "Dense Retrieval Survey"
    assert cites_overview["c1-0"]["metadata"]["url"] == "https://example.org/dense"
    assert cites_overview["xml-9"]["title"] == "XML Only Paper"
    assert "generated_text XML" in cites_overview["xml-9"]["snippets"][0]
    (halluc,) = sec0[1]["citations"]
    assert halluc["metadata"]["snippet_id"] == "hallucinated-id"
    assert halluc["snippets"] == [] and halluc["title"] == "hallucinated-id"
    assert stats["sqav2-case-a"]["n_cited_urls"] == 4
    assert stats["sqav2-case-a"]["n_cited_urls_seen"] == 3

    # Missing SQAv2 question -> ConversionError
    _write_jsonl(src / dp.BENCH_SPECS["sqav2"].answers_file, rows[:1])
    with pytest.raises(dp.ConversionError, match="1/2 set questions missing"):
        dp.convert_bench(
            "sqav2",
            sets_dir=sets,
            bench_dir=tmp_path / "out_sqav2_miss",
            source_dir=src,
            verify=False,
        )


# -- end-to-end grading + judge agreement + resume after stop -----------------


def test_end_to_end_convert_grade_and_agreement_all_three(
    tmp_path: Path, fake_judge: list[_FakeJudgeClient]
) -> None:
    sets = tmp_path / "sets"
    src = tmp_path / "drtulu"

    # 1. SimpleQA (4 questions: A, B, C, A)
    sqa_items = _sqa_items(4)
    _write_items(sets, "simpleqa", sqa_items)
    preds = ["Paris", "Munich", "Unknown", "Ottawa"]
    _write_jsonl(
        src / dp.BENCH_SPECS["simpleqa"].answers_file,
        [
            {
                "example_id": f"sq{i}",
                "problem": sqa_items[i].prompt,
                "final_response": preds[i],
                "full_traces": _drtulu_trace(f"s{i}", []),
            }
            for i in range(4)
        ],
    )
    (src / str(dp.BENCH_SPECS["simpleqa"].eval_file)).write_text(
        json.dumps(
            {
                "score": 0.5,
                "per_example_results": [
                    {
                        "id": "sq0",
                        "score": True,
                        "metrics": {
                            "is_correct": True,
                            "is_incorrect": False,
                            "is_not_attempted": False,
                        },
                    },
                    {
                        "id": "sq1",
                        "score": False,
                        "metrics": {
                            "is_correct": False,
                            "is_incorrect": True,
                            "is_not_attempted": False,
                        },
                    },
                    {
                        "id": "sq2",
                        "score": False,
                        "metrics": {
                            "is_correct": False,
                            "is_incorrect": False,
                            "is_not_attempted": True,
                        },
                    },
                    {
                        "id": "sq3",
                        "score": False,  # judge disagreement on sq3
                        "metrics": {
                            "is_correct": False,
                            "is_incorrect": True,
                            "is_not_attempted": False,
                        },
                    },
                ],
            }
        )
    )
    sqa_dir = tmp_path / "eval_final" / dp.DRTULU_LABEL / "simpleqa"
    dp.convert_bench(
        "simpleqa", sets_dir=sets, bench_dir=sqa_dir, source_dir=src, verify=False
    )
    args = ef.GradeArgs(
        bench="simpleqa",
        bench_dir=sqa_dir,
        sets_dir=sets,
        eval_cfg=EvalConfig(),
        judge={"judge_model": "fake-judge"},
        model_label=dp.DRTULU_LABEL,
        model_id=dp.DRTULU_MODEL_ID,
        profile="drtulu",
        concurrency=2,
    )
    assert ef.grade(args) == ef.EXIT_OK
    res = json.loads((sqa_dir / "results.json").read_text())
    assert res["headline"] == pytest.approx(0.5)
    agree = dp.judge_agreement_for_bench(
        "simpleqa", bench_dir=sqa_dir, source_dir=src, verify=False
    )
    assert agree["n"] == 4
    assert agree["our_mean"] == pytest.approx(0.5)
    assert agree["their_mean"] == pytest.approx(0.25)
    assert agree["binary_agreement"] == pytest.approx(0.75)
    assert agree["grade_agreement"] == pytest.approx(0.75)
    assert agree["grade_confusion"] == {"A->A": 1, "A->B": 1, "B->B": 1, "C->C": 1}
    assert agree["cohen_kappa"] == pytest.approx(0.5)
    assert (sqa_dir / "judge_agreement.json").is_file()

    # 2. HealthBench (3 questions)
    hb_items = _hb_items(3)
    _write_items(sets, "healthbench", hb_items)
    _write_jsonl(
        src / dp.BENCH_SPECS["healthbench"].answers_file,
        [
            {
                "example_id": f"hb{i}",
                "problem": hb_items[i].prompt,
                "final_response": f"Synthetic medical answer {i}",
                "full_traces": _drtulu_trace(f"h{i}", []),
            }
            for i in range(3)
        ],
    )
    (src / str(dp.BENCH_SPECS["healthbench"].eval_file)).write_text(
        json.dumps(
            {
                "score": 0.6,
                "per_example_results": [
                    {"id": "hb0", "score": 0.65},
                    {"id": "hb1", "score": 0.70},
                    {"id": "hb2", "score": 0.45},
                ],
            }
        )
    )
    hb_dir = tmp_path / "eval_final" / dp.DRTULU_LABEL / "healthbench"
    dp.convert_bench(
        "healthbench", sets_dir=sets, bench_dir=hb_dir, source_dir=src, verify=False
    )
    assert (
        ef.grade(
            ef.GradeArgs(
                bench="healthbench",
                bench_dir=hb_dir,
                sets_dir=sets,
                eval_cfg=EvalConfig(),
                judge={"judge_model": "fake-judge"},
                model_label=dp.DRTULU_LABEL,
                model_id=dp.DRTULU_MODEL_ID,
                profile="drtulu",
                concurrency=2,
            )
        )
        == ef.EXIT_OK
    )
    hb_agree = dp.judge_agreement_for_bench(
        "healthbench", bench_dir=hb_dir, source_dir=src, verify=False
    )
    assert hb_agree["n"] == 3
    assert hb_agree["our_mean"] == pytest.approx(10 / 15, abs=1e-4)
    assert hb_agree["their_mean"] == pytest.approx(0.6)
    assert hb_agree["within_0_10"] == pytest.approx(2 / 3, abs=1e-4)

    # 3. ResearchQA (3 questions)
    rqa_items = _rqa_items(3)
    _write_items(sets, "research_qa", rqa_items)
    _write_jsonl(
        src / dp.BENCH_SPECS["research_qa"].answers_file,
        [
            {
                "example_id": f"e{i}",
                "original_data": {"orig_id": f"orig-{i}"},
                "problem": rqa_items[i].prompt,
                "final_response": f"Synthetic detailed research answer {i}",
                "full_traces": _drtulu_trace(f"r{i}", []),
            }
            for i in range(3)
        ],
    )
    (src / str(dp.BENCH_SPECS["research_qa"].eval_file)).write_text(
        json.dumps(
            {
                "score": 0.75,
                "per_example_results": {
                    f"orig-{i}": [
                        {"rubric": f"c{k}", "score": "Mostly"} for k in range(3)
                    ]
                    for i in range(3)
                },
            }
        )
    )
    rqa_dir = tmp_path / "eval_final" / dp.DRTULU_LABEL / "research_qa"
    dp.convert_bench(
        "research_qa", sets_dir=sets, bench_dir=rqa_dir, source_dir=src, verify=False
    )
    assert (
        ef.grade(
            ef.GradeArgs(
                bench="research_qa",
                bench_dir=rqa_dir,
                sets_dir=sets,
                eval_cfg=EvalConfig(),
                judge={"judge_model": "fake-judge"},
                model_label=dp.DRTULU_LABEL,
                model_id=dp.DRTULU_MODEL_ID,
                profile="drtulu",
                concurrency=2,
            )
        )
        == ef.EXIT_OK
    )
    rqa_agree = dp.judge_agreement_for_bench(
        "research_qa", bench_dir=rqa_dir, source_dir=src, verify=False
    )
    assert rqa_agree["n"] == 3
    assert rqa_agree["our_mean"] == pytest.approx(0.75)
    assert rqa_agree["their_mean"] == pytest.approx(0.75)
    assert rqa_agree["exact_agreement"] == pytest.approx(1.0)
    assert rqa_agree["mae"] == pytest.approx(0.0)


def test_grade_only_resume_after_stop_reuses_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stop mid-grading -> EXIT_STOPPED with partial cache; resume grades only rest."""
    sets = tmp_path / "sets"
    src = tmp_path / "drtulu"
    items = _sqa_items(4)
    _write_items(sets, "simpleqa", items)
    _write_jsonl(
        src / dp.BENCH_SPECS["simpleqa"].answers_file,
        [
            {
                "example_id": f"sq{i}",
                "problem": items[i].prompt,
                "final_response": items[i].answer,
                "full_traces": _drtulu_trace(f"s{i}", []),
            }
            for i in range(4)
        ],
    )
    bench_dir = tmp_path / "eval_final" / dp.DRTULU_LABEL / "simpleqa"
    dp.convert_bench(
        "simpleqa", sets_dir=sets, bench_dir=bench_dir, source_dir=src, verify=False
    )

    clients: list[_FakeJudgeClient] = []
    run_idx = 0

    def _init(self: filter_mod.MasDeeprJudge, cfg: filter_mod.FilterConfig) -> None:
        nonlocal run_idx
        # First run stops after 2 calls; second run finishes cleanly.
        client = _FakeJudgeClient(stop_after=2 if run_idx == 0 else None)
        run_idx += 1
        clients.append(client)
        _patch_judge_attrs(self, cfg, client)

    def _retrying(self: filter_mod.MasDeeprJudge) -> AsyncRetrying:
        return AsyncRetrying(
            retry=retry_if_exception(filter_mod._retry_judge),
            stop=stop_after_attempt(self._attempts),
            reraise=True,
        )

    orig_final_init = ef.FinalJudge.__init__

    def _final_init(
        self: ef.FinalJudge, cfg: filter_mod.FilterConfig, *, concurrency: int
    ) -> None:
        orig_final_init(self, cfg, concurrency=concurrency)
        self._client.stop_event = self.stop

    monkeypatch.setattr(filter_mod.MasDeeprJudge, "__init__", _init)
    monkeypatch.setattr(filter_mod.MasDeeprJudge, "_retrying", _retrying)
    monkeypatch.setattr(ef.FinalJudge, "__init__", _final_init)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)

    args = ef.GradeArgs(
        bench="simpleqa",
        bench_dir=bench_dir,
        sets_dir=sets,
        eval_cfg=EvalConfig(),
        judge={"judge_model": "fake-judge"},
        model_label=dp.DRTULU_LABEL,
        model_id=dp.DRTULU_MODEL_ID,
        profile="drtulu",
        concurrency=1,  # sequential so stop_after=2 caches exactly 2 before stop
        stop_grace_s=2.0,
    )
    # Run 1: stops mid-way, keeps 2 cached grades, no results.json
    assert ef.grade(args) == ef.EXIT_STOPPED
    assert not (bench_dir / "results.json").exists()
    cache_lines = (bench_dir / "grades.cache.jsonl").read_text().splitlines()
    assert len(cache_lines) == 2

    # Run 2: resumes from grades.cache.jsonl, calls judge ONLY for remaining 2
    assert ef.grade(args) == ef.EXIT_OK
    assert len(clients[1].calls) == 2
    res = json.loads((bench_dir / "results.json").read_text())
    assert res["headline"] == pytest.approx(1.0)
    assert res["metrics"]["judge/calls_this_run"] == 2.0


def test_judge_agreement_correlation_and_mismatch_error() -> None:
    our_rows = [
        {"question_id": "healthbench-a", "score": 0.2},
        {"question_id": "healthbench-b", "score": 0.5},
        {"question_id": "healthbench-c", "score": 0.8},
        {"question_id": "healthbench-d", "score": 1.0},
    ]
    their_data = {
        "score": 0.6,
        "per_example_results": [
            {"id": "a", "score": 0.1},
            {"id": "b", "score": 0.5},
            {"id": "c", "score": 0.8},
            {"id": "d", "score": 1.0},
        ],
    }
    rep = dp.compute_judge_agreement(
        "healthbench", our_rows=our_rows, their_eval_data=their_data
    )
    assert rep["n"] == 4
    assert rep["pearson_r"] is not None and rep["pearson_r"] > 0.99
    assert rep["spearman_rho"] == pytest.approx(1.0)
    assert rep["within_0_10"] == pytest.approx(1.0)

    # Mismatched ids raise ConversionError unless allow_partial=True
    with pytest.raises(dp.ConversionError, match="id mismatch"):
        dp.compute_judge_agreement(
            "healthbench", our_rows=our_rows[:3], their_eval_data=their_data
        )
    partial = dp.compute_judge_agreement(
        "healthbench",
        our_rows=our_rows[:3],
        their_eval_data=their_data,
        allow_partial=True,
    )
    assert partial["n"] == 3 and partial["missing_ours"] == 1


def test_cli_convert_and_agreement_exit_codes(tmp_path: Path) -> None:
    sets = tmp_path / "sets"
    src = tmp_path / "drtulu"
    items = _sqa_items(2)
    _write_items(sets, "simpleqa", items)
    _write_jsonl(
        src / dp.BENCH_SPECS["simpleqa"].answers_file,
        [{"example_id": "sq0", "problem": items[0].prompt, "final_response": "Paris"}],
    )
    # Missing sq1 -> CLI returns 1
    rc = dp.main(
        [
            "convert",
            "--bench",
            "simpleqa",
            "--sets-dir",
            str(sets),
            "--bench-dir",
            str(tmp_path / "b"),
            "--source-dir",
            str(src),
            "--no-verify",
        ]
    )
    assert rc == 1


@pytest.mark.skipif(
    shutil.which("uv") is None or os.environ.get("SQAV2_E2E") == "0",
    reason="needs uv (installs astabench 0.3.1 in its own env)",
)
def test_drtulu_sqav2_end_to_end_with_astabench_scorer(tmp_path: Path) -> None:
    sets = tmp_path / "sets"
    src = tmp_path / "drtulu"
    r0 = _sqav2_rubric("0", "How do synthetic retrievers rank papers?")
    _write_items(sets, "sqav2", sqav2.sqav2_items([r0]))
    _write_jsonl(
        src / dp.BENCH_SPECS["sqav2"].answers_file,
        [
            {
                "example_id": "s0",
                "problem": r0["question"],
                "final_response": (
                    "## Retrieval\n\n"
                    'Synthetic retrievers combine cues <cite id="c1-0">'
                    'effectively</cite> and <cite id="unseen">partially</cite>.'
                ),
                "full_traces": _drtulu_trace(
                    "c1",
                    [
                        {
                            "title": "Synthetic Paper",
                            "url": "https://example.org/p",
                            "snippet": (
                                "Dense retrieval combines lexical and neural cues."
                            ),
                        }
                    ],
                ),
            }
        ],
    )
    bench_dir = tmp_path / "eval_final" / dp.DRTULU_LABEL / "sqav2"
    dp.convert_bench(
        "sqav2", sets_dir=sets, bench_dir=bench_dir, source_dir=src, verify=False
    )
    server, url = fake_openai_judge.start(tmp_path / "calls.jsonl")
    try:
        args = ef.GradeArgs(
            bench="sqav2",
            bench_dir=bench_dir,
            sets_dir=sets,
            eval_cfg=EvalConfig(),
            judge={"judge_base_url": url, "judge_model": "openai/gpt-oss-120b"},
            model_label=dp.DRTULU_LABEL,
            model_id=dp.DRTULU_MODEL_ID,
            profile="drtulu",
            concurrency=2,
        )
        assert ef.grade(args) == ef.EXIT_OK
        per_q = json.loads((bench_dir / "per_question.jsonl").read_text())
        assert per_q["status"] == "answered"
        assert per_q["n_cited_urls"] == 2 and per_q["n_cited_urls_seen"] == 1
        assert per_q["score"] > 0.0
        # Resume / rerun: already scored in sqav2_scores.jsonl -> 0 new judge calls
        n_calls = len((tmp_path / "calls.jsonl").read_text().splitlines())
        assert ef.grade(args) == ef.EXIT_OK
        assert len((tmp_path / "calls.jsonl").read_text().splitlines()) == n_calls
    finally:
        server.shutdown()


# -- W1 task manifests --------------------------------------------------------


def test_drtulu_task_manifests_validate_and_match_spec() -> None:
    task_dir = REPO_ROOT / "configs" / "tasks" / "eval_final"
    expected = {
        "eval-final-drtulu-8b-published-hb.json": (
            "healthbench",
            "runs/eval_final/dr-tulu-8b-published/healthbench/judge_agreement.json",
            ["runs/data/eval_final/manifest.json"],
        ),
        "eval-final-drtulu-8b-published-rqa.json": (
            "research_qa",
            "runs/eval_final/dr-tulu-8b-published/research_qa/judge_agreement.json",
            ["runs/data/eval_final/manifest.json"],
        ),
        "eval-final-drtulu-8b-published-sqa.json": (
            "simpleqa",
            "runs/eval_final/dr-tulu-8b-published/simpleqa/judge_agreement.json",
            ["runs/data/eval_final/manifest.json"],
        ),
        "eval-final-drtulu-8b-published-sqav2.json": (
            "sqav2",
            "runs/eval_final/dr-tulu-8b-published/sqav2/results.json",
            [
                "runs/data/eval_final/manifest.json",
                "runs/data/eval_final/sqav2.jsonl",
            ],
        ),
    }
    for fname, (bench, marker, reqs) in expected.items():
        raw = json.loads((task_dir / fname).read_text(encoding="utf-8"))
        task = parse_task(raw)
        spec = TaskSpec.model_validate(raw)
        assert task.shape == "W1" and spec.shape == "W1"
        assert task.profile is None
        assert task.cmd == "bash jobs/sft/eval_final.sh"
        assert task.env["MODEL_LABEL"] == dp.DRTULU_LABEL
        assert task.env["GRADE_ONLY"] == "1"
        assert task.env["PUBLISHED_SOURCE"] == "drtulu"
        assert task.env["BENCHES"] == bench
        assert task.done_marker == marker
        assert list(task.requires) == reqs
