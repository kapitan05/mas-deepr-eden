"""SQAv2: set, evidence index, answer conversion, and grade() end to end with
a fake OpenAI-compatible judge + AstaBench's real scorer (uv, own env)."""

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from mas_deepr_eden.sft import eval_final as ef
from mas_deepr_eden.sft import sqav2
from mas_deepr_eden.sft.eval_ckpt import EvalConfig
from mas_deepr_eden.sft.schema import SFTRecord
from tests.sft import fake_openai_judge
from tests.sft.test_eval_final import _gen, _sets
from tests.sft.test_filter import _rec

RUBRIC: dict[str, Any] = {
    "question": "How do vision-language models fail?",
    "case_id": "0",
    "annotator": "auto",
    "exp": "x",
    "ingredients": [
        {
            "name": "answer_critical_0",
            "criterion": "Explain CLIP",
            "weight": 0.5,
            "examples": ["contrastive"],
        },
        {
            "name": "answer_critical_1",
            "criterion": "Name failure modes",
            "weight": 0.3,
            "examples": ["bias"],
        },
        {
            "name": "valuable_0",
            "criterion": "Mention fixes",
            "weight": 0.2,
            "examples": ["finetune"],
        },
    ],
}


def _search(
    call_id: str, name: str, hits: list[dict[str, str]]
) -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "function": {"name": name, "arguments": '{"query": "q"}'},
                }
            ],
        },
        {"role": "tool", "content": json.dumps(hits), "tool_call_id": call_id},
    ]


def _fetch(call_id: str, url: str, text: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "function": {
                        "name": "fetch_page",
                        "arguments": json.dumps({"url": url}),
                    },
                }
            ],
        },
        {"role": "tool", "content": text, "tool_call_id": call_id},
    ]


PAGE = (
    "Jump to content\n\nIntro text about something else entirely.\n\n"
    "CLIP aligns image and text encoders with a contrastive objective on "
    "400 million pairs, which enables zero-shot classification.\n\n"
    "Unrelated footer."
)


def _records(qid: str, answer: str) -> list[SFTRecord]:
    browser = (
        _search(
            "c1",
            "semantic_scholar_search",
            [
                {
                    "title": "Learning Transferable Visual Models",
                    "url": "https://arxiv.org/abs/2103.00020",
                    "snippet": "We train CLIP with a contrastive objective.",
                },
                {"title": "Other", "url": "https://example.org/other", "snippet": "o"},
            ],
        )
        + _fetch("c2", "https://en.wikipedia.org/wiki/CLIP_(model)", PAGE)
        + _fetch(
            "c3",
            "https://blocked.example.com/x",
            "[fetch_failed: blocked by bot check]",
        )
    )
    return [
        _rec(qid, "manager", "1. a?", source="sqav2"),
        _rec(qid, "browser", "finding", middle=browser, source="sqav2"),
        _rec(qid, "synthesizer", answer, source="sqav2"),
    ]


ANSWER = "\n".join(
    [
        "## Background",
        "",
        "CLIP is trained contrastively ([Radford et al.]"
        "(https://arxiv.org/abs/2103.00020)). It enables zero-shot classification "
        "(https://en.wikipedia.org/wiki/CLIP_(model)).",
        "",
        "## Failures",
        "",
        "Models fail on counting https://unseen.example.net/paper.",
        "",
        "Sources:",
        "- https://arxiv.org/abs/2103.00020",
        "- https://en.wikipedia.org/wiki/CLIP_(model)",
        "",
        "FINAL ANSWER: contrastive training; counting failures",
    ]
)


def test_items_prompt_and_metadata() -> None:
    items = sqav2.sqav2_items([RUBRIC])
    assert items[0].question_id == "sqav2-0" and items[0].kind == "long_form"
    assert items[0].prompt == f"{RUBRIC['question']}\n\n{sqav2.SQAV2_INSTRUCTION}"
    assert items[0].metadata["rubric"] == RUBRIC
    assert items[0].metadata["question"] == RUBRIC["question"]


def test_norm_url() -> None:
    assert sqav2.norm_url("https://www.Example.org/a/#frag") == "example.org/a"
    assert sqav2.norm_url("http://example.org/a).") == "example.org/a"


def test_evidence_index_and_passages() -> None:
    ev = sqav2.evidence_index(_records("sqav2-0", "x"))
    arxiv = ev[sqav2.norm_url("https://arxiv.org/abs/2103.00020")]
    assert arxiv.title == "Learning Transferable Visual Models"
    assert arxiv.snippets == ["We train CLIP with a contrastive objective."]
    wiki = ev[sqav2.norm_url("https://en.wikipedia.org/wiki/CLIP_(model)")]
    assert wiki.page == PAGE and wiki.snippets == []
    assert sqav2.norm_url("https://blocked.example.com/x") not in ev  # failed fetch
    best = sqav2.best_passages(PAGE, "zero-shot classification contrastive objective")
    assert best and "400 million pairs" in best[0]


def test_convert_answer() -> None:
    ev = sqav2.evidence_index(_records("sqav2-0", "x"))
    conv = sqav2.convert_answer(ANSWER, ev)
    assert [s["title"] for s in conv.sections] == ["# Background", "# Failures"]
    background, failures = conv.sections
    assert "FINAL ANSWER" not in json.dumps(conv.sections)
    assert "http" not in background["text"] and "http" not in failures["text"]
    assert background["text"] == (
        "CLIP is trained contrastively (Radford et al. [1]). "
        "It enables zero-shot classification [2]."
    )
    assert failures["text"] == "Models fail on counting [3]."
    assert [c["id"] for c in background["citations"]] == ["[1]", "[2]"]
    c1, c2 = background["citations"]
    assert c1["snippets"] == ["We train CLIP with a contrastive objective."]
    assert c1["title"] == "Learning Transferable Visual Models"
    assert any("400 million pairs" in s for s in c2["snippets"])  # page passage
    (c3,) = failures["citations"]
    assert c3["snippets"] == [] and c3["title"].startswith("https://unseen")
    assert conv.n_urls == 3 and conv.n_urls_seen == 2 and conv.n_citations == 3
    assert conv.n_source_lines_dropped == 3  # "Sources:" + 2 URL lines


def test_sections_follow_drtulu_parse_answer() -> None:
    text = "Intro para.\n\n# Title only\n\n## A\n\nBody a.\n\nMore a.\n\n## B"
    assert sqav2._blocks_to_sections(text) == [
        (None, "Intro para."),
        ("# A", "Body a.\n\nMore a."),
    ]


def test_score_row_and_read_scores(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    path.write_text(
        json.dumps({"question_id": "a", "error": "X", "scores": None})
        + "\n"
        + json.dumps(
            {
                "question_id": "a",
                "error": None,
                "scores": {"global_avg": 0.5, "ingredient_recall": 1.0},
            }
        )
        + "\n"
        + json.dumps({"question_id": "b", "error": "Y", "scores": None})
        + "\n{torn"
    )
    got = sqav2.read_scores(path)
    assert sqav2.score_row(got["a"]) == (
        "answered",
        sqav2.zero_scores() | {"global_avg": 0.5, "ingredient_recall": 1.0},
    )
    assert sqav2.score_row(got["b"])[0] == "grading_error"
    assert sqav2.score_row(None)[0] == "grading_error"


def test_build_sqav2_keeps_other_manifest_entries(tmp_path: Path) -> None:
    rubrics = tmp_path / "r.json"
    rubrics.write_text(json.dumps([RUBRIC, {**RUBRIC, "case_id": "1"}]))
    out = tmp_path / "sets"
    out.mkdir()
    (out / "manifest.json").write_text(json.dumps({"benches": {"frames": {"n": 824}}}))
    entry = ef.build_sqav2(rubrics, out, verify=False)
    assert entry["n"] == 2
    manifest = json.loads((out / "manifest.json").read_text())
    assert set(manifest["benches"]) == {"frames", "sqav2"}
    with pytest.raises(ef.SetCheckError):
        ef.build_sqav2(rubrics, out, verify=True)  # not the pinned file


@pytest.mark.skipif(
    shutil.which("uv") is None or os.environ.get("SQAV2_E2E") == "0",
    reason="needs uv (installs astabench 0.3.1 in its own env)",
)
def test_grade_sqav2_end_to_end_with_astabench_scorer(tmp_path: Path) -> None:
    rows = [RUBRIC, {**RUBRIC, "case_id": "1"}, {**RUBRIC, "case_id": "2"}]
    items = sqav2.sqav2_items(rows)
    sets = _sets(tmp_path, "sqav2", items)
    server, url = fake_openai_judge.start(tmp_path / "calls.jsonl")
    try:
        args = ef.GradeArgs(
            bench="sqav2",
            bench_dir=tmp_path / "root" / "m1" / "sqav2",
            sets_dir=sets,
            eval_cfg=EvalConfig(),
            judge={"judge_base_url": url, "judge_model": "openai/gpt-oss-120b"},
            concurrency=4,
        )
        recs = _records("sqav2-0", ANSWER) + _records("sqav2-1", "FINAL ANSWER: x")
        _gen(args.bench_dir, recs, done=["sqav2-0", "sqav2-1"], failed=["sqav2-2"])
        assert ef.grade(args) == ef.EXIT_OK
        per_q = {
            r["question_id"]: r
            for r in map(json.loads, (args.bench_dir / "per_question.jsonl").open())
        }
        q0 = per_q["sqav2-0"]
        assert q0["status"] == "answered"
        # fake judge: criteria 1 and 3 -> 2 (1.0), criterion 2 -> 1 (0.5)
        assert q0["ingredient_recall"] == pytest.approx(0.5 + 0.15 + 0.2)
        assert q0["answer_precision"] == 1.0
        # [3] has no snippets -> title only -> half credit (AstaBench rule)
        assert q0["citation_recall"] == pytest.approx((3 - 0.5) / 3)
        assert q0["citation_precision"] == pytest.approx((1 + 1 + 0.5) / 3)
        assert q0["score"] == pytest.approx((0.85 + 1 + (2.5 / 3) + (2.5 / 3)) / 4)
        assert per_q["sqav2-1"]["status"] == "no_answer"  # only the FINAL line
        assert per_q["sqav2-2"]["status"] == "gen_failed"
        assert per_q["sqav2-1"]["score"] == per_q["sqav2-2"]["score"] == 0.0
        res = json.loads((args.bench_dir / "results.json").read_text())
        assert res["headline"] == pytest.approx(q0["score"] / 3)
        assert res["scorer"]["astabench"] == "0.3.1"
        assert res["deviations"] == ef.SQAV2_DEVIATIONS
        # second grade: nothing re-scored (same answers, same judge)
        n_calls = len((tmp_path / "calls.jsonl").read_text().splitlines())
        assert ef.grade(args) == ef.EXIT_OK
        assert len((tmp_path / "calls.jsonl").read_text().splitlines()) == n_calls
    finally:
        server.shutdown()
