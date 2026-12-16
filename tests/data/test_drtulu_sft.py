import json
from pathlib import Path

import pytest

from mas_deepr_eden.data.drtulu_sft import (
    Row,
    ThinkStep,
    classify_kind,
    clean_gold,
    dataset_stats,
    extract_boxed,
    extract_question,
    parse_snippets,
    parse_trace,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "drtulu_rows.json"


@pytest.fixture(scope="module")
def rows() -> list[Row]:
    data: list[Row] = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return data


def _row(assistant: str, *, user: str = "Q?", row_type: str = "") -> Row:
    return {
        "type": row_type,
        "conversations": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }


def test_real_short_form_google_then_browse(rows: list[Row]) -> None:
    row = rows[0]
    trace = parse_trace(row, row_index=0)
    assert trace.question.startswith("According to the Wikipedia article")
    assert "For the given question" not in trace.question
    assert [s.tool for s in trace.tool_steps] == ["google_search", "browse_webpage"]
    search = trace.tool_steps[0]
    assert search.params == {"num": "5", "gl": "us", "hl": "en"}
    assert search.output_snippets[0].id == "S_xtVhZmB"
    assert search.output_snippets[0].url.startswith("https://en.wikipedia.org/")
    assert search.output_snippets[0].text.startswith("...")
    browse = trace.tool_steps[1]
    assert browse.query == "https://en.wikipedia.org/wiki/Academic_publishing"
    assert "92%" in browse.output_snippets[0].text
    assert trace.boxed_answer == "92%"
    assert trace.kind == classify_kind(row) == "short_form"
    assert any(isinstance(s, ThinkStep) for s in trace.steps)


def test_real_long_form_snippet_search(rows: list[Row]) -> None:
    trace = parse_trace(rows[1])
    assert classify_kind(rows[1]) == "long_form"
    assert {s.tool for s in trace.tool_steps} == {"snippet_search"}
    step = trace.tool_steps[0]
    assert "limit" in step.params and "fieldsOfStudy" in step.params
    assert step.output_snippets and all(not s.url for s in step.output_snippets)
    assert all(s.title for s in step.output_snippets)
    assert trace.citations and trace.citations[0].snippet_ids
    assert "<cite" not in trace.answer_plain


def test_real_calls_nested_in_think(rows: list[Row]) -> None:
    trace = parse_trace(rows[2])
    assert len(trace.tool_steps) == rows[2]["num_tool_calls"]
    snippet = trace.tool_steps[0].output_snippets[0]
    assert snippet.id == "f9ad25e6-0"  # unquoted id
    assert snippet.text and not snippet.text.startswith("Snippet:")
    assert trace.boxed_answer == "Khafr County"
    assert trace.citations[0].snippet_ids == ["f9ad25e6-0"]


def test_malformed_tags_do_not_raise() -> None:
    text = (
        "<think>plan</think>"
        '<call_tool name="google_search">a</call_tool>'
        '<call_tool name="google_search">b'  # unclosed
        "<tool_output>Search Failure - Please retry again</tool_output>"
        "<tool_output><snippet id=x>orphan</snippet></tool_output>"
        "<answer>first</answer><answer>final \\boxed{4\\{2\\}}</answer>"
    )
    trace = parse_trace(_row(text))
    a, b = trace.tool_steps
    assert a.query == "a" and a.raw_output is None
    assert b.query == "b" and b.raw_output == "Search Failure - Please retry again"
    assert not b.output_snippets
    assert trace.answer_text.startswith("final")
    assert trace.boxed_answer == "4\\{2\\}"


def test_bare_boxed_without_answer_tag() -> None:
    trace = parse_trace(_row("<think>x</think>\\boxed{Japan}"))
    assert trace.boxed_answer == "Japan"


def test_tool_aliases_and_cite_ids() -> None:
    text = (
        '<call_tool name="search">q</call_tool><tool_output>'
        '<snippet id="S_1">Title: T\nURL: https://e.com\nText: body</snippet>'
        '</tool_output><answer><cite ids="S_1, S_2">c</cite></answer>'
    )
    trace = parse_trace(_row(text))
    assert trace.tool_steps[0].tool == "google_search"
    assert trace.citations[0].snippet_ids == ["S_1", "S_2"]


def test_parse_snippets_unclosed() -> None:
    out = "<snippet id=a>Title: A\nText: one<snippet id=b>Title: B\nSnippet: two"
    snippets = parse_snippets(out)
    assert [(s.id, s.title, s.text) for s in snippets] == [
        ("a", "A", "one"),
        ("b", "B", "two"),
    ]


def test_extract_boxed() -> None:
    assert extract_boxed("x \\boxed{a} y \\boxed{b{c}}") == "b{c}"
    assert extract_boxed("\\boxed{unclosed") is None
    assert extract_boxed("none") is None


def test_classify_kind_fallbacks() -> None:
    suffix = "\n\nFor the given question, answer in <answer>\\boxed{exact answer}"
    assert classify_kind(_row("", user="Q" + suffix)) == "short_form"
    assert classify_kind(_row("", user="Q\n\nFor the given question, write")) == (
        "long_form"
    )
    assert classify_kind(_row("<answer>\\boxed{1}</answer>")) == "short_form"
    assert classify_kind(_row(f"<answer>{'x ' * 400}\\boxed{{1}}</answer>")) == (
        "long_form"
    )
    assert classify_kind(_row("", row_type="short_form")) == "long_form"


def test_extract_question_from_user_turn() -> None:
    row = _row("", user="What is X?\n\nFor the given question, please think.")
    assert extract_question(row) == "What is X?"


def test_dataset_stats(rows: list[Row]) -> None:
    stats = dataset_stats(rows)
    assert stats.n_rows == 3
    assert stats.kinds == {"short_form": 2, "long_form": 1}
    assert stats.n_tool_calls == sum(int(str(r["num_tool_calls"])) for r in rows)
    assert stats.n_short_form_boxed == 2


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ('<cite id="S_a,S_b">ITV</cite>', "ITV"),
        ('\\cite id="S_a">He was assassinated.</cite>', "He was assassinated."),
        ('Hugh Stewart <cite id="S_a">IMDb lists him</cite>', "Hugh Stewart"),
        ('<cite id="a">mass</cite>; <cite id="b">weight</cite>', "mass; weight"),
        ("17\\ March\\ 1861", "17 March 1861"),
        ("about\\ 400{,}000", "about 400,000"),
        ("Murray Gell\\text{-}Mann", "Murray Gell-Mann"),
        ("St Albans", "St Albans"),
    ],
)
def test_clean_gold(raw: str, clean: str) -> None:
    assert clean_gold(raw) == clean
