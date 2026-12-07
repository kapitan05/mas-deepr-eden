import json
import logging
from pathlib import Path

import pytest

from mas_deepr_eden.data.drtulu_sft import (
    DrTuluTrace,
    Snippet,
    ToolStep,
    parse_trace,
)
from mas_deepr_eden.sft.rewrite import (
    CallUsage,
    Completion,
    DrTuluRewriter,
    Messages,
    RewriteConfig,
    format_tool_output,
    grounding_score,
    map_tool,
    offered_steps,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "drtulu_rows.json"
FINDINGS = (
    "Robert K. Merton found that 92% of cases of simultaneous discovery in the "
    "17th century ended in dispute. Source: "
    "https://en.wikipedia.org/wiki/Academic_publishing"
)


@pytest.fixture
def trace() -> DrTuluTrace:
    rows = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return parse_trace(rows[0], row_index=0)


def _plan(step_ids: list[int], findings: str = FINDINGS) -> str:
    plan = {
        "sub_questions": [
            {
                "sub_question": "What share of 17th-century simultaneous "
                "discoveries ended in dispute according to Merton?",
                "step_ids": step_ids,
                "findings": findings,
            }
        ]
    }
    return "```json\n" + json.dumps(plan) + "\n```"


class FakeTeacher:
    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.calls: list[Messages] = []

    async def __call__(self, messages: Messages) -> Completion:
        self.calls.append(messages)
        reply = self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        return Completion(content=reply, prompt_tokens=100, completion_tokens=20)


def _config(**kw: object) -> RewriteConfig:
    return RewriteConfig(model="teacher", retry_wait_s=0.0, **kw)  # type: ignore[arg-type]


def _step(tool: str, urls: list[str]) -> ToolStep:
    return ToolStep(
        tool=tool,
        query="q",
        output_snippets=[Snippet(id=str(i), url=u) for i, u in enumerate(urls)],
    )


def test_map_tool_policies() -> None:
    wiki = _step("google_search", ["https://en.wikipedia.org/wiki/X"])
    mixed = _step("google_search", ["https://en.wikipedia.org/wiki/X", "https://a.b"])
    assert map_tool(wiki, "auto") == "wikipedia_search"
    assert map_tool(mixed, "auto") == "web_search"
    assert map_tool(mixed, "wikipedia") == "wikipedia_search"
    assert map_tool(wiki, "web") == "web_search"
    assert map_tool(_step("snippet_search", []), "auto") == "semantic_scholar_search"
    assert map_tool(_step("browse_webpage", []), "auto") == "fetch_page"
    assert map_tool(_step("", []), "auto") is None


def test_format_tool_output_matches_maf_serialization() -> None:
    step = ToolStep(
        tool="google_search",
        query="q",
        output_snippets=[Snippet(id="1", title="Café", url="u", text="t")],
    )
    out = format_tool_output(step, "web_search", fetch_max_chars=10)
    assert out == '[{"title": "Caf\\u00e9", "url": "u", "snippet": "t"}]'
    page = format_tool_output(step, "fetch_page", fetch_max_chars=6)
    assert page == "# Café"


def test_grounding_score() -> None:
    assert (
        grounding_score("Merton found 92% dispute", ["Merton found 92% dispute"]) == 1
    )
    assert grounding_score("unrelated invented claims", ["Merton"]) == 0
    assert grounding_score("", ["x"]) == 0


def test_offered_steps_respect_scope(trace: DrTuluTrace) -> None:
    general = offered_steps(trace, _config())
    assert [o.tool for o in general] == ["wikipedia_search", "fetch_page"]
    web = offered_steps(trace, _config(google_policy="web", tool_scope="wiki_paper"))
    assert [o.tool for o in web] == ["fetch_page"]  # web_search not in scope


async def test_rewrite_builds_browser_records(
    trace: DrTuluTrace, caplog: pytest.LogCaptureFixture
) -> None:
    teacher = FakeTeacher([_plan([0, 1])])
    usages: list[CallUsage] = []
    rewriter = DrTuluRewriter(
        teacher, _config(), on_usage=usages.append, system_prompt="SYS"
    )
    with caplog.at_level(logging.INFO):
        outcome = await rewriter.rewrite(trace)

    assert outcome.error is None and outcome.attempts == 1
    (record,) = outcome.records
    assert record.role == "browser" and record.origin == "rewrite"
    assert record.record_id == f"{trace.question_id}:browser:0"
    assert record.metadata["row_index"] == 0
    assert record.metadata["step_ids"] == [0, 1]
    roles = [m.role for m in record.messages]
    assert roles == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert record.messages[0].content == "SYS"

    search_call, fetch_call = record.messages[2], record.messages[4]
    assert search_call.tool_calls and fetch_call.tool_calls
    s_fn, f_fn = search_call.tool_calls[0].function, fetch_call.tool_calls[0].function
    assert s_fn.name == "wikipedia_search"
    assert json.loads(s_fn.arguments) == {"query": trace.tool_steps[0].query}
    assert f_fn.name == "fetch_page"
    assert json.loads(f_fn.arguments) == {
        "url": "https://en.wikipedia.org/wiki/Academic_publishing"
    }
    tool_msg = record.messages[3]
    assert tool_msg.tool_call_id == search_call.tool_calls[0].id
    results = json.loads(tool_msg.content or "")
    assert [r["url"] for r in results] == [
        s.url for s in trace.tool_steps[0].output_snippets
    ]
    assert set(results[0]) == {"title", "url", "snippet"}
    assert "92%" in (record.messages[5].content or "")
    assert record.messages[-1].content == FINDINGS

    tool_names = {t.function["name"] for t in record.tools}
    assert {"wikipedia_search", "fetch_page", "web_search"} <= tool_names

    assert usages[0].prompt_tokens == 100 and usages[0].ok
    # telemetry logs carry no prompt/question text
    assert all(trace.question[:30] not in r.getMessage() for r in caplog.records)


async def test_rewrite_retries_ungrounded_then_succeeds(trace: DrTuluTrace) -> None:
    teacher = FakeTeacher(
        [_plan([0], "Totally fabricated statement about penguins."), _plan([1])]
    )
    usages: list[CallUsage] = []
    outcome = await DrTuluRewriter(
        teacher, _config(), on_usage=usages.append, system_prompt="S"
    ).rewrite(trace)
    assert outcome.attempts == 2 and len(outcome.records) == 1
    assert [u.ok for u in usages] == [False, True]
    assert usages[0].error == "RewriteInvalidError"


@pytest.mark.parametrize(
    "reply",
    [
        "not json at all",
        _plan([7]),  # unknown step
        json.dumps({"sub_questions": []}),
        json.dumps(
            {
                "sub_questions": [
                    {"sub_question": "a", "step_ids": [0], "findings": FINDINGS},
                    {"sub_question": "b", "step_ids": [0], "findings": FINDINGS},
                ]
            }
        ),  # step reused
    ],
)
async def test_rewrite_gives_up_on_invalid(trace: DrTuluTrace, reply: str) -> None:
    teacher = FakeTeacher([reply])
    outcome = await DrTuluRewriter(
        teacher, _config(max_attempts=2), system_prompt="S"
    ).rewrite(trace)
    assert outcome.records == [] and outcome.error
    assert outcome.attempts == 2 and len(teacher.calls) == 2


async def test_rewrite_skips_trace_without_usable_steps() -> None:
    teacher = FakeTeacher([_plan([0])])
    empty = DrTuluTrace(question="q", steps=[ToolStep(tool="google_search", query="x")])
    outcome = await DrTuluRewriter(teacher, _config(), system_prompt="S").rewrite(empty)
    assert outcome.error == "no usable tool steps" and not teacher.calls


async def test_teacher_prompt_rendered_from_yaml(trace: DrTuluTrace) -> None:
    teacher = FakeTeacher([_plan([0, 1])])
    outs = await DrTuluRewriter(teacher, _config(), system_prompt="S").rewrite_many(
        [trace, trace], concurrency=2
    )
    assert len(outs) == 2 and all(o.records for o in outs)
    system, user = teacher.calls[0]
    assert "1 to 4" in system["content"]
    assert "[step 0] wikipedia_search:" in user["content"]
    assert trace.question in user["content"]
