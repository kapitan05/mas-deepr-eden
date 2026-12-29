"""Rule functions and the end-to-end policy of sft.filter (no network)."""

import json
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from mas_deepr_eden.sft.data_ready import (
    file_sha256,
    records_fingerprint,
    shard_files,
)
from mas_deepr_eden.sft.filter import (
    FileScoreCache,
    FilterConfig,
    MasDeeprJudge,
    Scored,
    TooManyGradingErrorsError,
    Trajectory,
    UnparseableVerdictError,
    balance_roles,
    cap_rewrites,
    filter_records,
    final_answer_text,
    group_trajectories,
    long_judge_prompt,
    needs_judge,
    parse_long_verdict,
    parse_short_verdict,
    read_records,
    record_reject_reasons,
    run_filter,
    score_list,
    score_short_form,
    scoring_fingerprint,
    select_best,
    short_judge_prompt,
    split_list_answer,
    trajectory_reject_reason,
)
from mas_deepr_eden.sft.grounding import unsupported_answer_numbers
from mas_deepr_eden.sft.schema import PromptItem, RubricItem, SFTRecord

Msg = dict[str, object]
BROWSER_TOOLS = [
    {"type": "function", "function": {"name": "wikipedia_search"}},
    {"type": "function", "function": {"name": "fetch_page"}},
]


def _call(name: str = "wikipedia_search") -> Msg:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c1", "function": {"name": name, "arguments": '{"query": "x"}'}}
        ],
    }


def _tool(content: str = '[{"title": "t", "url": "u", "snippet": "s"}]') -> Msg:
    return {"role": "tool", "content": content, "tool_call_id": "c1"}


def _rec(
    qid: str,
    role: str,
    final: str | None,
    *,
    middle: Sequence[Msg] = (),
    sample: int = 0,
    index: int = 0,
    origin: str = "regen",
    source: str = "musique",
    n_tokens: int | None = None,
) -> SFTRecord:
    messages: list[Msg] = [
        {"role": "system", "content": f"{role} system"},
        {"role": "user", "content": "input"},
        *middle,
        {"role": "assistant", "content": final},
    ]
    return SFTRecord.model_validate(
        {
            "record_id": f"{qid}#s{sample}:{origin}:{role}:{index}",
            "question_id": qid,
            "source": source,
            "role": role,
            "origin": origin,
            "messages": messages,
            "teacher_model": "fake",
            "tools": BROWSER_TOOLS if role == "browser" else [],
            "n_tokens": n_tokens,
            "metadata": {"sample_index": sample},
        }
    )


def _trajectory(
    qid: str,
    answer: str = "Paris",
    *,
    sample: int = 0,
    n_browsers: int = 2,
    source: str = "musique",
) -> list[SFTRecord]:
    records = [_rec(qid, "manager", "1. first?\n2. second?", sample=sample)]
    records += [
        _rec(
            qid,
            "browser",
            "finding",
            middle=[_call(), _tool()],
            sample=sample,
            index=i,
        )
        for i in range(n_browsers)
    ]
    records.append(
        _rec(qid, "synthesizer", f"Because.\nFINAL ANSWER: {answer}", sample=sample)
    )
    return [r.model_copy(update={"source": source}) for r in records]


def _direct(qid: str, answer: str = "4") -> list[SFTRecord]:
    return [_rec(qid, "manager", f"DIRECT: {answer}")]


def _item(
    qid: str,
    answer: str | None = "Paris",
    *,
    rubrics: list[RubricItem] | None = None,
    source: str = "musique",
) -> PromptItem:
    return PromptItem(
        question_id=qid,
        source=source,
        prompt="q",
        kind="short_form" if answer is not None else "long_form",
        answer=answer,
        rubrics=rubrics,
    )


def _cfg(tmp_path: Path, **overrides: object) -> FilterConfig:
    base: dict[str, object] = {
        "records": [tmp_path / "records"],
        "prompts": tmp_path / "prompts.jsonl",
        "out": tmp_path / "kept.jsonl",
        "max_role_fraction": {},
    }
    return FilterConfig.model_validate({**base, **overrides})


class FakeJudge:
    def __init__(self, scores: dict[str, list[float]], correct: bool = False) -> None:
        self.scores = scores
        self.correct = correct
        self.rubric_calls: list[tuple[str, int]] = []
        self.short_calls = 0
        self.grounded_calls = 0
        self.grounded = True
        self.number_calls: list[tuple[str, str]] = []
        self.numbers_ok: bool | Exception = True

    async def grade_rubrics(
        self,
        *,
        prompt: str,
        rubrics: Sequence[RubricItem],
        response: str,
        question_id: str,
    ) -> float:
        self.rubric_calls.append((question_id, len(rubrics)))
        return self.scores[question_id].pop(0)

    async def grade_short(
        self, *, question: str, gold: str, response: str, question_id: str
    ) -> bool:
        self.short_calls += 1
        return self.correct

    async def grade_long(
        self, *, question: str, response: str, question_id: str
    ) -> bool:
        return self.correct

    async def grade_grounded(
        self, *, question: str, answer: str, evidence: str, question_id: str
    ) -> bool:
        self.grounded_calls += 1
        return self.grounded

    async def grade_numbers(
        self, *, question: str, claims: str, evidence: str, question_id: str
    ) -> bool:
        self.number_calls.append((claims, evidence))
        if isinstance(self.numbers_ok, Exception):
            raise self.numbers_ok
        return self.numbers_ok


# -- trajectory helpers -------------------------------------------------------


def test_group_and_final_answer() -> None:
    records = _trajectory("q1") + _trajectory("q1", "Rome", sample=1) + _direct("q2")
    trajectories = group_trajectories(records)
    assert [t.key for t in trajectories] == ["q1#0", "q1#1", "q2#0"]
    assert final_answer_text(trajectories[1]).endswith("FINAL ANSWER: Rome")
    assert final_answer_text(trajectories[2]) == ""


# -- trajectory rules ---------------------------------------------------------


def _traj(records: list[SFTRecord]) -> Trajectory:
    return group_trajectories(records)[0]


def test_trajectory_ok_and_direct_rejected() -> None:
    assert trajectory_reject_reason(_traj(_trajectory("q"))) is None
    assert trajectory_reject_reason(_traj(_direct("q"))) == "direct_answer"


@pytest.mark.parametrize(
    ("records", "reason"),
    [
        ([_rec("q", "synthesizer", "FINAL ANSWER: x")], "no_manager"),
        ([_rec("q", "manager", "  ")], "empty_manager_plan"),
        ([_rec("q", "manager", None)], "empty_manager_plan"),
        (
            [_rec("q", "manager", "I think we should search.")],
            "unparsable_manager_plan",
        ),
        ([_rec("q", "manager", "1. a?")], "no_synthesizer"),
        (
            [_rec("q", "manager", "1. a?"), _rec("q", "synthesizer", "It is Paris.")],
            "missing_final_answer",
        ),
    ],
)
def test_trajectory_reject_reasons(records: list[SFTRecord], reason: str) -> None:
    assert trajectory_reject_reason(_traj(records)) == reason


def test_unnumbered_plan_allowed_when_not_required() -> None:
    records = [
        _rec("q", "manager", "What is the capital?"),
        _rec("q", "synthesizer", "FINAL ANSWER: Paris"),
    ]
    assert trajectory_reject_reason(_traj(records), require_numbered_plan=False) is None


# -- record rules -------------------------------------------------------------


def test_clean_records_pass() -> None:
    for record in _trajectory("q"):
        assert record_reject_reasons(record, max_tokens=24000) == []


def test_mcp_failure_rejected() -> None:
    failed = _tool("[mcp_call_failed: timeout]")
    record = _rec("q", "browser", "finding", middle=[_call(), failed])
    assert record_reject_reasons(record) == ["mcp_call_failed"]


@pytest.mark.parametrize(
    "failure",
    [
        "[mcp_call_failed: 429]",
        "[fetch_failed: blocked by bot check]\n\nYou have no tool calls left.",
    ],
)
def test_failed_last_call_tolerated_only_with_evidence(failure: str) -> None:
    def reasons(*results: str, allow: bool = True) -> list[str]:
        middle = [m for r in results for m in (_call(), _tool(r))]
        record = _rec("q", "browser", "finding", middle=middle)
        return record_reject_reasons(record, allow_failed_last_call=allow)

    hit = '[{"title": "t"}]'
    assert reasons(hit, failure) == []
    assert reasons(hit, failure, allow=False)  # off by default
    assert reasons(failure)  # nothing found before
    assert reasons("[]\n\nnote", failure)  # only an empty search before
    assert reasons(hit, failure, failure)  # two failures


def test_sources_must_have_been_shown() -> None:
    hit = '[{"url": "https://en.wikipedia.org/wiki/Ed_Hunt_(director)"}]'

    def reasons(role: str, final: str, shown: str = hit) -> list[str]:
        record = _rec("q", role, final, middle=[_call(), _tool(shown)])
        record = record.model_copy(update={"tools": _rec("q", "browser", "").tools})
        return record_reject_reasons(
            record, require_final_answer=False, require_shown_sources=True
        )

    page = "https://en.wikipedia.org/wiki/Ed_Hunt_(director)"
    assert reasons("browser", f"Hunt ([{page}]({page})).") == []
    assert reasons("browser", "It is October 26, 2023.") == ["uncited_finding"]
    assert reasons("browser", f"{page} and https://made.up/x") == ["unseen_url"]
    assert reasons("synthesizer", "https://made.up/x") == ["unseen_url"]
    assert reasons("synthesizer", "FINAL ANSWER: 4") == []
    escaped = '[{"url": "https://en.wikipedia.org/wiki/A_\\u2013_B"}]'
    cited = "https://en.wikipedia.org/wiki/A_%E2%80%93_B"
    assert reasons("browser", cited, escaped) == []


def test_call_without_reason_rejected() -> None:
    def reasons(text: str | None) -> list[str]:
        call = {**_call(), "content": text}
        record = _rec("q", "browser", "finding", middle=[call, _tool("[1]")])
        return record_reject_reasons(record, require_call_reasons=True)

    assert reasons("I need X, so I search it.") == []
    assert reasons(None) == reasons(" ") == ["call_without_reason"]


def test_short_judge_prompt_and_verdict() -> None:
    prompt = short_judge_prompt(
        question="Where?",
        gold="St Albans",
        response="Long text {x}\nFINAL ANSWER: Rome",
    )
    assert "Predicted answer: Rome\n" in prompt and "Long text" not in prompt
    assert parse_short_verdict("correct: no, wait\n**Correct:** yes") is True
    assert parse_short_verdict("correct: no") is False
    assert parse_short_verdict("maybe") is None


def test_raw_tool_call_text_rejected() -> None:
    leak = '<tool_call>{"name": "wikipedia_search"}</tool_call>'
    in_final = _rec("q", "browser", leak, middle=[_call(), _tool()])
    assert record_reject_reasons(in_final) == ["raw_tool_call_text"]
    mid: Msg = {"role": "assistant", "content": f"let me search {leak}"}
    in_middle = _rec("q", "browser", "ok", middle=[_call(), _tool(), mid])
    assert record_reject_reasons(in_middle) == ["raw_tool_call_text"]
    # a tool *result* quoting the tag is not a leak
    quoted = _rec("q", "browser", "ok", middle=[_call(), _tool("<tool_call> docs")])
    assert record_reject_reasons(quoted) == []


def test_synthesizer_needs_final_answer() -> None:
    record = _rec("q", "synthesizer", "The answer is Paris.")
    assert record_reject_reasons(record) == ["missing_final_answer"]
    assert record_reject_reasons(record, require_final_answer=False) == []
    traj = _traj([_rec("q", "manager", "1. a?"), record])
    assert trajectory_reject_reason(traj) == "missing_final_answer"
    assert trajectory_reject_reason(traj, require_final_answer=False) is None


def test_browser_without_tool_calls() -> None:
    record = _rec("q", "browser", "I already know this.")
    assert record_reject_reasons(record) == ["browser_no_tool_calls"]


def test_token_limit_only_when_set() -> None:
    long = _rec("q", "manager", "1. a?", n_tokens=30000)
    unknown = _rec("q", "manager", "1. a?")
    assert record_reject_reasons(long, max_tokens=24000) == ["too_many_tokens"]
    assert record_reject_reasons(long, max_tokens=None) == []
    assert record_reject_reasons(unknown, max_tokens=24000) == []


def test_empty_final_assistant() -> None:
    record = _rec("q", "browser", "", middle=[_call(), _tool()])
    assert "empty_final_assistant" in record_reject_reasons(record)


# -- scoring / selection ------------------------------------------------------


def test_score_short_form() -> None:
    text = "Long explanation about London.\nFINAL ANSWER: the Paris"
    assert score_short_form(text, "Paris") == 1.0
    assert score_short_form(text, "Lutetia", ["paris"]) == 1.0
    assert score_short_form("FINAL ANSWER: Paris, France", "Paris") == pytest.approx(
        2 / 3
    )
    assert score_short_form("FINAL ANSWER: Rome", "Paris") == 0.0


def test_select_best() -> None:
    def scored(sample: int, score: float) -> Scored:
        return Scored(Trajectory("q", sample), score, "em_f1")

    candidates = [scored(0, 0.7), scored(1, 0.9), scored(2, 0.9)]
    best = select_best(candidates, threshold=0.6)
    assert best is not None and best.trajectory.sample_index == 1
    assert select_best(candidates, threshold=0.95) is None
    assert select_best([], threshold=0.0) is None


# -- balancing ----------------------------------------------------------------


def test_cap_rewrites() -> None:
    browser = [_call(), _tool()]
    regen = [_rec(f"g{i}", "browser", "f", middle=browser) for i in range(7)]
    rewrites = [
        _rec(f"w{i}", "browser", "f", middle=browser, origin="rewrite")
        for i in range(10)
    ]
    others = [_rec(f"m{i}", "manager", "1. a?") for i in range(50)]
    kept, dropped = cap_rewrites([*regen, *rewrites, *others], fraction=0.30)
    assert dropped == 7  # 3 / (3 + 7) = 30% of Browser records
    assert sum(1 for r in kept if r.origin == "rewrite") == 3
    assert sum(1 for r in kept if r.role == "manager") == 50


def test_balance_roles() -> None:
    records = [r for i in range(10) for r in _trajectory(f"q{i}", n_browsers=4)]
    kept, dropped = balance_roles(records, max_fraction={"browser": 0.5})
    assert dropped == {"browser": 20}
    assert sum(1 for r in kept if r.role == "browser") == 20
    assert sum(1 for r in kept if r.role != "browser") == 20
    same, none = balance_roles(records, max_fraction={})
    assert same == records and none == {}


# -- whole policy -------------------------------------------------------------


async def test_filter_short_form_best_per_question(tmp_path: Path) -> None:
    records = (
        _trajectory("q1", "Rome")  # wrong
        + _trajectory("q1", "Paris", sample=1)  # right -> kept
        + _trajectory("q2", "Rome")  # wrong, only sample -> question lost
        + _trajectory("q3", "Paris")
        + _trajectory("q3", "Paris", sample=1)  # tie -> sample 0 wins
        + _trajectory("q4", "Paris")  # no PromptItem
    )
    items = {q: _item(q) for q in ("q1", "q2", "q3")}
    result = await filter_records(records, items, cfg=_cfg(tmp_path))

    kept = result.records
    assert {r.question_id for r in kept} == {"q1", "q3"}
    assert {r.metadata["sample_index"] for r in kept if r.question_id == "q1"} == {1}
    assert {r.metadata["sample_index"] for r in kept if r.question_id == "q3"} == {0}
    assert all(r.score == 1.0 for r in kept)
    stats = result.stats
    assert stats.input_questions == 4 and stats.kept_questions == 2
    assert stats.question_yield == 0.5
    assert stats.trajectory_rejects == {
        "no_prompt_item": 1,
        "below_threshold": 2,
        "not_best": 1,
    }
    assert stats.kept_by_role == {"manager": 2, "browser": 4, "synthesizer": 2}
    assert stats.by_source["musique"].kept_questions == 2
    assert stats.source_yield == {"musique": 0.5}
    assert stats.score_methods == {"em_f1": 2}
    verdicts = {(v.question_id, v.sample_index): v for v in result.verdicts}
    assert len(verdicts) == 6
    assert verdicts[("q1", 1)].kept and verdicts[("q1", 1)].score == 1.0
    assert verdicts[("q1", 0)].reason == "below_threshold"
    assert verdicts[("q3", 1)].reason == "not_best"
    assert verdicts[("q4", 0)].reason == "no_prompt_item"


async def test_filter_drops_bad_records_but_keeps_trajectory(tmp_path: Path) -> None:
    records = _trajectory("q1", n_browsers=1)
    records.append(
        _rec(
            "q1",
            "browser",
            "finding",
            middle=[_call(), _tool("[mcp_call_failed: 503]")],
            index=7,
        )
    )
    records.append(_rec("q1", "browser", "no search", index=8))
    # Default rejects whole trajectory when a Browser hit a tainting error.
    strict = await filter_records(records, {"q1": _item("q1")}, cfg=_cfg(tmp_path))
    assert strict.records == []
    assert strict.stats.trajectory_rejects == {"tainted_trajectory": 1}
    assert strict.stats.record_rejects == {
        "mcp_call_failed": 1,
        "browser_no_tool_calls": 1,
    }
    (verdict,) = strict.verdicts
    assert not verdict.kept and verdict.reason == "tainted_trajectory"
    assert sorted(r for rs in verdict.record_rejects.values() for r in rs) == [
        "browser_no_tool_calls",
        "mcp_call_failed",
    ]
    # With reject_trajectory_on_browser_error=False, clean records still survive.
    permissive = await filter_records(
        records,
        {"q1": _item("q1")},
        cfg=_cfg(tmp_path, reject_trajectory_on_browser_error=False),
    )
    assert len(permissive.records) == 3


async def test_filter_long_form_uses_judge(tmp_path: Path) -> None:
    rubrics = [RubricItem(criterion="covers X", weight=1.0)]
    records = (
        _trajectory("l1", "a", source="dr_tulu_sft")
        + _trajectory("l1", "b", sample=1, source="dr_tulu_sft")
        + _trajectory("l2", "c", source="dr_tulu_sft")
        + _trajectory("l3", "d", source="dr_tulu_sft")
    )
    items = {
        "l1": _item("l1", None, rubrics=rubrics, source="dr_tulu_sft"),
        "l2": _item("l2", None, rubrics=rubrics, source="dr_tulu_sft"),
        "l3": _item("l3", None, source="dr_tulu_sft"),  # no rubrics -> defaults
    }
    judge = FakeJudge({"l1": [0.4, 0.8], "l2": [0.3], "l3": [0.9]})
    cfg = _cfg(tmp_path, long_score_threshold=0.5)
    result = await filter_records(records, items, cfg=cfg, judge=judge)

    assert {r.question_id for r in result.records} == {"l1", "l3"}
    l1 = [r for r in result.records if r.question_id == "l1"]
    assert {r.metadata["sample_index"] for r in l1} == {1}
    assert all(r.score == 0.8 for r in l1)
    assert ("l3", len(cfg.default_rubrics)) in judge.rubric_calls
    assert result.stats.score_methods == {"rubrics": 1, "default_rubrics": 1}
    assert result.stats.by_source["dr_tulu_sft"].mean_kept_score == pytest.approx(0.85)


async def test_filter_long_form_allows_missing_final_answer(tmp_path: Path) -> None:
    rubrics = [RubricItem(criterion="covers X", weight=1.0)]
    long_prose = [
        _rec("l1", "manager", "1. Search X", source="dr_tulu_sft"),
        _rec(
            "l1",
            "browser",
            "finding",
            middle=[_call(), _tool()],
            source="dr_tulu_sft",
        ),
        _rec(
            "l1",
            "synthesizer",
            "Detailed report covering X with citation [1](https://example.com).",
            source="dr_tulu_sft",
        ),
    ]
    short_prose = [
        _rec("s1", "manager", "1. Who?", source="musique"),
        _rec(
            "s1",
            "browser",
            "finding",
            middle=[_call(), _tool()],
            source="musique",
        ),
        _rec("s1", "synthesizer", "The answer is Paris.", source="musique"),
    ]
    items = {
        "l1": _item("l1", None, rubrics=rubrics, source="dr_tulu_sft"),
        "s1": _item("s1", "Paris", source="musique"),
    }
    judge = FakeJudge({"l1": [0.9]})
    result = await filter_records(
        [*long_prose, *short_prose],
        items,
        cfg=_cfg(tmp_path, long_score_threshold=0.5),
        judge=judge,
    )
    assert {r.question_id for r in result.records} == {"l1"}
    assert result.stats.trajectory_rejects == {"missing_final_answer": 1}


async def test_ungraded_policies_and_missing_judge(tmp_path: Path) -> None:
    records = _trajectory("l1", "a")
    items = {"l1": _item("l1", None)}
    keep = await filter_records(
        records, items, cfg=_cfg(tmp_path, ungraded_policy="keep")
    )
    assert len(keep.records) == 4 and keep.stats.score_methods == {"ungraded": 1}
    drop = await filter_records(
        records, items, cfg=_cfg(tmp_path, ungraded_policy="drop")
    )
    assert drop.records == [] and drop.stats.trajectory_rejects == {"ungraded": 1}
    no_judge = await filter_records(records, items, cfg=_cfg(tmp_path))
    assert no_judge.stats.trajectory_rejects == {"no_judge": 1}


async def test_short_judge_fallback(tmp_path: Path) -> None:
    records = _trajectory("q1", "City of Light")
    items = {"q1": _item("q1")}
    judge = FakeJudge({}, correct=True)
    off = await filter_records(records, items, cfg=_cfg(tmp_path), judge=judge)
    assert off.records == [] and judge.short_calls == 0
    cfg = _cfg(tmp_path, short_judge_fallback=True)
    on = await filter_records(records, items, cfg=cfg, judge=judge)
    assert len(on.records) == 4 and on.stats.score_methods == {"judge_short": 1}


async def test_judge_error_rejects_only_that_trajectory(tmp_path: Path) -> None:
    rubrics = [RubricItem(criterion="c", weight=1.0)]
    records = _trajectory("l1") + _trajectory("l2")
    items = {q: _item(q, None, rubrics=rubrics) for q in ("l1", "l2")}
    judge = FakeJudge({"l1": [], "l2": [1.0]})  # l1 -> IndexError
    result = await filter_records(records, items, cfg=_cfg(tmp_path), judge=judge)
    assert {r.question_id for r in result.records} == {"l2"}
    assert result.stats.trajectory_rejects == {"grading_error": 1}


async def test_direct_rejected_and_role_balance_in_policy(tmp_path: Path) -> None:
    records = [r for i in range(9) for r in _trajectory(f"q{i}", n_browsers=4)]
    records += [r for i in range(5) for r in _direct(f"d{i}", "Paris")]
    items = {r.question_id: _item(r.question_id) for r in records}
    cfg = _cfg(tmp_path, max_role_fraction={"browser": 0.5})
    result = await filter_records(records, items, cfg=cfg)
    assert result.stats.trajectory_rejects == {"direct_answer": 5}
    assert result.stats.balance_drops == {"role:browser": 18}
    assert result.stats.kept_by_role == {"manager": 9, "browser": 18, "synthesizer": 9}


def test_split_list_answer() -> None:
    assert split_list_answer("a; b, c; d.") == ["a", "b, c", "d"]
    assert split_list_answer("a, b, and c") == ["a", "b", "c"]
    assert split_list_answer("\n- a\n- b\n") == ["a", "b"]
    assert split_list_answer("1. a\n2) b") == ["a", "b"]


def test_score_list_counts_items_not_tokens() -> None:
    gold = [["autism", "ASD"], ["epilepsy"], ["ADHD"]]
    assert score_list("FINAL ANSWER: epilepsy; ASD; adhd", gold) == 1.0
    assert score_list("FINAL ANSWER: autism, ADHD", gold) == pytest.approx(0.8)
    # two names of one entry match it once
    assert score_list("FINAL ANSWER: autism; ASD", gold) == pytest.approx(0.4)
    assert score_list("FINAL ANSWER: flu", gold) == 0.0
    assert score_list("x\nFINAL ANSWER:\n- ADHD\n- autism\n- epilepsy", gold) == 1.0


async def test_list_question_uses_item_f1_then_judge(tmp_path: Path) -> None:
    entries = [["autism"], ["epilepsy"], ["ADHD"]]
    item = _item("q1", "autism; epilepsy; ADHD").model_copy(
        update={"metadata": {"type": "list", "entries": entries}}
    )
    cfg = _cfg(tmp_path, short_f1_threshold=0.9, short_judge_fallback=True)
    judge = FakeJudge({}, correct=True)
    good = _trajectory("q1", "ADHD; autism")  # item F1 0.8
    kept = await filter_records(good, {"q1": item}, cfg=cfg, judge=judge)
    assert kept.stats.score_methods == {"list_f1": 1} and judge.short_calls == 0
    poor = _trajectory("q1", "ADHD")  # item F1 0.5 -> judge decides
    judged = await filter_records(poor, {"q1": item}, cfg=cfg, judge=judge)
    assert judged.stats.score_methods == {"judge_short": 1}


async def test_token_counter_fills_n_tokens(tmp_path: Path) -> None:
    records = _trajectory("q1", n_browsers=1)

    def count(record: SFTRecord) -> int:
        return 30000 if record.role == "browser" else 100

    result = await filter_records(
        records, {"q1": _item("q1")}, cfg=_cfg(tmp_path), count_tokens=count
    )
    assert [r.role for r in result.records] == ["manager", "synthesizer"]
    assert all(r.n_tokens == 100 for r in result.records)
    assert result.stats.record_rejects == {"too_many_tokens": 1}


def test_needs_judge(tmp_path: Path) -> None:
    short, long = _item("s"), _item("l", None)
    assert not needs_judge([short], _cfg(tmp_path))
    assert needs_judge([short], _cfg(tmp_path, short_judge_fallback=True))
    assert needs_judge([long], _cfg(tmp_path))
    assert not needs_judge([long], _cfg(tmp_path, ungraded_policy="keep"))


async def test_run_filter_io(tmp_path: Path) -> None:
    shard_dir = tmp_path / "records"
    shard_dir.mkdir()
    good, bad = _trajectory("q1"), _trajectory("q2", "Rome")
    (shard_dir / "records-00000.jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for r in good)
    )
    (shard_dir / "records-00001.jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for r in [*bad, good[0]])
    )
    (tmp_path / "prompts.jsonl").write_text(
        "".join(_item(q).model_dump_json() + "\n" for q in ("q1", "q2"))
    )
    cfg = _cfg(tmp_path)
    assert len(read_records(cfg.records)) == 8  # duplicate record_id collapsed
    stats = await run_filter(cfg)
    kept = [SFTRecord.model_validate_json(x) for x in cfg.out.read_text().splitlines()]
    assert {r.question_id for r in kept} == {"q1"} and len(kept) == 4
    on_disk = json.loads(cfg.stats_path().read_text())
    assert on_disk["kept_records"] == stats.kept_records == 4
    assert on_disk["by_source"]["musique"]["questions"] == 2
    verdict_rows = [json.loads(x) for x in cfg.verdicts_path().read_text().splitlines()]
    assert {(v["question_id"], v["kept"]) for v in verdict_rows} == {
        ("q1", True),
        ("q2", False),
    }


def test_unoffered_tool_call_and_tool_errors_rejected() -> None:
    invented = _rec("q", "browser", "ok", middle=[_call("web_search"), _tool()])
    assert "unoffered_tool_call" in record_reject_reasons(invented)
    not_found = _rec(
        "q",
        "browser",
        "ok",
        middle=[_call(), _tool('Error: Requested function "x" not found.')],
    )
    assert record_reject_reasons(not_found) == ["tool_error_result"]
    no_tools = _rec("q", "synthesizer", "FINAL ANSWER: x", middle=[_call(), _tool()])
    assert "unoffered_tool_call" in record_reject_reasons(no_tools)


def test_hf_token_counter_counts_real_tokens() -> None:
    from mas_deepr_eden.sft.filter import hf_token_counter

    try:
        count = hf_token_counter("Qwen/Qwen3-4B-Instruct-2507")
    except Exception as exc:
        pytest.skip(f"tokenizer unavailable: {type(exc).__name__}")
    record = _rec("q", "manager", "one two three four five six seven eight")
    assert count(record) > 10  # was 2: len() of a 2-key BatchEncoding


async def test_fetch_failed_policies_and_tainted_synthesizer(tmp_path: Path) -> None:
    # Unrecovered [fetch_failed:] -> rejected by default, taints whole trajectory.
    unrec = [
        _rec("q1", "manager", "1. Search"),
        _rec(
            "q1",
            "browser",
            "could not fetch",
            middle=[_call("fetch_page"), _tool("[fetch_failed: 403 Forbidden]")],
        ),
        _rec("q1", "synthesizer", "Because.\nFINAL ANSWER: Paris"),
    ]
    # Recovered [fetch_failed:] -> followed by clean search result -> kept!
    recov = [
        _rec("q2", "manager", "1. Search"),
        _rec(
            "q2",
            "browser",
            "found via wiki",
            middle=[
                _call("fetch_page"),
                _tool("[fetch_failed: TimeoutError]"),
                _call("wikipedia_search"),
                _tool('[{"title": "Paris", "url": "u", "snippet": "capital"}]'),
            ],
        ),
        _rec("q2", "synthesizer", "Verified.\nFINAL ANSWER: Paris"),
    ]
    items = {"q1": _item("q1"), "q2": _item("q2")}
    res = await filter_records([*unrec, *recov], items, cfg=_cfg(tmp_path))
    assert {r.question_id for r in res.records} == {"q2"}
    assert res.stats.trajectory_rejects == {"tainted_trajectory": 1}
    assert res.stats.record_rejects == {"fetch_failed": 1}
    assert res.stats.recovered_fetch_failed == 1

    # Reject-all drops even recovered [fetch_failed:] trajectories.
    strict = await filter_records(
        recov, {"q2": _item("q2")}, cfg=_cfg(tmp_path, fetch_failed_policy="reject_all")
    )
    assert strict.records == []
    assert strict.stats.trajectory_rejects == {"tainted_trajectory": 1}


async def test_removed_invalid_calls_and_rejected_synthesizer(tmp_path: Path) -> None:
    surg = _trajectory("q1", n_browsers=1)
    surg[1] = surg[1].model_copy(
        update={"metadata": {"sample_index": 0, "removed_invalid_calls": 2}}
    )
    # Strict default rejects any record with mid-history surgery + taints trajectory.
    res_strict = await filter_records(surg, {"q1": _item("q1")}, cfg=_cfg(tmp_path))
    assert res_strict.records == []
    assert res_strict.stats.record_rejects == {"removed_invalid_calls": 1}
    assert res_strict.stats.trajectory_rejects == {"tainted_trajectory": 1}

    # Permissive (None) allows salvaged gpt-oss surgery traces.
    res_allow = await filter_records(
        surg,
        {"q1": _item("q1")},
        cfg=_cfg(tmp_path, max_removed_invalid_calls=None),
    )
    assert len(res_allow.records) == 3

    # Rejected synthesizer (e.g. over token budget) taints the whole trajectory.
    overlong_synth = _trajectory("q2", n_browsers=1)
    overlong_synth[-1] = overlong_synth[-1].model_copy(update={"n_tokens": 30000})
    res_synth = await filter_records(
        overlong_synth, {"q2": _item("q2")}, cfg=_cfg(tmp_path, max_tokens=24000)
    )
    assert res_synth.records == []
    assert res_synth.stats.trajectory_rejects == {"tainted_trajectory": 1}


def test_long_verdict_needs_all_three_lines() -> None:
    good = "1. ...\ncomplete: yes\n**sourced:** yes\nrefusal: no"
    assert parse_long_verdict(good) is True
    assert parse_long_verdict(good.replace("complete: yes", "complete: no")) is False
    assert parse_long_verdict("complete: no\n" + good) is True  # last one counts
    assert parse_long_verdict("complete: yes\nsourced: yes") is None
    partial = "complete: no\nsourced: no\nrefusal: no\ncut_off: no"
    assert parse_long_verdict(partial) is False
    assert parse_long_verdict(partial, "lenient") is True
    cut = partial.replace("cut_off: no", "cut_off: yes")
    assert parse_long_verdict(cut, "lenient") is False
    assert parse_long_verdict(good, "lenient") is None  # no cut_off line
    text = long_judge_prompt(question="Q {x}?", response="A {y}")
    assert "Q {x}?" in text and "A {y}" in text


async def test_judge_long_policy_needs_a_url(tmp_path: Path) -> None:
    records = _trajectory("l1", "See https://a.org/x") + _trajectory("l2", "No link")
    items = {"l1": _item("l1", None), "l2": _item("l2", None)}
    cfg = _cfg(tmp_path, ungraded_policy="judge_long", long_score_threshold=0.999)
    result = await filter_records(
        records, items, cfg=cfg, judge=FakeJudge({}, correct=True)
    )
    assert {r.question_id for r in result.records} == {"l1"}
    assert result.stats.trajectory_rejects == {"uncited_answer": 1}


@pytest.mark.parametrize(
    ("replies", "expected", "calls"),
    [("yy", True, 2), ("nyn", False, 3), ("?yny", True, 4)],
)
async def test_judge_takes_the_majority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replies: str,
    expected: bool,
    calls: int,
) -> None:
    monkeypatch.setenv("JUDGE_KEY", "k")
    judge = MasDeeprJudge(
        _cfg(
            tmp_path,
            judge_votes=3,
            judge_model="m",
            judge_base_url="http://j/v1",
            judge_self_hosted=False,
            judge_api_key_env="JUDGE_KEY",
        )
    )
    queue = list(replies)
    words = {"y": "correct: yes", "n": "correct: no", "?": "no verdict"}

    async def run(prompt: str, *, question_id: str) -> str:
        return words[queue.pop(0)]

    monkeypatch.setattr(judge._client, "_run", run)
    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    verdict = await judge.grade_short(
        question="q", gold="g", response="r", question_id="q1"
    )
    assert verdict is expected
    assert len(replies) - len(queue) == calls


def test_unsupported_number_rejected() -> None:
    def reasons(final: str, shown: str) -> list[str]:
        record = _rec("q", "browser", final, middle=[_call(), _tool(shown)])
        return record_reject_reasons(record, require_grounded_numbers=True)

    page = '[{"snippet": "Sam Newfield (December 6, 1899 \\u2013 1964), 8,491,079"}]'
    assert reasons("Born December 6, 1899; 8491079 people. https://u", page) == []
    assert "unsupported_number" in reasons("Born December 6, 1889.", page)
    assert reasons("He made 1 film.", page) == []  # single digits are not checked
    doi = '[{"url": "https://doi.org/10.1177/17418305261455152"}]'
    assert reasons("Pilot study (DOI: 10.1177/17418305261455152).", doi) == []


@pytest.mark.asyncio
async def test_short_answer_must_be_in_tool_results(tmp_path: Path) -> None:
    def traj(qid: str, answer: str, shown: str) -> list[SFTRecord]:
        records = _trajectory(qid, answer)
        browser = _rec(qid, "browser", "finding", middle=[_call(), _tool(shown)])
        return [records[0], browser, records[-1]]

    hit = '[{"snippet": "Zhou Enlai&#039;s wife, Deng Yingchao, born in Nanning"}]'
    records = [
        *traj("exact", "Deng Yingchao", hit),
        *traj("words", "Yingchao Deng", hit),
        *traj("memory", "Zhuo Lin", hit),
    ]
    items = {
        q: _item(q, a)
        for q, a in [
            ("exact", "Deng Yingchao"),
            ("words", "Yingchao Deng"),
            ("memory", "Zhuo Lin"),
        ]
    }
    cfg = _cfg(tmp_path, require_grounded_answer=True)
    judge = FakeJudge({})
    judge.grounded = False
    result = await filter_records(records, items, cfg=cfg, judge=judge)
    verdicts = {v.question_id: v for v in result.verdicts}
    assert verdicts["exact"].kept and verdicts["exact"].grounding == "exact"
    assert verdicts["words"].kept and verdicts["words"].grounding == "words"
    assert verdicts["memory"].reason == "ungrounded_answer"
    assert judge.grounded_calls >= 1
    assert result.stats.answer_grounding == {"exact": 1, "words": 1}

    judge.grounded = True  # the judge finds it ("American" -> "United States")
    result = await filter_records(records, items, cfg=cfg, judge=judge)
    assert {v.question_id: v.grounding for v in result.verdicts}["memory"] == "judge"


# -- resume cache + grading-error guard --------------------------------------


class _DictCache:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, object]] = {}

    def get(self, key: str) -> dict[str, object] | None:
        return self.rows.get(key)

    def put(self, key: str, entry: object) -> None:
        assert isinstance(entry, dict)
        self.rows[key] = dict(entry)


def _long_case() -> tuple[list[SFTRecord], dict[str, PromptItem]]:
    rubrics = [RubricItem(criterion="covers X", weight=1.0)]
    records = _trajectory("l1", "a", source="dr_tulu_sft") + _trajectory(
        "l2", "b", source="dr_tulu_sft"
    )
    items = {
        q: _item(q, None, rubrics=rubrics, source="dr_tulu_sft") for q in ("l1", "l2")
    }
    return records, items


async def test_cache_resumes_without_asking_the_judge(tmp_path: Path) -> None:
    records, items = _long_case()
    cache = _DictCache()
    cfg = _cfg(tmp_path)
    first = await filter_records(
        records,
        items,
        cfg=cfg,
        judge=FakeJudge({"l1": [0.9], "l2": [0.2]}),
        cache=cache,
    )
    assert len(cache.rows) == 2 and first.stats.cache_hits == 0
    judge = FakeJudge({})  # any judge call would raise -> grading_error
    second = await filter_records(records, items, cfg=cfg, judge=judge, cache=cache)
    assert judge.rubric_calls == [] and second.stats.cache_hits == 2
    assert second.stats.grading_errors == 0
    assert [r.record_id for r in second.records] == [r.record_id for r in first.records]
    assert second.stats.score_methods == first.stats.score_methods


async def test_cache_misses_when_scoring_rules_change(tmp_path: Path) -> None:
    records, items = _long_case()
    cache = _DictCache()
    judge = FakeJudge({"l1": [0.9, 0.9], "l2": [0.2, 0.2]})
    await filter_records(records, items, cfg=_cfg(tmp_path), judge=judge, cache=cache)
    changed = _cfg(tmp_path, judge_model="other-judge")
    result = await filter_records(records, items, cfg=changed, judge=judge, cache=cache)
    assert result.stats.cache_hits == 0 and len(judge.rubric_calls) == 4


async def test_grading_errors_are_not_cached(tmp_path: Path) -> None:
    records, items = _long_case()
    cache = _DictCache()
    judge = FakeJudge({"l1": [], "l2": [1.0]})  # l1 -> IndexError
    result = await filter_records(
        records, items, cfg=_cfg(tmp_path), judge=judge, cache=cache
    )
    assert result.stats.grading_errors == 1 and len(cache.rows) == 1
    retry = await filter_records(
        records,
        items,
        cfg=_cfg(tmp_path),
        judge=FakeJudge({"l1": [0.8]}),
        cache=cache,
    )
    assert retry.stats.cache_hits == 1 and retry.stats.grading_errors == 0
    assert {r.question_id for r in retry.records} == {"l1", "l2"}


def test_file_cache_survives_a_torn_last_line(tmp_path: Path) -> None:
    path = tmp_path / "kept.cache.jsonl"
    cache = FileScoreCache(path)
    cache.put("a", {"score": 1.0, "method": "rubrics", "notes": []})
    cache.close()
    with path.open("a") as handle:
        handle.write('{"key": "b", "sco')  # killed mid-write
    reloaded = FileScoreCache(path)
    assert len(reloaded) == 1 and reloaded.get("b") is None
    reloaded.put("c", {"reason": "uncited_answer", "notes": []})
    reloaded.close()
    again = FileScoreCache(path)
    assert {k for k in ("a", "b", "c") if again.get(k)} == {"a", "c"}


def _write_run(tmp_path: Path, n_questions: int) -> FilterConfig:
    shard_dir = tmp_path / "records"
    shard_dir.mkdir()
    rubrics = [RubricItem(criterion="c", weight=1.0)]
    qids = [f"l{i}" for i in range(n_questions)]
    (shard_dir / "records-00000.jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for q in qids for r in _trajectory(q))
    )
    (tmp_path / "prompts.jsonl").write_text(
        "".join(_item(q, None, rubrics=rubrics).model_dump_json() + "\n" for q in qids)
    )
    return _cfg(tmp_path)


async def test_dead_judge_writes_nothing_and_rerun_resumes(tmp_path: Path) -> None:
    cfg = _write_run(tmp_path, 8)
    with pytest.raises(TooManyGradingErrorsError):
        await run_filter(cfg, judge=FakeJudge({}))  # every call fails
    assert not cfg.out.exists() and not cfg.stats_path().exists()

    half = FakeJudge({f"l{i}": [1.0] for i in range(4)})  # 4 still fail: <= 5
    stats = await run_filter(cfg, judge=half)
    assert stats.grading_errors == 4 and stats.kept_questions == 4
    assert cfg.stats_path().exists() and cfg.cache_path().exists()

    rest = FakeJudge({f"l{i}": [1.0] for i in range(4, 8)})
    stats = await run_filter(cfg, judge=rest)
    assert stats.cache_hits == 4 and stats.grading_errors == 0
    assert stats.kept_questions == 8 and len(rest.rubric_calls) == 4


async def test_stats_carry_the_records_fingerprint(tmp_path: Path) -> None:
    cfg = _write_run(tmp_path, 2)
    stats = await run_filter(cfg, judge=FakeJudge({"l0": [1.0], "l1": [1.0]}))
    on_disk = json.loads(cfg.stats_path().read_text())
    want = records_fingerprint(shard_files(tmp_path / "records"))
    assert stats.records_fingerprint == on_disk["records_fingerprint"] == want
    assert on_disk["out_bytes"] == cfg.out.stat().st_size
    assert on_disk["out_sha256"] == file_sha256(cfg.out)


async def test_step_drop_keeps_clean_rows(tmp_path: Path) -> None:
    """step_drop: a Browser row stating a number its evidence lacks is dropped
    alone; a Synthesizer / Manager repeating that number goes too; a question
    keeps its rows while >= 1 clean Browser row is left."""
    evidence = '[{"title": "t", "url": "u", "snippet": "born 1899"}]'
    flagged = _rec(
        "q1", "browser", "born 1889", middle=[_call(), _tool(evidence)], index=0
    )
    clean = _rec(
        "q1", "browser", "born 1899", middle=[_call(), _tool(evidence)], index=1
    )
    manager = _rec("q1", "manager", "1. when born?")
    repeat = _rec("q1", "synthesizer", "Born 1889.\nFINAL ANSWER: Paris")
    q2 = [
        r.model_copy(
            update={"question_id": "q2", "record_id": r.record_id.replace("q1", "q2")}
        )
        for r in (manager, flagged, clean)
    ]
    q2.append(_rec("q2", "synthesizer", "Born 1899.\nFINAL ANSWER: Paris"))
    q3 = [
        _rec("q3", "manager", "1. born 1889?"),
        _rec("q3", "browser", "born 1889", middle=[_call(), _tool(evidence)]),
        _rec("q3", "synthesizer", "FINAL ANSWER: Paris"),
    ]
    items = {q: _item(q) for q in ("q1", "q2", "q3")}
    cfg = _cfg(tmp_path, require_grounded_numbers=True, step_drop=True)
    res = await filter_records(
        [manager, flagged, clean, repeat, *q2, *q3], items, cfg=cfg
    )
    kept = {
        (r.question_id, r.role, r.record_id.rsplit(":", 1)[-1]) for r in res.records
    }
    assert kept == {
        ("q1", "manager", "0"),
        ("q1", "browser", "1"),
        ("q2", "manager", "0"),
        ("q2", "browser", "1"),
        ("q2", "synthesizer", "0"),
    }
    s = res.stats
    assert s.filter_policy == "step_drop"
    assert s.kept_questions == 2 and s.kept_with_answer == 1
    assert s.kept_by_kind == {"short_form": 2}
    assert s.kept_with_answer_by_kind == {"short_form": 1}
    assert s.input_by_kind == {"short_form": 3}
    assert s.trajectory_rejects == {"no_clean_browser": 1}
    assert s.step_drops == {
        "browser:own": 3,
        "synthesizer:repeats_flagged": 1,
        "manager:repeats_flagged": 1,
    }
    verdicts = {v.question_id: v for v in res.verdicts}
    assert verdicts["q1"].kept and verdicts["q1"].reason is None
    assert verdicts["q3"].reason == "no_clean_browser"
    # The old policy rejects all three questions.
    old = await filter_records(
        [manager, flagged, clean, repeat, *q2, *q3],
        items,
        cfg=_cfg(tmp_path, require_grounded_numbers=True),
    )
    assert old.records == [] and old.stats.filter_policy == "trajectory"


def _number_case(answer: str) -> tuple[list[SFTRecord], dict[str, PromptItem]]:
    shown = '[{"title": "t", "url": "https://a.org/x", "snippet": "77.22 of 1,200"}]'
    records = [
        _rec("l1", "manager", "1. how many?"),
        _rec("l1", "browser", "77.22 https://a.org/x", middle=[_call(), _tool(shown)]),
        _rec("l1", "synthesizer", answer),
    ]
    today = records[2].messages[0]  # numbers of the system prompt are shown
    today.content = "Current date: 2026-12-28"
    return records, {"l1": _item("l1", None)}


def test_unsupported_answer_numbers() -> None:
    evidence = "in 2019, 1,200 people (77.22%), https://doi.org/10.1177/174183"
    answer = (
        "## 12. Result\n10. In 2019, 1200 people [1, 2, 3], [45], [Source 11] "
        "(10.1177/174183)\n"
        "see https://b.org/9999 for 68% of teams and again 68%, DOI 10.1016/99.123456"
    )
    found = unsupported_answer_numbers(answer, evidence)
    assert set(found) == {"68", "10.1016", "99.123456"}
    assert "68% of teams" in found["68"]


@pytest.mark.parametrize(
    ("answer", "ok", "check", "roles", "calls"),
    [
        ("77.22 of 1200 on 2026-12-28, https://a.org/x", False, "shown", 3, 0),
        ("a 22.78 gap, https://a.org/x", True, "judge", 3, 1),
        ("68% of teams, https://a.org/x", False, "made_up", 2, 1),
        ("68% https://a.org/x", UnparseableVerdictError("?"), "unclear", 2, 1),
    ],
)
async def test_made_up_number_drops_only_the_answer(
    tmp_path: Path,
    answer: str,
    ok: bool | Exception,
    check: str,
    roles: int,
    calls: int,
) -> None:
    records, items = _number_case(answer)
    judge = FakeJudge({}, correct=True)
    judge.numbers_ok = ok
    cfg = _cfg(
        tmp_path,
        ungraded_policy="judge_long",
        step_drop=True,
        check_answer_numbers=True,
    )
    res = await filter_records(records, items, cfg=cfg, judge=judge)
    assert len(res.records) == roles and len(judge.number_calls) == calls
    assert res.stats.answer_numbers == {check: 1}
    assert res.stats.grading_errors == 0 and res.stats.kept_questions == 1
    assert res.stats.kept_with_answer == (roles == 3)
    assert res.verdicts[0].numbers == check
    if calls:
        claims, evidence = judge.number_calls[0]
        assert "68" in claims or "22.78" in claims
        assert "77.22 of 1,200" in evidence  # tool results are shown to the judge
    off = await filter_records(
        records,
        items,
        cfg=cfg.model_copy(update={"check_answer_numbers": False}),
        judge=judge,
    )
    assert len(off.records) == 3 and off.stats.answer_numbers == {}


async def test_number_check_reuses_old_scores_and_its_own_cache(tmp_path: Path) -> None:
    """A score cache written before the check existed stays valid: only the
    number check asks the judge, and its verdict is cached too. A judge outage
    is a grading error and is not cached."""
    records, items = _number_case("68% of teams, https://a.org/x")
    cache = _DictCache()
    old = _cfg(tmp_path, ungraded_policy="judge_long", step_drop=True)
    new = old.model_copy(update={"check_answer_numbers": True})
    assert scoring_fingerprint(old) == scoring_fingerprint(new)
    await filter_records(
        records, items, cfg=old, judge=FakeJudge({}, correct=True), cache=cache
    )
    down = FakeJudge({}, correct=False)  # a new grade_long call would reject l1
    down.numbers_ok = ConnectionError("down")
    res = await filter_records(records, items, cfg=new, judge=down, cache=cache)
    assert res.stats.grading_errors == 1 and len(cache.rows) == 1
    judge = FakeJudge({}, correct=False)
    judge.numbers_ok = False
    for calls in (1, 1):  # the second run finds both verdicts in the cache
        res = await filter_records(records, items, cfg=new, judge=judge, cache=cache)
        assert len(judge.number_calls) == calls and len(cache.rows) == 2
        assert res.stats.answer_numbers == {"made_up": 1}
        assert {r.role for r in res.records} == {"manager", "browser"}


async def test_numbers_judge_prompt_and_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JUDGE_KEY", "k")
    judge = MasDeeprJudge(
        _cfg(
            tmp_path,
            judge_votes=3,
            judge_model="m",
            judge_base_url="http://j/v1",
            judge_self_hosted=False,
            judge_api_key_env="JUDGE_KEY",
        )
    )
    prompts: list[str] = []

    async def run(prompt: str, *, question_id: str) -> str:
        prompts.append(prompt)
        return "68%: made up\n**supported: no**"

    monkeypatch.setattr(judge._client, "_run", run)
    fine = await judge.grade_numbers(
        question="q {x}",
        claims='- 68: "68% of {teams}"',
        evidence="e",
        question_id="l1",
    )
    assert fine is False and len(prompts) == 2
    assert "68% of {teams}" in prompts[0] and "q {x}" in prompts[0]


def test_score_cache_seeds_are_read_only(tmp_path: Path) -> None:
    seed = tmp_path / "seed.cache.jsonl"
    seed.write_text('{"key": "a", "v": 1}\n{"key": "b", "v": 1}\n{torn')
    own = tmp_path / "own.cache.jsonl"
    own.write_text('{"key": "b", "v": 2}\n')
    cache = FileScoreCache(own, [seed, tmp_path / "missing.jsonl"])
    assert cache.seeded == 2 and len(cache) == 2
    assert cache.get("a") == {"key": "a", "v": 1}
    assert cache.get("b") == {"key": "b", "v": 2}  # own file wins
    cache.put("c", {"v": 3})
    cache.close()
    assert "c" not in seed.read_text() and '"c"' in own.read_text()
