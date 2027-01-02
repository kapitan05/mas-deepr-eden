"""Tests for Milestone 3: RL prompts, evolving rubrics, rollout adapter & resilience."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest

from mas_deepr_eden.data.decontam import build_index
from mas_deepr_eden.grpo.bridge import (
    TokenBridgeTransport,
    collect_rollout_trace,
)
from mas_deepr_eden.grpo.prompts import (
    build_rl_pools,
    parse_drtulu_rl_row,
)
from mas_deepr_eden.grpo.rewards import (
    BATCH_RUBRIC_SCORING_PROMPT,
    INSTANCE_WISE_RUBRIC_GENERATION_PROMPT,
    NEGATIVE_RUBRIC_SCORING_PROMPT,
    RUBRIC_SCORING_PROMPT,
    JudgeCache,
    JudgeConfig,
    JudgeTelemetry,
    PhasedRewardEngine,
    ReasoningEffort,
    RewardConfig,
    RolloutInfo,
    RubricBuffer,
    RubricSpec,
    build_chat_completion_kwargs,
    combine_persistent_and_evolving,
    compute_deterministic_gates,
    extract_json_object,
    is_reasoning_model,
    pooled_rubric_score,
    pricing_for_model,
)
from mas_deepr_eden.grpo.rollout_adapter import (
    GrpoHealthGuard,
    RoleSequence,
    RolloutResult,
    ScoredGroup,
    StepDiagnostics,
    aggregate_step_metrics,
    build_training_examples,
)
from mas_deepr_eden.queue.board import parse_task
from mas_deepr_eden.queue.schema import TaskSpec
from mas_deepr_eden.sft.schema import PromptItem, RubricItem

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Disjoint RL Prompt Pool (grpo/prompts.py)
# ---------------------------------------------------------------------------


def test_parse_drtulu_rl_row_filters_search_arena_and_parses_rubrics() -> None:
    sa_row = {
        "source": "rl_rag_train_sa_3k_longform_rubrics_adaptive_rubric",
        "messages": [{"role": "user", "content": "Best sushi in Tokyo?"}],
        "ground_truth": json.dumps(
            {"query": "Best sushi in Tokyo?", "rubrics": [{"description": "x"}]}
        ),
    }
    item, reason = parse_drtulu_rl_row(sa_row, 0)
    assert item is None and reason == "subsource:search_arena"

    sqa_row = {
        "source": (
            "rl_rag_train_sqa_1k_clean_search_rubric_longform_rubrics_adaptive_rubric"
        ),
        "messages": [{"role": "user", "content": "How does CRISPR base editing work?"}],
        "ground_truth": json.dumps(
            {
                "query": "How does CRISPR base editing work?",
                "rubrics": [
                    {
                        "description": "Explain cytidine deaminase mechanism.",
                        "title": "Mechanism",
                        "weight": 3,
                    },
                    {
                        "description": "Contrast with double-strand breaks.",
                        "title": "DSB contrast",
                        "weight": 2,
                    },
                ],
            }
        ),
    }
    item2, reason2 = parse_drtulu_rl_row(sqa_row, 42)
    assert reason2 is None and item2 is not None
    assert item2.kind == "long_form"
    assert item2.metadata["drtulu_rl_subsource"] == "scholarqa"
    assert item2.rubrics and len(item2.rubrics) == 2
    assert item2.rubrics[0].weight == 3.0
    assert item2.metadata["rubric_titles"] == ["Mechanism", "DSB contrast"]


def test_build_rl_pools_disjoint_decontaminated_and_balanced() -> None:
    short_cands = [
        PromptItem(
            question_id="musique-2hop__drop",
            source="musique",
            prompt="Two hop question that should drop",
            kind="short_form",
            answer="A",
        ),
        PromptItem(
            question_id="musique-3hop__sft",
            source="musique",
            prompt="Already in SFT pool should be excluded",
            kind="short_form",
            answer="B",
        ),
        PromptItem(
            question_id="musique-3hop__eval",
            source="musique",
            prompt="Exact frames eval question leaked into train",
            kind="short_form",
            answer="C",
        ),
        *[
            PromptItem(
                question_id=f"musique-3hop__ok{i}",
                source="musique",
                prompt=f"What is the capital of region alpha number {i}?",
                kind="short_form",
                answer=f"City{i}",
            )
            for i in range(6)
        ],
        *[
            PromptItem(
                question_id=f"2wiki-ok{i}",
                source="2wiki",
                prompt=f"Who directed film beta number {i}?",
                kind="short_form",
                answer=f"Dir{i}",
            )
            for i in range(6)
        ],
    ]
    long_cands = [
        PromptItem(
            question_id=f"drtulu-rl-scholarqa-{i:05d}",
            source="dr_tulu_rl",
            prompt=f"Synthesize peer-reviewed findings on topic gamma {i}.",
            kind="long_form",
            rubrics=[RubricItem(criterion=f"Explain gamma {i}.", weight=3.0)],
            metadata={"drtulu_rl_subsource": "scholarqa"},
        )
        for i in range(10)
    ]
    eval_idx = build_index({"frames": ["Exact frames eval question leaked into train"]})

    stage1, stage2, report = build_rl_pools(
        short_candidates=short_cands,
        long_candidates=long_cands,
        eval_index=eval_idx,
        exclude_ids={"musique-3hop__sft"},
        n_short=20,
        n_long=20,
        seed=1,
    )
    s1_ids = {x.question_id for x in stage1}
    assert "musique-2hop__drop" not in s1_ids
    assert "musique-3hop__sft" not in s1_ids
    assert "musique-3hop__eval" not in s1_ids
    assert len(stage1) == 12
    assert all(x.kind == "short_form" for x in stage1)

    # Stage 2 must be 50/50 short/long (min(12, 10) * 2 = 20).
    assert report.stage2_short == 10
    assert report.stage2_long == 10
    assert len(stage2) == 20
    # First 10 items should also be balanced (5 short, 5 long) due to interleaving.
    first_half_short = sum(1 for x in stage2[:10] if x.kind == "short_form")
    assert first_half_short == 5
    assert report.dropped_excluded["musique"] == 1
    assert report.dropped_contaminated["musique->frames"] == 1


# ---------------------------------------------------------------------------
# 2. GPT-6 Luna Judge Routing, Cache & DR-Tulu Evolving Rubrics (grpo/rewards.py)
# ---------------------------------------------------------------------------


def test_gpt6_luna_reasoning_kwargs_and_pricing() -> None:
    assert is_reasoning_model("gpt-6-luna") is True
    assert is_reasoning_model("gpt-5-nano") is True
    assert is_reasoning_model("gpt-4.1-nano") is False
    assert is_reasoning_model("gemini-2.5-flash-lite") is False
    assert pricing_for_model("gpt-6-luna") == (0.10, 0.01, 0.50)

    luna_cfg = JudgeConfig(model="gpt-6-luna", reasoning_effort="low")
    kw_luna = build_chat_completion_kwargs(
        luna_cfg, system_prompt="sys", user_prompt="usr"
    )
    assert kw_luna["max_completion_tokens"] == 2048
    assert kw_luna["reasoning_effort"] == "low"
    assert "temperature" not in kw_luna
    assert "max_tokens" not in kw_luna

    nano41_cfg = JudgeConfig(model="gpt-4.1-nano", temperature=0.0)
    kw_41 = build_chat_completion_kwargs(
        nano41_cfg, system_prompt="sys", user_prompt="usr"
    )
    assert kw_41["temperature"] == 0.0
    assert kw_41["max_tokens"] == 2048
    assert "reasoning_effort" not in kw_41
    assert "max_completion_tokens" not in kw_41


def test_extract_json_object_and_judge_cache(tmp_path: Path) -> None:
    tricky = 'Here is [note] my verdict:\n```json\n{"score": 2, "note": "{ok}"}\n```'
    parsed = extract_json_object(tricky)
    assert parsed == {"score": 2, "note": "{ok}"}
    assert extract_json_object("no json here") is None

    db = tmp_path / "judge.sqlite"
    c1 = JudgeCache(db)
    k = JudgeCache.make_key("gpt-6-luna", "low", "sys", "usr")
    assert c1.get(k) is None
    c1.put(k, '{"score": 2}')
    c1.close()

    c2 = JudgeCache(db)
    assert c2.get(k) == '{"score": 2}'
    c2.close()


def test_rubric_buffer_drtulu_filter_after_scoring_and_persistence(
    tmp_path: Path,
) -> None:
    item = PromptItem(
        question_id="q-long-1",
        source="dr_tulu_rl",
        prompt="Explain superconductivity.",
        kind="long_form",
        rubrics=[RubricItem(criterion="Explain Cooper pairs.", weight=3.0)],
        metadata={"rubric_titles": ["Cooper Pairs"]},
    )
    buf = RubricBuffer(max_active_rubrics=2)
    buf.ensure_query(item)
    assert buf.existing_rubrics_json(item.question_id) == "[]"
    p, n = buf.add_evolving(
        item.question_id,
        positive=[
            {"description": "Crit A", "title": "A"},
            {"description": "Crit B", "title": "B"},
            {"description": "Crit D", "title": "D"},
        ],
        negative=[{"description": "Crit C", "title": "C"}],
        step=1,
    )
    assert (p, n) == (3, 1)
    state = buf.entries[item.question_id]
    # DR-Tulu: no cap when adding, all four are scored this step
    assert [r.description for r in state.active] == [
        "Crit A",
        "Crit B",
        "Crit D",
        "Crit C",
    ]
    # duplicates (same normalized text) are not added again
    assert buf.add_evolving(
        item.question_id, positive=[{"description": "crit  a"}], negative=[], step=2
    ) == (0, 0)
    # scores per rollout over [A, B, D, C]: B constant -> inactive; std A 0.5,
    # D 0.25, C 0.5 -> cap 2 keeps A and C (highest std), D capped
    kept_idx, zero, capped = buf.filter_after_scoring(
        item.question_id,
        list(state.active),
        [[1.0, 1.0, 0.5, 0.0], [0.0, 1.0, 0.0, 1.0]],
    )
    assert kept_idx == [0, 2, 3] and zero == 1 and capped == 1
    assert [r.description for r in state.active] == ["Crit A", "Crit C"]
    assert sorted(r.description for r in state.inactive) == ["Crit B", "Crit D"]
    js = json.loads(buf.existing_rubrics_json(item.question_id))
    assert js == [
        {"description": "Crit A", "weight": 1.0, "title": "A"},
        {"description": "Crit C", "weight": -1.0, "title": "C"},
    ]

    p_file = tmp_path / "rubric_buffer.json"
    buf.save(p_file)
    reloaded = RubricBuffer.load(p_file)
    assert len(reloaded.entries[item.question_id].persistent) == 1
    assert [r.description for r in reloaded.entries[item.question_id].active] == [
        "Crit A",
        "Crit C",
    ]
    assert len(reloaded.entries[item.question_id].inactive) == 2


def test_pooled_rubric_score_matches_drtulu_formula() -> None:
    r = [
        RubricSpec(description="p1", weight=3.0),
        RubricSpec(description="p2", weight=3.0),
        RubricSpec(description="e+", weight=1.0),
        RubricSpec(description="e-", weight=-1.0),
    ]
    # (3*1 + 3*0.5 + 1*1 - 1*1) / (3 + 3 + 1) = 4.5 / 7
    assert pooled_rubric_score(r, [1.0, 0.5, 1.0, 1.0]) == pytest.approx(4.5 / 7)
    # only a negative rubric: denominator max(0, 1) = 1 -> -1
    assert pooled_rubric_score(r[3:], [1.0]) == -1.0
    assert pooled_rubric_score([], []) == 0.0


class _FakeJudge:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.telemetry = JudgeTelemetry()
        self.calls: list[tuple[str, str]] = []

    async def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> str:
        self.calls.append((system_prompt, user_prompt))
        self.telemetry.calls += 1
        return self._responses.pop(0) if self._responses else "{}"


async def test_phased_reward_engine_stage1_short_and_gates() -> None:
    item = PromptItem(
        question_id="q-s1",
        source="musique",
        prompt="Who founded DeepMind?",
        kind="short_form",
        answer="Demis Hassabis",
        answer_aliases=["Hassabis"],
    )
    engine = PhasedRewardEngine(RewardConfig(stage="stage1"))
    rollouts = [
        RolloutInfo(
            final_answer=(
                "Source: https://en.wikipedia.org/wiki/DeepMind\n"
                "FINAL ANSWER: Demis Hassabis"
            ),
            shown_urls={"en.wikipedia.org/wiki/deepmind"},
        ),
        RolloutInfo(
            final_answer="Demis Hassabis",  # missing FINAL ANSWER: marker (-0.25)
            shown_urls=set(),
        ),
        RolloutInfo(
            final_answer=(
                "Source: https://fake.example.com/nope\nFINAL ANSWER: Demis Hassabis"
            ),
            shown_urls=set(),  # unseen URL (-0.25) + invalid tool (-0.15)
            invalid_tool_calls=1,
        ),
        RolloutInfo(final_answer="FINAL ANSWER: Wrong Person"),
    ]
    res = await engine.score_group(item, rollouts, step=1)
    assert res.rewards[0] == 1.0
    assert res.rewards[1] == 0.75
    assert res.rewards[2] == pytest.approx(0.60, abs=1e-4)
    assert res.rewards[3] == 0.0
    assert res.zero_std is False
    assert res.metrics["reward/short_em"] == 0.75


async def test_phased_reward_engine_stage2_drtulu_evolving_rubrics_and_grounding() -> (
    None
):
    item = PromptItem(
        question_id="q-l1",
        source="dr_tulu_rl",
        prompt="Compare laser curing methods in FFF and DIW.",
        kind="long_form",
        rubrics=[RubricItem(criterion="Contrast FFF and DIW mechanisms.", weight=3.0)],
    )
    # 1 evolving-rubric generation call + 2 batched scoring calls.
    # Criteria: 0=persistent, 1=evolving pos, 2=evolving neg (zero-var -> pruned).
    fake = _FakeJudge(
        [
            json.dumps(
                {
                    "question": item.prompt,
                    "positive_rubrics": [
                        {
                            "description": "Quantifies thermal weld strength gain.",
                            "title": "Quantitative Gain",
                        }
                    ],
                    "negative_rubrics": [
                        {
                            "description": "Confuses SLS with DIW.",
                            "title": "Process Confusion",
                        }
                    ],
                }
            ),
            # Rollout 0: pers=1.0, evol pos=1.0, neg flaw absent=0.0
            json.dumps(
                {
                    "scores": [
                        {"index": 0, "score": 2},
                        {"index": 1, "score": 2},
                        {"index": 2, "score": 0},
                    ]
                }
            ),
            # Rollout 1: pers=1.0, evol pos=0.0, neg flaw absent=0.0
            # AND cites a hallucinated URL -> 0.5x multiplier + -0.25 penalty!
            json.dumps(
                {
                    "scores": [
                        {"index": 0, "score": 2},
                        {"index": 1, "score": 0},
                        {"index": 2, "score": 0},
                    ]
                }
            ),
        ]
    )
    engine = PhasedRewardEngine(
        RewardConfig(
            stage="stage2",
            evolving_rubrics=True,
            evolving_weight=0.5,
            rubric_combine="split",
        ),
        judge=fake,
    )
    rollouts = [
        RolloutInfo(
            final_answer="Detailed FFF vs DIW synthesis (https://doi.org/10.1000/a).",
            shown_urls={"doi.org/10.1000/a"},
        ),
        RolloutInfo(
            final_answer="Vague summary (https://hallucinated.org/fake).",
            shown_urls={"doi.org/10.1000/a"},
        ),
    ]
    res = await engine.score_group(item, rollouts, step=1)
    assert res.new_pos_rubrics == 1
    assert res.new_neg_rubrics == 1
    # Zero-variance negative rubric (0, 0) was pruned!
    assert res.pruned_rubrics == 1
    # Rollout 0: 0.5*1.0 + 0.5*1.0 = 1.0 (no FINAL ANSWER penalty on long_form).
    assert res.rewards[0] == 1.0
    # Rollout 1: 0.5*1.0 + 0.5*0.0 = 0.5 -> *0.5 grounding = 0.25 - 0.25 = 0.0.
    assert res.rewards[1] == 0.0
    assert res.advantages[0] > 0 and res.advantages[1] < 0
    assert combine_persistent_and_evolving(
        persistent_score=0.8,
        evolving_score=0.2,
        has_persistent=True,
        has_evolving=True,
        evolving_weight=0.5,
    ) == pytest.approx(0.5)
    # Long-form never penalizes missing FINAL ANSWER:.
    g_long = compute_deterministic_gates(rollouts[0], answer_kind="long_form")
    assert g_long.missing_final_penalty == 0.0


def _long_item() -> PromptItem:
    return PromptItem(
        question_id="q-l1",
        source="dr_tulu_rl",
        prompt="Compare laser curing methods in FFF and DIW.",
        kind="long_form",
        rubrics=[RubricItem(criterion="Contrast FFF and DIW mechanisms.", weight=3.0)],
    )


async def test_stage2_drtulu_pooled_generation_format_and_polarity_tags() -> None:
    item = _long_item()
    gen = {
        "question": item.prompt,
        "positive_rubrics": [
            {"description": "Quantifies thermal weld strength gain.", "title": "Q"}
        ],
        "negative_rubrics": [
            {"description": "Confuses SLS with DIW.", "title": "Confusion"}
        ],
    }

    def batch(*s: int) -> str:
        return json.dumps(
            {"scores": [{"index": i, "score": v} for i, v in enumerate(s)]}
        )

    fake = _FakeJudge(
        ["```json\n" + json.dumps(gen) + "\n```", batch(2, 2, 0), batch(2, 0, 0)]
    )
    engine = PhasedRewardEngine(RewardConfig(stage="stage2"), judge=fake)
    assert engine.config.rubric_combine == "pooled" and engine.config.batch_rubrics
    rollouts = [
        RolloutInfo(
            final_answer="Detailed FFF vs DIW synthesis (https://doi.org/10.1000/a).",
            shown_urls={"doi.org/10.1000/a"},
        ),
        RolloutInfo(
            final_answer="Vague summary (https://hallucinated.org/fake).",
            shown_urls={"doi.org/10.1000/a"},
        ),
    ]
    res = await engine.score_group(item, rollouts, step=1)
    # DR-Tulu generation call: no system prompt, verbatim prompt + suffix
    g_sys, g_user = fake.calls[0]
    assert g_sys == ""
    assert g_user.startswith(INSTANCE_WISE_RUBRIC_GENERATION_PROMPT)
    assert g_user[len(INSTANCE_WISE_RUBRIC_GENERATION_PROMPT) :] == (
        f"Question: {item.prompt}\n\nResponses:\n"
        f"Response 1:\n{rollouts[0].final_answer}\n\n"
        f"Response 2:\n{rollouts[1].final_answer}\n\n"
        "\n\nExisting Rubrics:\n[]"
    )
    # batched scoring: polarity tags, persistent first
    s_sys, s_user = fake.calls[1]
    assert s_sys == BATCH_RUBRIC_SCORING_PROMPT
    assert "0. [desired] Contrast FFF and DIW mechanisms." in s_user
    assert "1. [desired] Quantifies thermal weld strength gain." in s_user
    assert "2. [pitfall] Confuses SLS with DIW." in s_user
    assert (res.new_pos_rubrics, res.new_neg_rubrics, res.pruned_rubrics) == (1, 1, 1)
    # pooled: rollout 0 = (3*1 + 1*1 - 1*0) / (3 + 1) = 1.0
    assert res.rewards[0] == 1.0
    # rollout 1 = 3/4 = 0.75 -> unseen URL: *0.5 - 0.25 = 0.125
    assert res.rewards[1] == pytest.approx(0.125)
    assert res.metrics["rubrics/scored"] == 3.0
    # zero-std pitfall went inactive; positive stays active for the next step
    st = engine.buffer.entries[item.question_id]
    assert [r.description for r in st.active] == [
        "Quantifies thermal weld strength gain."
    ]
    assert [r.weight for r in st.inactive] == [-1.0]


async def test_stage2_per_criterion_uses_pitfall_prompt_for_negative_rubrics() -> None:
    item = _long_item()
    fake = _FakeJudge(['{"score": 2}'] * 8)
    engine = PhasedRewardEngine(
        RewardConfig(stage="stage2", evolving_rubrics=False, batch_rubrics=False),
        judge=fake,
    )
    engine.buffer.ensure_query(item)
    engine.buffer.add_evolving(
        item.question_id,
        positive=[],
        negative=[{"description": "Makes fabricated claims.", "title": "Fab"}],
        step=0,
    )
    rollouts = [
        RolloutInfo(final_answer="Answer one."),
        RolloutInfo(final_answer="Two."),
    ]
    res = await engine.score_group(item, rollouts, step=1)
    sys_prompts = [s for s, _ in fake.calls]
    assert sys_prompts.count(RUBRIC_SCORING_PROMPT) == 2  # persistent (+3)
    assert sys_prompts.count(NEGATIVE_RUBRIC_SCORING_PROMPT) == 2  # pitfall (-1)
    # (3*1 - 1*1) / 3
    assert res.rewards == [pytest.approx(2 / 3, abs=1e-4)] * 2
    off = PhasedRewardEngine(
        RewardConfig(
            stage="stage2",
            evolving_rubrics=False,
            batch_rubrics=False,
            pitfall_prompt=False,
        ),
        judge=_FakeJudge(['{"score": 2}'] * 8),
    )
    off.buffer = engine.buffer
    await off.score_group(item, rollouts, step=2)
    assert {s for s, _ in off.judge.calls} == {RUBRIC_SCORING_PROMPT}  # type: ignore[union-attr]


def test_build_kwargs_omits_empty_system_prompt() -> None:
    cfg = JudgeConfig(model="gemini-3.1-flash-lite")
    kw = build_chat_completion_kwargs(cfg, system_prompt="", user_prompt="u")
    assert kw["messages"] == [{"role": "user", "content": "u"}]
    kw = build_chat_completion_kwargs(cfg, system_prompt="s", user_prompt="u")
    assert [m["role"] for m in kw["messages"]] == ["system", "user"]


# ---------------------------------------------------------------------------
# 3. Token Bridge Trace, Token-Level Loss Weighting & Diagnostics
# ---------------------------------------------------------------------------


@dataclass
class _FakeTurn:
    prompt_ids: list[int]
    output_ids: list[int]
    output_log_probs: list[float]


class _TinyTokenizer:
    eos_token_id: int | None = 99

    def apply_chat_template(
        self, conversation: list[dict[str, Any]], **_: Any
    ) -> list[int]:
        return [1, 2, 3, len(conversation)]

    def decode(self, ids: Any, *, skip_special_tokens: bool = False) -> str:
        return "<think>plan</think>\nSummary with https://en.wikipedia.org/wiki/Test<|im_end|>"


async def test_collect_rollout_trace_captures_shown_urls_and_role_records() -> None:
    async def sampler(prompt_ids: list[int]) -> _FakeTurn:
        return _FakeTurn(
            prompt_ids=prompt_ids, output_ids=[10, 11, 12], output_log_probs=[-0.1] * 3
        )

    transport = TokenBridgeTransport(_TinyTokenizer(), sampler, enable_thinking=True)
    req_body = {
        "model": "policy",
        "messages": [
            {"role": "system", "content": "You are a Web Browser agent."},
            {"role": "user", "content": "Search topic"},
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": '[{"url": "https://en.wikipedia.org/wiki/Test"}]',
            },
        ],
        "tools": [{"type": "function", "function": {"name": "wikipedia_search"}}],
    }
    async with httpx.AsyncClient(transport=transport) as client:
        with collect_rollout_trace() as trace:
            resp = await client.post("http://bridge/v1/chat/completions", json=req_body)
            assert resp.status_code == 200
    assert len(trace.turns) == 1
    assert len(trace.records) == 1
    assert trace.records[0]["role"] == "browser"
    assert trace.records[0]["has_reasoning"] is True
    assert "en.wikipedia.org/wiki/test" in trace.shown_urls


def test_token_level_loss_weighting_and_diagnostics(tmp_path: Path) -> None:
    item = PromptItem(
        question_id="q1",
        source="musique",
        prompt="Q",
        kind="short_form",
        answer="A",
    )
    ro1 = RolloutResult(
        question_id="q1",
        group_id=0,
        answer_kind="short_form",
        final_answer="FINAL ANSWER: A",
        sub_questions=2,
        turns=[],
        role_sequences=[
            RoleSequence(
                role="manager",
                prompt_ids=[1] * 50,
                output_ids=[2] * 40,
                output_log_probs=[-0.1] * 40,
                has_reasoning=True,
                reasoning_chars=120,
            ),
            RoleSequence(
                role="browser",
                prompt_ids=[1] * 200,
                output_ids=[3] * 400,
                output_log_probs=[-0.2] * 400,
                has_reasoning=True,
                reasoning_chars=600,
                tool_calls=3,
            ),
        ],
        rollout_info=RolloutInfo(final_answer="FINAL ANSWER: A", browser_tool_calls=3),
        wall_s=4.2,
    )
    ro2 = RolloutResult(
        question_id="q1",
        group_id=0,
        answer_kind="short_form",
        final_answer="FINAL ANSWER: B",
        sub_questions=1,
        turns=[],
        role_sequences=[
            RoleSequence(
                role="synthesizer",
                prompt_ids=[1] * 100,
                output_ids=[4] * 60,
                output_log_probs=[-0.3] * 60,
            )
        ],
        rollout_info=RolloutInfo(final_answer="FINAL ANSWER: B", browser_tool_calls=0),
        wall_s=2.0,
    )
    from mas_deepr_eden.grpo.rewards import GroupRewardResult

    grp = ScoredGroup(
        item=item,
        group_id=0,
        rollouts=[ro1, ro2],
        reward_result=GroupRewardResult(
            rewards=[1.0, 0.0],
            advantages=[1.0, -1.0],
            zero_std=False,
            all_zero=False,
            metrics={"reward/mean": 0.5, "judge/cost_usd": 0.0012},
        ),
    )

    examples, bstats = build_training_examples([grp])
    assert len(examples) == 3
    assert bstats["batch/total_output_tokens"] == 500.0
    assert sum(ex.token_loss_weight for ex in examples) == pytest.approx(1.0)
    mgr_ex = next(ex for ex in examples if ex.role == "manager")
    brw_ex = next(ex for ex in examples if ex.role == "browser")
    # 400-token Browser turn gets 10x weight of 40-token Manager => equal per-token.
    assert brw_ex.token_loss_weight == pytest.approx(10.0 * mgr_ex.token_loss_weight)

    metrics = aggregate_step_metrics([grp], batch_stats=bstats)
    assert metrics["rollout/browser_tool_calls_mean"] == 1.5
    assert metrics["role/browser/output_tokens_mean"] == 400.0
    assert metrics["role/manager/think_turn_pct"] == 100.0

    diag = StepDiagnostics(tmp_path / "state", guard=GrpoHealthGuard())
    h1 = diag.record_step(1, metrics, train_loss=0.12)
    assert h1.ok is True
    assert (tmp_path / "state" / "status.json").is_file()
    assert (tmp_path / "state" / "progress.tsv").is_file()
    h_nan = diag.record_step(2, metrics, train_loss=float("nan"))
    assert h_nan.ok is False


# ---------------------------------------------------------------------------
# 4. Milestone 3 Task Board Spec & Shell Script Validation
# ---------------------------------------------------------------------------


def test_milestone3_task_manifest_and_scripts() -> None:
    spec_path = ROOT / "configs" / "tasks" / "milestone3" / "prep-rl-pool.json"
    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    spec = TaskSpec.model_validate(raw)
    parse_task(spec.model_dump())
    assert spec.id == "prep-rl-pool"
    assert spec.shape == "CPU"
    assert (ROOT / "jobs/grpo/prep_rl_pool.sh").is_file()

    for rel in (
        "jobs/grpo/grpo_lib.sh",
        "jobs/grpo/prep_rl_pool.sh",
        "jobs/sft/backup_artifacts.sh",
    ):
        res = subprocess.run(
            ["bash", "-n", str(ROOT / rel)], capture_output=True, text=True
        )
        assert res.returncode == 0, f"{rel}: {res.stderr}"
