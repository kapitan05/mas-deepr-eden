import json

from mas_deepr.data import Question  # type: ignore[import-untyped, unused-ignore]

from mas_deepr_eden.data.decontam import build_index
from mas_deepr_eden.data.drtulu_sft import Row
from mas_deepr_eden.data.prompt_pool import (
    DRTULU_V2_SUBSOURCES,
    build_prompt_pool,
    dedupe,
    drtulu_items,
    is_english,
    multihop_items,
    musique_hops,
    recipe_filter,
    rl_holdout_texts,
    source_group,
    summarize,
)
from mas_deepr_eden.sft.schema import PromptItem

LONG_HELDOUT = (
    "How does daily average rainfall impact solar PV power generation and the "
    "performance of a solar PV system in tropical climates over a full year"
)


def _drtulu(
    i: int, question: str, row_type: str = "long_form", source: str = "fake"
) -> Row:
    answer = (
        "<answer>\\boxed{42}</answer>"
        if row_type == "exact_answer"
        else ("<answer>long text</answer>")
    )
    return {
        "id": f"{i:064x}",
        "question": question,
        "source": source,
        "type": row_type,
        "num_tool_calls": 0,
        "conversations": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": question + "\n\nFor the given question, x"},
            {"role": "assistant", "content": answer},
        ],
    }


def _q(qid: str, prompt: str, split: str = "train", **meta: object) -> Question:
    return Question(
        question_id=qid,
        source=qid.split("-")[0],
        split=split,
        prompt=prompt,
        answer="A",
        metadata=meta,
    )


def test_drtulu_items_keep_row_index_and_boxed_answer() -> None:
    items = drtulu_items([_drtulu(0, "Q zero?"), _drtulu(1, "Q one?", "exact_answer")])
    assert [i.metadata["row_index"] for i in items] == [0, 1]
    assert items[0].kind == "long_form" and items[0].answer is None
    assert items[1].kind == "short_form" and items[1].answer == "42"
    assert items[1].metadata["answer_origin"] == "drtulu_trace_boxed"
    assert items[0].source == "dr_tulu_sft"


def test_multihop_items_train_only_answerable() -> None:
    items = multihop_items(
        [
            _q("musique-1", "a?"),
            _q("musique-2", "b?", split="val"),
            _q("musique-3", "c?", answerable=False),
            _q("hotpotqa-4", "d?"),
        ]
    )
    assert [i.question_id for i in items] == ["musique-1", "hotpotqa-4"]
    assert all(i.kind == "short_form" and i.answer == "A" for i in items)


def test_dedupe_normalized_first_wins() -> None:
    a = PromptItem(question_id="a", source="s", prompt="Who is X?", kind="long_form")
    b = PromptItem(question_id="b", source="s", prompt="who is x", kind="long_form")
    unique, dups = dedupe([a, b])
    assert [i.question_id for i in unique] == ["a"]
    assert [i.question_id for i in dups] == ["b"]


def test_rl_holdout_texts() -> None:
    rows: list[dict[str, object]] = [
        {"ground_truth": json.dumps({"query": "Q1"}), "messages": []},
        {"ground_truth": "not json", "messages": [{"role": "user", "content": "Q2"}]},
    ]
    assert rl_holdout_texts(rows) == ["Q1", "Q2"]


def test_build_prompt_pool_excludes_holdout_and_eval() -> None:
    rows = [
        _drtulu(0, "Keep me please?"),
        _drtulu(1, "keep me, please"),  # duplicate
        _drtulu(2, "Held out RL question?"),  # exact RL match
        _drtulu(3, "Background: " + LONG_HELDOUT + "?"),  # RL 13-gram overlap
        _drtulu(4, "What is in FRAMES?", "exact_answer"),  # eval match
    ]
    multihop = [_q("musique-1", "M1?"), _q("hotpotqa-1", "H1?")]
    eval_index = build_index({"frames": ["what is in frames"]})
    pool, stats = build_prompt_pool(
        drtulu_rows=rows,
        multihop_questions=multihop,
        holdout_texts=["Held out RL question?", LONG_HELDOUT],
        eval_index=eval_index,
    )
    assert [i.question_id for i in pool if i.source == "dr_tulu_sft"] == [
        drtulu_items([rows[0]])[0].question_id
    ]
    assert stats.duplicates == {"dr_tulu_sft/fake": 1}
    assert stats.held_out == {"dr_tulu_sft/fake": 2}
    assert stats.contaminated == {"dr_tulu_sft/fake->frames": 1}
    assert stats.sampled == {"dr_tulu_sft/fake": 1, "musique": 1, "hotpotqa": 1}


def test_sampling_is_seeded_and_balanced() -> None:
    rows = [_drtulu(i, f"Question number {i}?") for i in range(20)]
    multihop = [_q(f"musique-{i}", f"m {i}?") for i in range(10)] + [
        _q("hotpotqa-0", "h 0?")
    ]
    kwargs = {
        "drtulu_rows": rows,
        "multihop_questions": multihop,
        "holdout_texts": [],
        "eval_index": None,
        "n_drtulu": 5,
        "n_multihop": 4,
    }
    pool_a, stats = build_prompt_pool(**kwargs, seed=1)  # type: ignore[arg-type]
    pool_b, _ = build_prompt_pool(**kwargs, seed=1)  # type: ignore[arg-type]
    assert [i.question_id for i in pool_a] == [i.question_id for i in pool_b]
    # hotpotqa has only 1 -> its unused quota rolls over to musique
    assert stats.sampled == {"dr_tulu_sft/fake": 5, "hotpotqa": 1, "musique": 3}
    summary = summarize(pool_a)
    assert summary["n"].sum() == 9


def test_exclude_makes_rl_pool_disjoint_from_sft_pool() -> None:
    multihop = [_q(f"musique-{i}", f"m {i}?") for i in range(6)] + [
        _q(f"hotpotqa-{i}", f"h {i}?") for i in range(6)
    ]
    sft, _ = build_prompt_pool(
        drtulu_rows=[],
        multihop_questions=multihop,
        holdout_texts=[],
        eval_index=None,
        n_multihop=6,
        seed=0,
    )
    # an item of another pool with the same text under another id
    other = PromptItem(question_id="x", source="s", prompt="M 5?", kind="short_form")
    rl, stats = build_prompt_pool(
        drtulu_rows=[],
        multihop_questions=multihop,
        holdout_texts=[],
        eval_index=None,
        n_drtulu=0,
        n_multihop=6,
        seed=1,
        exclude=[*sft, other],
    )
    sft_ids = {i.question_id for i in sft}
    rl_ids = {i.question_id for i in rl}
    assert not sft_ids & rl_ids
    assert "musique-5" not in rl_ids  # excluded by text, whatever the SFT draw
    excluded = 6 + ("musique-5" not in sft_ids)
    assert sum(stats.excluded.values()) == excluded
    assert len(rl) == 12 - excluded


def test_recipe_filter_v2_rules() -> None:
    items = drtulu_items(
        [
            _drtulu(0, "What do papers say about X?", source="openscholar"),
            _drtulu(1, "Which site lists Y?", source="webwalkerqa-silver"),
            _drtulu(
                2,
                "\u4ec0\u4e48\u662f\u6c34\u7684\u5316\u5b66\u5f0f?",
                source="popqa_tydiqa_en",
            ),
            _drtulu(3, "Who wrote Z?", "exact_answer", source="popqa_tydiqa_en"),
        ]
    ) + multihop_items(
        [_q("musique-2hop__a", "two?"), _q("musique-3hop1__b", "three?")]
    )
    kept, dropped = recipe_filter(
        items,
        drtulu_subsources=DRTULU_V2_SUBSOURCES,
        min_musique_hops=3,
        english_only=True,
    )
    assert [source_group(i) for i in kept] == [
        "dr_tulu_sft/openscholar",
        "dr_tulu_sft/popqa_tydiqa_en",
        "musique",
    ]
    assert dropped == {
        "subsource:dr_tulu_sft/webwalkerqa-silver": 1,
        "non_english:dr_tulu_sft/popqa_tydiqa_en": 1,
        "hops:musique": 1,
    }


def test_is_english_and_hops() -> None:
    assert is_english("Who directed Amélie (2001 film)?")
    assert not is_english("\u6c34\u662f\u4ec0\u4e48")
    assert musique_hops("musique-4hop3__x") == 4
    assert musique_hops("2wiki-abc") is None


def test_per_source_sampling_is_stratified() -> None:
    rows = [_drtulu(i, f"Long question {i}?", source="openscholar") for i in range(8)]
    multihop = [_q(f"musique-3hop1__{i}", f"m {i}?") for i in range(8)] + [
        _q(f"2wiki-{i}", f"w {i}?") for i in range(2)
    ]
    _, stats = build_prompt_pool(
        drtulu_rows=rows,
        multihop_questions=multihop,
        holdout_texts=[],
        eval_index=None,
        per_source=3,
        seed=0,
    )
    assert stats.sampled == {"dr_tulu_sft/openscholar": 3, "musique": 3, "2wiki": 2}
    quota_pool, _ = build_prompt_pool(
        drtulu_rows=rows,
        multihop_questions=multihop,
        holdout_texts=[],
        eval_index=None,
        quotas={"musique": 5},
        seed=0,
    )
    assert {i.source for i in quota_pool} == {"musique"} and len(quota_pool) == 5
