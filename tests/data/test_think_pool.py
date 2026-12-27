import json
from collections import Counter
from pathlib import Path

import pytest

from mas_deepr_eden.data import prompt_pool
from mas_deepr_eden.data.think_pool import (
    Verdict,
    build_pool,
    interleave,
    main,
    pick_group,
    source_group,
)
from mas_deepr_eden.sft.schema import PromptItem


def _item(qid: str, source: str, sub: str | None = None) -> PromptItem:
    meta = {"drtulu_source": sub} if sub else {}
    return PromptItem(
        question_id=qid,
        source=source,
        prompt=f"q {qid}",
        kind="long_form" if sub == "openscholar" else "short_form",
        metadata=meta,
    )


def _pool() -> list[PromptItem]:
    items = [_item(f"os-{i}", "dr_tulu_sft", "openscholar") for i in range(40)]
    items += [_item(f"mu-{i}", "musique") for i in range(30)]
    items += [_item(f"wk-{i}", "2wiki") for i in range(10)]
    return items


def _verdicts(items: list[PromptItem]) -> dict[str, Verdict]:
    # every 3rd question rejected, every 7th never judged (unseen)
    out: dict[str, Verdict] = {}
    for i, it in enumerate(items):
        if i % 7 == 0:
            continue
        kept = i % 3 != 0
        out[it.question_id] = Verdict(
            question_id=it.question_id,
            kept=kept,
            reason=None if kept else "below_threshold",
        )
    return out


def test_source_group_matches_prompt_pool() -> None:
    for it in [*_pool(), _item("x", "dr_tulu_sft")]:
        assert source_group(it) == prompt_pool.source_group(it)


def test_pick_group_tiers_and_fill() -> None:
    import random

    kept = [_item(f"k{i}", "s") for i in range(10)]
    hard = [_item(f"h{i}", "s") for i in range(10)]
    picks = pick_group(kept, hard, 10, 0.2, random.Random(0))
    ids = Counter(p.question_id[0] for p in picks)
    assert ids == {"k": 8, "h": 2}
    # kept short -> filled from hard
    picks = pick_group(kept[:3], hard, 10, 0.2, random.Random(0))
    assert Counter(p.question_id[0] for p in picks) == {"k": 3, "h": 7}
    # hard short -> filled from kept
    picks = pick_group(kept, hard[:1], 10, 0.5, random.Random(0))
    assert Counter(p.question_id[0] for p in picks) == {"k": 9, "h": 1}
    # both short -> everything
    assert len(pick_group(kept[:2], hard[:2], 10, 0.5, random.Random(0))) == 4


def test_interleave_prefixes_are_stratified() -> None:
    groups = {
        "a": [_item(f"a{i}", "a") for i in range(60)],
        "b": [_item(f"b{i}", "b") for i in range(30)],
        "c": [_item(f"c{i}", "c") for i in range(10)],
    }
    order = interleave(groups)
    assert len(order) == 100
    for m in (10, 20, 50, 100):
        c = Counter(it.source for it in order[:m])
        assert abs(c["a"] - 0.6 * m) <= 1
        assert abs(c["b"] - 0.3 * m) <= 1
        assert abs(c["c"] - 0.1 * m) <= 1
    # within a group the input order is kept
    assert [it.question_id for it in order if it.source == "c"] == [
        f"c{i}" for i in range(10)
    ]


def test_build_pool_quotas_exclusions_tiers_deterministic() -> None:
    items = _pool()
    verdicts = _verdicts(items)
    excl = {"indomain.jsonl": {"os-1", "mu-2", "nope"}}
    quotas = {"dr_tulu_sft/openscholar": 20, "musique": 10}
    pool, rep = build_pool(items, verdicts, excl, quotas, hard_fraction=0.3, seed=0)
    pool2, rep2 = build_pool(items, verdicts, excl, quotas, hard_fraction=0.3, seed=0)
    assert [p.question_id for p in pool] == [p.question_id for p in pool2]
    assert rep.ids_sha256 == rep2.ids_sha256
    _, rep3 = build_pool(items, verdicts, excl, quotas, hard_fraction=0.3, seed=1)
    assert rep3.ids_sha256 != rep.ids_sha256
    ids = {p.question_id for p in pool}
    assert len(ids) == len(pool) == 30
    assert not ids & {"os-1", "mu-2"}
    assert rep.excluded == {"indomain.jsonl": 2}
    assert not any(p.source == "2wiki" for p in pool)  # no quota -> skipped
    groups = Counter(source_group(p) for p in pool)
    assert groups == {"dr_tulu_sft/openscholar": 20, "musique": 10}
    # 30 % hard per group (rejected + unseen), the rest kept
    for g, n in quotas.items():
        tiers = rep.picked[g]
        assert tiers.get("kept", 0) == n - round(n * 0.3)
        assert tiers.get("rejected", 0) + tiers.get("unseen", 0) == round(n * 0.3)
    for p in pool:
        tp = p.metadata["think_pool"]
        v = verdicts.get(p.question_id)
        if v is None:
            assert tp == {"tier": "unseen", "v2_reason": None}
        elif v.kept:
            assert tp == {"tier": "kept", "v2_reason": None}
        else:
            assert tp == {"tier": "rejected", "v2_reason": "below_threshold"}
    # the rest of the row is the v2 row unchanged
    src = {it.question_id: it for it in items}
    for p in pool:
        a = p.model_dump()
        b = src[p.question_id].model_dump()
        a["metadata"].pop("think_pool")
        assert a == b


def test_build_pool_short_group_and_errors() -> None:
    items = _pool()
    pool, rep = build_pool(items, {}, {}, {"2wiki": 15})
    assert len(pool) == 10 and rep.short == {"2wiki": 5}
    with pytest.raises(ValueError, match="unknown groups"):
        build_pool(items, {}, {}, {"hotpotqa": 5})
    # a repeated id keeps its first row (generation is keyed by id)
    twin = items[70].model_copy(update={"prompt": "other wording"})
    pool, rep = build_pool([*items, twin], {}, {}, {"2wiki": 10})
    assert rep.duplicates_dropped == [twin.question_id]
    assert [p.prompt for p in pool if p.question_id == twin.question_id] == [
        items[70].prompt
    ]
    with pytest.raises(ValueError, match="hard_fraction"):
        build_pool(items, {}, {}, {"2wiki": 5}, hard_fraction=1.5)


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_main_writes_pool_and_report(tmp_path: Path) -> None:
    items = _pool()
    prompts = tmp_path / "prompts_v2.jsonl"
    prompts.write_text("".join(it.model_dump_json() + "\n" for it in items))
    verd = tmp_path / "filtered.verdicts.jsonl"
    _write_jsonl(verd, [v.model_dump() for v in _verdicts(items).values()])
    ex = tmp_path / "indomain.jsonl"
    _write_jsonl(ex, [{"question_id": "wk-0"}])
    out = tmp_path / "out" / "prompts_think.jsonl"
    args = ["--prompts", str(prompts), "--verdicts", str(verd), "--out", str(out)]
    args += ["--exclude", str(ex), "--quota", "2wiki=5", "--quota", "musique=8"]
    assert main(args) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 13 and "wk-0" not in {r["question_id"] for r in rows}
    rep = json.loads((tmp_path / "out" / "prompts_think.jsonl.report.json").read_text())
    assert rep["n"] == 13 and rep["excluded"] == {"indomain.jsonl": 1}
    assert set(rep["inputs"]) == {
        "prompts_v2.jsonl",
        "filtered.verdicts.jsonl",
        "indomain.jsonl",
    }
    for r in rows:
        PromptItem.model_validate(r)
    # a missing exclusion file is an error, not a silent leak
    bad = [*args[:-4], "--exclude", str(tmp_path / "missing.jsonl")]
    assert main(bad) == 2


def test_default_quotas_fit_v2_groups() -> None:
    """The real v2 pool (if checked out) has every default group with room."""
    from mas_deepr_eden.data.think_pool import DEFAULT_QUOTAS

    p = Path(__file__).parents[2] / "runs/data/prompts_v2.jsonl"
    if not p.is_file():
        pytest.skip("runs/data/prompts_v2.jsonl not present")
    from mas_deepr_eden.data.think_pool import read_prompts

    groups = Counter(source_group(it) for it in read_prompts(p))
    for g, n in DEFAULT_QUOTAS.items():
        assert groups[g] >= n, (g, groups[g], n)


def test_build_pool_all_kept_is_every_kept_question() -> None:
    """--all-kept: exactly the v2-kept questions (the 4B training set) minus the
    exclusions, every group, no rejected/unseen; prefixes stay stratified."""
    items = _pool()
    verdicts = _verdicts(items)
    excl = {"indomain.jsonl": {"os-1", "mu-2"}}
    pool, rep = build_pool(items, verdicts, excl, {}, take_all="kept", seed=0)
    want = {
        q for q, v in verdicts.items() if v.kept and q not in excl["indomain.jsonl"]
    }
    assert {p.question_id for p in pool} == want and len(pool) == len(want)
    assert rep.mode == "all_kept" and rep.hard_fraction == 0.0 and not rep.short
    by_group = Counter(source_group(p) for p in pool)
    assert rep.quotas == dict(by_group) and set(by_group) == {
        "dr_tulu_sft/openscholar",
        "musique",
        "2wiki",
    }
    assert all(p.metadata["think_pool"]["tier"] == "kept" for p in pool)
    head = Counter(source_group(p) for p in pool[:20])  # stratified prefix
    for g, n in by_group.items():
        assert abs(head[g] - 20 * n / len(pool)) <= 1.5, (g, head)
    _, rep2 = build_pool(items, verdicts, excl, {}, take_all="kept", seed=0)
    assert rep2.ids_sha256 == rep.ids_sha256
    with pytest.raises(ValueError, match="no quotas"):
        build_pool(items, verdicts, excl, {"musique": 3}, take_all="kept")
    with pytest.raises(ValueError, match="verdicts"):
        build_pool(items, {}, excl, {}, take_all="kept")


def test_main_all_kept_args(tmp_path: Path) -> None:
    items = _pool()
    prompts = tmp_path / "prompts_v2.jsonl"
    prompts.write_text("".join(it.model_dump_json() + "\n" for it in items))
    verd = tmp_path / "filtered.verdicts.jsonl"
    _write_jsonl(verd, [v.model_dump() for v in _verdicts(items).values()])
    out = tmp_path / "p.jsonl"
    base = ["--prompts", str(prompts), "--out", str(out)]
    assert main([*base, "--all-kept"]) == 2  # no verdicts
    assert (
        main([*base, "--verdicts", str(verd), "--all-kept", "--quota", "2wiki=1"]) == 2
    )
    assert main([*base, "--verdicts", str(verd), "--all-kept"]) == 0
    rep = json.loads((tmp_path / "p.jsonl.report.json").read_text())
    assert rep["mode"] == "all_kept"
    assert rep["n"] == sum(v.kept for v in _verdicts(items).values())


def test_build_pool_all_hard_is_the_complement() -> None:
    """--all-hard + --all-kept = the whole pool minus exclusions, disjoint."""
    items = _pool()
    verdicts = _verdicts(items)
    excl = {"indomain.jsonl": {"os-1", "mu-2", "os-0"}}
    kept, _ = build_pool(items, verdicts, excl, {}, take_all="kept")
    hard, rep = build_pool(items, verdicts, excl, {}, take_all="hard")
    k, h = {p.question_id for p in kept}, {p.question_id for p in hard}
    assert not k & h
    assert k | h == {it.question_id for it in items} - excl["indomain.jsonl"]
    assert rep.mode == "all_hard" and rep.hard_fraction == 1.0 and not rep.short
    assert {p.metadata["think_pool"]["tier"] for p in hard} == {"rejected", "unseen"}
    assert rep.quotas == dict(Counter(source_group(p) for p in hard))


def test_main_all_hard_and_exclusive_modes(tmp_path: Path) -> None:
    items = _pool()
    prompts = tmp_path / "prompts_v2.jsonl"
    prompts.write_text("".join(it.model_dump_json() + "\n" for it in items))
    verd = tmp_path / "filtered.verdicts.jsonl"
    _write_jsonl(verd, [v.model_dump() for v in _verdicts(items).values()])
    out = tmp_path / "rest.jsonl"
    args = ["--prompts", str(prompts), "--verdicts", str(verd), "--out", str(out)]
    with pytest.raises(SystemExit):
        main([*args, "--all-kept", "--all-hard"])
    assert main([*args, "--all-hard"]) == 0
    rep = json.loads((tmp_path / "rest.jsonl.report.json").read_text())
    assert rep["mode"] == "all_hard"
    assert rep["n"] == len(items) - sum(v.kept for v in _verdicts(items).values())
