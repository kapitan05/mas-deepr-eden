from pathlib import Path

import pytest
from mas_deepr.config import Settings  # type: ignore[import-untyped, unused-ignore]
from mas_deepr.data import Question  # type: ignore[import-untyped, unused-ignore]

from mas_deepr_eden.data.decontam import (
    EvalIndex,
    build_index,
    check_text,
    decontaminate,
    load_eval_index,
    ngram_hashes,
    normalize_text,
    tokenize,
)
from mas_deepr_eden.sft.schema import PromptItem

EVAL = (
    "Which river flows through the capital city of the country that hosted "
    "the 1952 Summer Olympics and what is its length in kilometres"
)


def _item(prompt: str, qid: str = "q") -> PromptItem:
    return PromptItem(question_id=qid, source="t", prompt=prompt, kind="short_form")


def test_normalize() -> None:
    assert normalize_text("  Héllo,  WORLD!! ") == "héllo world"
    assert tokenize("ﬁne_tune") == ["fine", "tune"]  # NFKC ligature, _ split


def test_ngram_hashes() -> None:
    assert ngram_hashes(["a", "b"], 3) == set()
    assert len(ngram_hashes(list("abcd"), 2)) == 3
    with pytest.raises(ValueError):
        ngram_hashes(["a"], 0)


def test_exact_match_ignores_case_and_punctuation() -> None:
    index = build_index({"frames": ["Who wrote Hamlet?"]})
    result = check_text("who WROTE hamlet", index)
    assert result.contaminated and result.reason == "exact"
    assert result.source == "frames"
    assert not check_text("Who wrote Macbeth?", index).contaminated


def test_ngram_overlap_and_threshold() -> None:
    index = build_index({"frames": [EVAL]}, n=13)
    embedded = "Please answer carefully: " + EVAL[:120] + " thanks a lot."
    result = check_text(embedded, index)
    assert result.contaminated and result.reason == "ngram"
    assert 0 < result.overlap < 1
    assert not check_text(embedded, index, min_overlap=0.99).contaminated
    assert not check_text(
        "A totally different question about rivers.", index
    ).contaminated


def test_short_texts_only_exact() -> None:
    index = build_index({"x": ["one two three"]}, n=13)
    assert not check_text("one two three four", index).contaminated


def test_decontaminate_split() -> None:
    index = build_index({"frames": [EVAL]})
    clean, dropped = decontaminate([_item(EVAL, "a"), _item("Other?", "b")], index)
    assert [i.question_id for i in clean] == ["b"]
    assert dropped[0][0].question_id == "a"


def test_load_eval_index_skips_failing_loader_and_caches(tmp_path: Path) -> None:
    def ok(_: Settings) -> list[Question]:
        return [Question(question_id="1", source="ok", split="test", prompt=EVAL)]

    def gated(_: Settings) -> list[Question]:
        raise PermissionError("gated")

    settings = Settings(data_dir=tmp_path)
    cache = tmp_path / "idx.json"
    index = load_eval_index(
        settings, cache_path=cache, loaders={"ok": ok, "gated": gated}
    )
    assert index.sources == {"ok": 1}
    assert "gated" in index.skipped
    assert EvalIndex.load(cache).exact == index.exact
    # cache with skipped sources is rebuilt; a clean one is reused
    clean = load_eval_index(settings, cache_path=cache, loaders={"ok": ok})
    assert not clean.skipped
    reused = load_eval_index(settings, cache_path=cache, loaders={"gated": gated})
    assert reused.sources == {"ok": 1}


def test_short_text_jaccard_and_strict_sources(tmp_path: Path) -> None:
    short_eval = "What was the capital of Poland in 1900"
    index = build_index({"frames": [short_eval]}, n=13)
    near_dup = "What was the capital of Poland in 1900 today"
    hit = check_text(near_dup, index)
    assert hit.contaminated and hit.reason == "short_jaccard"
    assert hit.source == "frames" and hit.overlap >= 0.80
    assert not check_text("Who discovered penicillin in London?", index).contaminated

    cache = tmp_path / "short.json"
    index.save(cache)
    raw = cache.read_text(encoding="utf-8")
    assert "Poland" not in raw and "capital" not in raw
    reloaded = EvalIndex.load(cache)
    assert check_text(near_dup, reloaded).reason == "short_jaccard"

    def broken(_: Settings) -> list[Question]:
        raise RuntimeError("offline")

    with pytest.raises(RuntimeError, match="frames"):
        load_eval_index(
            Settings(data_dir=tmp_path),
            loaders={"frames": broken},
            strict_sources=("frames",),
        )
