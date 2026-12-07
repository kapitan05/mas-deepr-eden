"""Decontaminate training prompts against the eval benchmarks.

Two checks, both on normalized text (NFKC, lowercase, alphanumeric tokens):

1. exact match -- the whole normalized prompt equals an eval prompt;
2. n-gram overlap -- the prompt shares token n-grams (default n=13) with
   any eval prompt. ``min_overlap`` is the fraction of the prompt's own
   n-grams that must hit; the default 0.0 flags on a single shared n-gram.

Texts shorter than ``n`` tokens have no n-grams, so only the exact check
applies to them (short multi-hop questions vs. short eval questions).

The index stores stable 64-bit hashes only (never eval text -- BrowseComp
ships encrypted to stay out of crawls), so it is safe to cache on disk.
Eval sets come from mas-deepr's own loaders; one that fails (gated repo,
missing credential, no network) is skipped with a warning and listed in
``EvalIndex.skipped``.
"""

import hashlib
import logging
import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal

from mas_deepr.config import Settings  # type: ignore[import-untyped, unused-ignore]
from mas_deepr.data import (  # type: ignore[import-untyped, unused-ignore]
    Question,
    load_browsecomp,
    load_frames,
    load_health_bench,
    load_research_qa,
    load_research_rubrics,
)
from pydantic import BaseModel, Field

from mas_deepr_eden.sft.schema import PromptItem

logger = logging.getLogger(__name__)

DEFAULT_NGRAM = 13
_TOKEN_RE = re.compile(r"[^\W_]+")

EvalLoader = Callable[[Settings], list[Question]]

EVAL_LOADERS: dict[str, EvalLoader] = {
    "frames": lambda s: load_frames(s),
    "browsecomp": lambda s: load_browsecomp(s),
    "research_rubrics": lambda s: load_research_rubrics(s),
    "research_qa": lambda s: load_research_qa(s),
    "health_bench": lambda s: load_health_bench(s),
}


def tokenize(text: str) -> list[str]:
    """NFKC-fold, lowercase, split into alphanumeric tokens."""
    return _TOKEN_RE.findall(unicodedata.normalize("NFKC", text).lower())


def normalize_text(text: str) -> str:
    """Canonical form used for exact matching and dedupe."""
    return " ".join(tokenize(text))


def stable_hash(text: str) -> int:
    """Process-independent 64-bit hash (``hash()`` is salted per run)."""
    return int.from_bytes(
        hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big"
    )


def ngram_hashes(tokens: Sequence[str], n: int) -> set[int]:
    """Hashes of every token n-gram; empty when ``len(tokens) < n``."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    return {
        stable_hash(" ".join(tokens[i : i + n])) for i in range(len(tokens) - n + 1)
    }


class EvalIndex(BaseModel):
    """Hashed exact-match + n-gram index over a set of reference texts."""

    n: int = DEFAULT_NGRAM
    exact: dict[int, str] = Field(default_factory=dict)  # text hash -> source
    ngrams: dict[int, str] = Field(default_factory=dict)  # n-gram hash -> source
    sources: dict[str, int] = Field(default_factory=dict)  # source -> n texts
    skipped: dict[str, str] = Field(default_factory=dict)  # source -> reason

    def add(self, source: str, text: str) -> None:
        tokens = tokenize(text)
        if not tokens:
            return
        self.exact.setdefault(stable_hash(" ".join(tokens)), source)
        for h in ngram_hashes(tokens, self.n):
            self.ngrams.setdefault(h, source)
        self.sources[source] = self.sources.get(source, 0) + 1

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "EvalIndex":
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


class DecontamResult(BaseModel):
    """Outcome of checking one text against an ``EvalIndex``."""

    contaminated: bool
    reason: Literal["exact", "ngram"] | None = None
    source: str | None = None
    overlap: float = 0.0  # fraction of the text's n-grams found in the index


def build_index(
    texts_by_source: Mapping[str, Iterable[str]], *, n: int = DEFAULT_NGRAM
) -> EvalIndex:
    """Index reference texts grouped by source name."""
    index = EvalIndex(n=n)
    for source, texts in texts_by_source.items():
        for text in texts:
            index.add(source, text)
    return index


def check_text(
    text: str, index: EvalIndex, *, min_overlap: float = 0.0
) -> DecontamResult:
    """Exact normalized match first, then n-gram overlap."""
    tokens = tokenize(text)
    if not tokens:
        return DecontamResult(contaminated=False)
    exact_source = index.exact.get(stable_hash(" ".join(tokens)))
    if exact_source is not None:
        return DecontamResult(
            contaminated=True, reason="exact", source=exact_source, overlap=1.0
        )
    grams = ngram_hashes(tokens, index.n)
    hits = [index.ngrams[g] for g in grams if g in index.ngrams]
    if not hits:
        return DecontamResult(contaminated=False)
    overlap = len(hits) / len(grams)
    if overlap < min_overlap:
        return DecontamResult(contaminated=False, overlap=overlap)
    source = max(set(hits), key=hits.count)
    return DecontamResult(
        contaminated=True, reason="ngram", source=source, overlap=overlap
    )


def decontaminate(
    items: Iterable[PromptItem], index: EvalIndex, *, min_overlap: float = 0.0
) -> tuple[list[PromptItem], list[tuple[PromptItem, DecontamResult]]]:
    """Split ``items`` into (clean, [(dropped item, why)])."""
    clean: list[PromptItem] = []
    dropped: list[tuple[PromptItem, DecontamResult]] = []
    for item in items:
        result = check_text(item.prompt, index, min_overlap=min_overlap)
        if result.contaminated:
            dropped.append((item, result))
        else:
            clean.append(item)
    return clean, dropped


def load_eval_index(
    settings: Settings,
    *,
    n: int = DEFAULT_NGRAM,
    cache_path: Path | None = None,
    loaders: Mapping[str, EvalLoader] | None = None,
) -> EvalIndex:
    """Build (or load from ``cache_path``) the index over all eval sets.

    A cached index is reused only when its ``n`` matches and no source was
    skipped when it was built.
    """
    if cache_path is not None and cache_path.exists():
        cached = EvalIndex.load(cache_path)
        if cached.n == n and not cached.skipped:
            return cached
    index = EvalIndex(n=n)
    for source, loader in (loaders or EVAL_LOADERS).items():
        try:
            questions = loader(settings)
        except Exception as e:
            logger.warning(
                "decontam: skipping eval set %s (%s: %s)", source, type(e).__name__, e
            )
            index.skipped[source] = f"{type(e).__name__}: {e}"[:200]
            continue
        for q in questions:
            index.add(source, q.prompt)
    if cache_path is not None:
        index.save(cache_path)
    return index
