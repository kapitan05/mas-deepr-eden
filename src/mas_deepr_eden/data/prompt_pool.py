"""Prompt pool for teacher regeneration: DR-Tulu SFT questions + multi-hop QA.

Pipeline (each stage is a pure function over ``PromptItem`` lists):

    candidates  dr-tulu-sft questions, then MuSiQue/HotpotQA train split
    dedupe      first occurrence per normalized prompt wins
    hold-out    drop anything matching ``rl-research/dr-tulu-rl-data``
                (reserved for GRPO; all 4,881 rows, not just paper scope)
    decontam    drop anything matching the eval sets (``data/decontam.py``)
    exclude     drop items of earlier pools (``--exclude``), by id or prompt
    sample      ``n_drtulu`` + ``n_multihop`` (split evenly musique/hotpotqa)

DR-Tulu ``short_form`` items carry the trace's own ``\\boxed{}`` answer as
``answer`` -- a silver label from DR-Tulu's teacher, not a gold one
(``metadata["answer_origin"] == "drtulu_trace_boxed"``).

    python -m mas_deepr_eden.data.prompt_pool --out prompts.jsonl \\
        --n-drtulu 6000 --n-multihop 2000 --seed 0

GRPO pool, disjoint from the SFT pool (short-form multi-hop with gold answers):

    python -m mas_deepr_eden.data.prompt_pool --out rl_prompts.jsonl \\
        --n-drtulu 0 --n-multihop 2000 --seed 1 --exclude prompts.jsonl
"""

import argparse
import json
import logging
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import polars as pl
from mas_deepr.config import Settings  # type: ignore[import-untyped, unused-ignore]
from mas_deepr.data import Question, load_hotpotqa, load_musique  # type: ignore[import-untyped, unused-ignore]
from pydantic import BaseModel, Field

from mas_deepr_eden.data.decontam import (
    DEFAULT_NGRAM,
    EvalIndex,
    build_index,
    decontaminate,
    load_eval_index,
    normalize_text,
)
from mas_deepr_eden.data.drtulu_sft import (
    DRTULU_SOURCE,
    Row,
    classify_kind,
    drtulu_question_id,
    extract_question,
    load_drtulu_rows,
    parse_trace,
)
from mas_deepr_eden.sft.schema import PromptItem

logger = logging.getLogger(__name__)

DRTULU_RL_REPO_ID = "rl-research/dr-tulu-rl-data"
RL_HOLDOUT_SOURCE = "dr_tulu_rl_data"
MULTIHOP_SOURCES = ("musique", "hotpotqa")


class PoolStats(BaseModel):
    """Counts per stage, for the printed summary and the report."""

    candidates: dict[str, int] = Field(default_factory=dict)
    duplicates: dict[str, int] = Field(default_factory=dict)
    held_out: dict[str, int] = Field(default_factory=dict)
    contaminated: dict[str, int] = Field(default_factory=dict)  # "src->eval"
    excluded: dict[str, int] = Field(default_factory=dict)
    available: dict[str, int] = Field(default_factory=dict)
    sampled: dict[str, int] = Field(default_factory=dict)
    eval_sources: dict[str, int] = Field(default_factory=dict)
    eval_skipped: dict[str, str] = Field(default_factory=dict)


def _by_source(items: Iterable[PromptItem]) -> dict[str, int]:
    return dict(Counter(item.source for item in items))


def drtulu_items(rows: Iterable[Row]) -> list[PromptItem]:
    """One ``PromptItem`` per dr-tulu-sft row; keeps the original row index."""
    items: list[PromptItem] = []
    for i, row in enumerate(rows):
        question = extract_question(row)
        if not question:
            continue
        kind = classify_kind(row)
        metadata: dict[str, object] = {
            "row_index": i,
            "drtulu_id": row.get("id"),
            "drtulu_source": row.get("source"),
            "drtulu_type": row.get("type"),
            "num_tool_calls": row.get("num_tool_calls"),
        }
        answer = parse_trace(row).boxed_answer if kind == "short_form" else None
        if answer is not None:
            metadata["answer_origin"] = "drtulu_trace_boxed"
        items.append(
            PromptItem(
                question_id=drtulu_question_id(row, i),
                source=DRTULU_SOURCE,
                prompt=question,
                kind=kind,
                answer=answer,
                metadata=metadata,
            )
        )
    return items


def multihop_items(questions: Iterable[Question]) -> list[PromptItem]:
    """MuSiQue/HotpotQA train-split questions as short-form items.

    The val split stays untouched; unanswerable MuSiQue rows are dropped.
    """
    return [
        PromptItem(
            question_id=q.question_id,
            source=q.source,
            prompt=q.prompt,
            kind="short_form",
            answer=q.answer,
            answer_aliases=q.answer_aliases,
            metadata=dict(q.metadata),
        )
        for q in questions
        if q.split == "train"
        and q.answer
        and q.metadata.get("answerable", True) is not False
    ]


def dedupe(items: Iterable[PromptItem]) -> tuple[list[PromptItem], list[PromptItem]]:
    """(unique, duplicates) by normalized prompt; first occurrence wins."""
    seen: set[str] = set()
    unique: list[PromptItem] = []
    duplicates: list[PromptItem] = []
    for item in items:
        key = normalize_text(item.prompt)
        if not key or key in seen:
            duplicates.append(item)
            continue
        seen.add(key)
        unique.append(item)
    return unique, duplicates


def rl_holdout_texts(rows: Iterable[Mapping[str, object]]) -> list[str]:
    """Every question string of dr-tulu-rl-data rows.

    Takes both ``ground_truth["query"]`` (a JSON-encoded string) and the
    user turns of ``messages`` -- they normally coincide.
    """
    texts: list[str] = []
    for row in rows:
        ground_truth = row.get("ground_truth")
        if isinstance(ground_truth, str):
            try:
                query = json.loads(ground_truth).get("query")
            except (json.JSONDecodeError, AttributeError):
                query = None
            if isinstance(query, str):
                texts.append(query)
        messages = row.get("messages")
        if isinstance(messages, Sequence) and not isinstance(messages, str):
            for message in messages:
                if isinstance(message, Mapping) and message.get("role") == "user":
                    content = message.get("content")
                    if isinstance(content, str):
                        texts.append(content)
    return texts


def load_rl_holdout_texts() -> list[str]:
    """Questions of ``rl-research/dr-tulu-rl-data`` (HF cache)."""
    from datasets import load_dataset

    return rl_holdout_texts(load_dataset(DRTULU_RL_REPO_ID, split="train"))


def exclude_items(
    items: Iterable[PromptItem], exclude: Iterable[PromptItem]
) -> tuple[list[PromptItem], list[PromptItem]]:
    """(kept, dropped): drop items whose id or normalized prompt is in
    ``exclude`` -- keeps a GRPO pool disjoint from the SFT pool."""
    ids: set[str] = set()
    prompts: set[str] = set()
    for item in exclude:
        ids.add(item.question_id)
        prompts.add(normalize_text(item.prompt))
    kept: list[PromptItem] = []
    dropped: list[PromptItem] = []
    for item in items:
        if item.question_id in ids or normalize_text(item.prompt) in prompts:
            dropped.append(item)
        else:
            kept.append(item)
    return kept, dropped


def read_items(path: Path) -> list[PromptItem]:
    with path.open(encoding="utf-8") as f:
        return [PromptItem.model_validate_json(line) for line in f if line.strip()]


def sample_items(
    items: Sequence[PromptItem], n: int | None, rng: random.Random
) -> list[PromptItem]:
    """Up to ``n`` items without replacement, original order kept."""
    if n is None or n >= len(items):
        return list(items)
    keep = set(rng.sample(range(len(items)), max(n, 0)))
    return [item for i, item in enumerate(items) if i in keep]


def _sample_multihop(
    items: Sequence[PromptItem], n: int | None, rng: random.Random
) -> list[PromptItem]:
    """Split ``n`` evenly across sources; a short source's quota rolls over."""
    if n is None:
        return list(items)
    groups = {s: [it for it in items if it.source == s] for s in MULTIHOP_SOURCES}
    groups = {s: g for s, g in groups.items() if g}
    picked: list[PromptItem] = []
    remaining = n
    for i, (_, group) in enumerate(sorted(groups.items(), key=lambda g: len(g[1]))):
        quota = remaining // (len(groups) - i)
        chosen = sample_items(group, quota, rng)
        picked.extend(chosen)
        remaining -= len(chosen)
    return picked


def build_prompt_pool(
    *,
    drtulu_rows: Iterable[Row],
    multihop_questions: Iterable[Question],
    holdout_texts: Iterable[str],
    eval_index: EvalIndex | None,
    n_drtulu: int | None = None,
    n_multihop: int | None = None,
    seed: int = 0,
    ngram_n: int = DEFAULT_NGRAM,
    min_overlap: float = 0.0,
    exclude: Iterable[PromptItem] = (),
) -> tuple[list[PromptItem], PoolStats]:
    """Run candidates -> dedupe -> hold-out -> decontam -> exclude -> sample."""
    stats = PoolStats()
    candidates = drtulu_items(drtulu_rows) + multihop_items(multihop_questions)
    stats.candidates = _by_source(candidates)

    items, duplicates = dedupe(candidates)
    stats.duplicates = _by_source(duplicates)

    holdout_index = build_index({RL_HOLDOUT_SOURCE: holdout_texts}, n=ngram_n)
    items, held_out = decontaminate(items, holdout_index, min_overlap=min_overlap)
    stats.held_out = _by_source(item for item, _ in held_out)

    if eval_index is not None:
        items, dirty = decontaminate(items, eval_index, min_overlap=min_overlap)
        stats.contaminated = dict(
            Counter(f"{item.source}->{result.source}" for item, result in dirty)
        )
        stats.eval_sources = dict(eval_index.sources)
        stats.eval_skipped = dict(eval_index.skipped)
    items, dropped = exclude_items(items, exclude)
    stats.excluded = _by_source(dropped)
    stats.available = _by_source(items)

    rng = random.Random(seed)
    drtulu = [it for it in items if it.source == DRTULU_SOURCE]
    multihop = [it for it in items if it.source != DRTULU_SOURCE]
    pool = sample_items(drtulu, n_drtulu, rng) + _sample_multihop(
        multihop, n_multihop, rng
    )
    stats.sampled = _by_source(pool)
    return pool, stats


def summarize(items: Sequence[PromptItem]) -> pl.DataFrame:
    """Item counts per (source, kind), plus how many carry an answer."""
    if not items:
        return pl.DataFrame(schema={"source": pl.String, "kind": pl.String})
    return (
        pl.DataFrame(
            {
                "source": [it.source for it in items],
                "kind": [it.kind for it in items],
                "has_answer": [it.answer is not None for it in items],
            }
        )
        .group_by("source", "kind")
        .agg(pl.len().alias("n"), pl.col("has_answer").sum().alias("with_answer"))
        .sort("source", "kind")
    )


def write_jsonl(items: Iterable[PromptItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(item.model_dump_json() + "\n")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-drtulu", type=int, default=None, help="default: all")
    p.add_argument("--n-multihop", type=int, default=None, help="default: all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ngram-n", type=int, default=DEFAULT_NGRAM)
    p.add_argument("--min-overlap", type=float, default=0.0)
    p.add_argument("--no-decontam", action="store_true")
    p.add_argument(
        "--exclude",
        type=Path,
        action="append",
        default=[],
        help="prompt pool jsonl whose items must not appear (repeatable)",
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / ".cache" / "mas_deepr_eden" / "data",
        help="mas-deepr loader cache (MuSiQue/HotpotQA/eval sets)",
    )
    p.add_argument("--index-cache", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = Settings(data_dir=args.data_dir)
    eval_index = None
    if not args.no_decontam:
        cache = args.index_cache or args.data_dir / f"eval_index_n{args.ngram_n}.json"
        eval_index = load_eval_index(settings, n=args.ngram_n, cache_path=cache)
    pool, stats = build_prompt_pool(
        drtulu_rows=load_drtulu_rows(),
        multihop_questions=load_musique(settings) + load_hotpotqa(settings),
        holdout_texts=load_rl_holdout_texts(),
        eval_index=eval_index,
        n_drtulu=args.n_drtulu,
        n_multihop=args.n_multihop,
        seed=args.seed,
        ngram_n=args.ngram_n,
        min_overlap=args.min_overlap,
        exclude=[item for path in args.exclude for item in read_items(path)],
    )
    write_jsonl(pool, args.out)
    print(stats.model_dump_json(indent=2))
    with pl.Config(tbl_rows=50):
        print(summarize(pool))
    print(f"wrote {len(pool)} prompts -> {args.out}")


if __name__ == "__main__":
    main()
