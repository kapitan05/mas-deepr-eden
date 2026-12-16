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

v2 recipe (``docs/plan/data-pipeline-v2.md`` Stage 1): DR-Tulu only
``openscholar`` (long) + ``popqa_tydiqa_en`` (short), English only, MuSiQue
3-4 hop, 2WikiMultiHopQA, BioASQ factoid/list; no HotpotQA. Sampling by
group (``source_group``: DR-Tulu items split by sub-source):

    python -m mas_deepr_eden.data.prompt_pool --recipe v2 --out probe50.jsonl \\
        --per-source 10 --seed 0
    python -m mas_deepr_eden.data.prompt_pool --recipe v2 --out prompts_v2.jsonl \\
        --quota dr_tulu_sft/openscholar=2500 --quota musique=800 ...
"""

import argparse
import json
import logging
import random
import re
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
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
    clean_gold,
    drtulu_question_id,
    extract_question,
    load_drtulu_rows,
    parse_trace,
)
from mas_deepr_eden.data.extra_sources import load_bioasq, load_twowiki
from mas_deepr_eden.sft.schema import PromptItem

logger = logging.getLogger(__name__)

DRTULU_RL_REPO_ID = "rl-research/dr-tulu-rl-data"
RL_HOLDOUT_SOURCE = "dr_tulu_rl_data"
MULTIHOP_SOURCES = ("musique", "hotpotqa")
# v2: DR-Tulu sub-sources answerable with our tools (no open-web search).
DRTULU_V2_SUBSOURCES = ("openscholar", "popqa_tydiqa_en")
V2_MIN_MUSIQUE_HOPS = 3
_MUSIQUE_HOPS_RE = re.compile(r"^musique-(\d)hop")


class PoolStats(BaseModel):
    """Counts per stage, for the printed summary and the report."""

    candidates: dict[str, int] = Field(default_factory=dict)
    duplicates: dict[str, int] = Field(default_factory=dict)
    held_out: dict[str, int] = Field(default_factory=dict)
    contaminated: dict[str, int] = Field(default_factory=dict)  # "src->eval"
    excluded: dict[str, int] = Field(default_factory=dict)
    filtered: dict[str, int] = Field(default_factory=dict)  # "reason:group"
    available: dict[str, int] = Field(default_factory=dict)
    sampled: dict[str, int] = Field(default_factory=dict)
    eval_sources: dict[str, int] = Field(default_factory=dict)
    eval_skipped: dict[str, str] = Field(default_factory=dict)


def _by_source(items: Iterable[PromptItem]) -> dict[str, int]:
    return dict(Counter(item.source for item in items))


def source_group(item: PromptItem) -> str:
    """Sampling/reporting group: DR-Tulu items split by sub-source.

    ``dr_tulu_sft`` + ``drtulu_source=openscholar`` -> ``dr_tulu_sft/openscholar``;
    every other item -> its ``source``.
    """
    if item.source == DRTULU_SOURCE:
        sub = item.metadata.get("drtulu_source")
        return f"{DRTULU_SOURCE}/{sub}" if sub else DRTULU_SOURCE
    return item.source


def _by_group(items: Iterable[PromptItem]) -> dict[str, int]:
    return dict(Counter(source_group(item) for item in items))


def is_english(text: str, *, min_ascii_letters: float = 0.9) -> bool:
    """Cheap script check: share of letters that are ASCII.

    Catches the non-Latin-script prompts (Chinese/Japanese WebWalker, ...);
    accented Latin names in English prompts stay well above the bar.
    """
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    return sum(c.isascii() for c in letters) / len(letters) >= min_ascii_letters


def musique_hops(question_id: str) -> int | None:
    """``musique-3hop1__...`` -> 3; ``None`` for non-MuSiQue ids."""
    match = _MUSIQUE_HOPS_RE.match(question_id)
    return int(match.group(1)) if match else None


def recipe_filter(
    items: Iterable[PromptItem],
    *,
    drtulu_subsources: Collection[str] | None = None,
    min_musique_hops: int = 0,
    english_only: bool = False,
) -> tuple[list[PromptItem], dict[str, int]]:
    """(kept, dropped counts as "reason:group") for the v2 source rules."""
    kept: list[PromptItem] = []
    dropped: Counter[str] = Counter()
    for item in items:
        group = source_group(item)
        if (
            drtulu_subsources is not None
            and item.source == DRTULU_SOURCE
            and item.metadata.get("drtulu_source") not in drtulu_subsources
        ):
            dropped[f"subsource:{group}"] += 1
            continue
        hops = musique_hops(item.question_id)
        if hops is not None and hops < min_musique_hops:
            dropped[f"hops:{group}"] += 1
            continue
        if english_only and not is_english(item.prompt):
            dropped[f"non_english:{group}"] += 1
            continue
        kept.append(item)
    return kept, dict(dropped)


def sample_by_group(
    items: Sequence[PromptItem], quotas: Mapping[str, int], rng: random.Random
) -> list[PromptItem]:
    """``quotas[group]`` items per ``source_group``; groups not named are skipped.

    Groups are visited in sorted order so the result is seeded-deterministic.
    """
    picked: list[PromptItem] = []
    for group in sorted(quotas):
        members = [it for it in items if source_group(it) == group]
        if len(members) < quotas[group]:
            logger.warning(
                "group %s: only %d of %d requested", group, len(members), quotas[group]
            )
        picked.extend(sample_items(members, quotas[group], rng))
    return picked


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
            answer = clean_gold(answer) or None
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
    # v1 order first (keeps old seeded draws identical), then any new source
    present = {it.source for it in items}
    sources = [s for s in MULTIHOP_SOURCES if s in present]
    sources += sorted(present - set(MULTIHOP_SOURCES))
    groups = {s: [it for it in items if it.source == s] for s in sources}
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
    drtulu_subsources: Collection[str] | None = None,
    min_musique_hops: int = 0,
    english_only: bool = False,
    quotas: Mapping[str, int] | None = None,
    per_source: int | None = None,
) -> tuple[list[PromptItem], PoolStats]:
    """Run candidates -> recipe filter -> dedupe -> hold-out -> decontam ->
    exclude -> sample.

    Sampling: ``quotas`` (per ``source_group``) or ``per_source`` (same n for
    every group present) win over ``n_drtulu``/``n_multihop``.
    """
    stats = PoolStats()
    candidates = drtulu_items(drtulu_rows) + multihop_items(multihop_questions)
    stats.candidates = _by_group(candidates)
    candidates, stats.filtered = recipe_filter(
        candidates,
        drtulu_subsources=drtulu_subsources,
        min_musique_hops=min_musique_hops,
        english_only=english_only,
    )

    items, duplicates = dedupe(candidates)
    stats.duplicates = _by_group(duplicates)

    holdout_index = build_index({RL_HOLDOUT_SOURCE: holdout_texts}, n=ngram_n)
    items, held_out = decontaminate(items, holdout_index, min_overlap=min_overlap)
    stats.held_out = _by_group(item for item, _ in held_out)

    if eval_index is not None:
        items, dirty = decontaminate(items, eval_index, min_overlap=min_overlap)
        stats.contaminated = dict(
            Counter(f"{source_group(item)}->{result.source}" for item, result in dirty)
        )
        stats.eval_sources = dict(eval_index.sources)
        stats.eval_skipped = dict(eval_index.skipped)
    items, dropped = exclude_items(items, exclude)
    stats.excluded = _by_group(dropped)
    stats.available = _by_group(items)

    rng = random.Random(seed)
    if per_source is not None and quotas is None:
        quotas = {group: per_source for group in stats.available}
    if quotas is not None:
        pool = sample_by_group(items, quotas, rng)
    else:
        drtulu = [it for it in items if it.source == DRTULU_SOURCE]
        multihop = [it for it in items if it.source != DRTULU_SOURCE]
        pool = sample_items(drtulu, n_drtulu, rng) + _sample_multihop(
            multihop, n_multihop, rng
        )
    stats.sampled = _by_group(pool)
    return pool, stats


def summarize(items: Sequence[PromptItem]) -> pl.DataFrame:
    """Item counts per (source, kind), plus how many carry an answer."""
    if not items:
        return pl.DataFrame(schema={"source": pl.String, "kind": pl.String})
    return (
        pl.DataFrame(
            {
                "source": [source_group(it) for it in items],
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
    p.add_argument(
        "--recipe",
        choices=("v1", "v2"),
        default="v1",
        help="v1: dr-tulu all + MuSiQue/HotpotQA; v2: see module docstring",
    )
    p.add_argument(
        "--quota",
        action="append",
        default=[],
        metavar="GROUP=N",
        help="items per source_group (repeatable); overrides --n-*",
    )
    p.add_argument("--per-source", type=int, default=None, help="N per group")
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


def _parse_quota(raw: str) -> tuple[str, int]:
    group, sep, n = raw.rpartition("=")
    if not sep or not group:
        raise ValueError(f"--quota {raw!r} is not GROUP=N")
    return group, int(n)


def main() -> None:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = Settings(data_dir=args.data_dir)
    eval_index = None
    if not args.no_decontam:
        cache = args.index_cache or args.data_dir / f"eval_index_n{args.ngram_n}.json"
        eval_index = load_eval_index(settings, n=args.ngram_n, cache_path=cache)
    v2 = args.recipe == "v2"
    multihop = load_musique(settings) + (
        load_twowiki(settings) + load_bioasq(settings)
        if v2
        else load_hotpotqa(settings)
    )
    quotas = dict(_parse_quota(q) for q in args.quota) or None
    pool, stats = build_prompt_pool(
        drtulu_rows=load_drtulu_rows(),
        multihop_questions=multihop,
        holdout_texts=load_rl_holdout_texts(),
        eval_index=eval_index,
        n_drtulu=args.n_drtulu,
        n_multihop=args.n_multihop,
        seed=args.seed,
        ngram_n=args.ngram_n,
        min_overlap=args.min_overlap,
        exclude=[item for path in args.exclude for item in read_items(path)],
        drtulu_subsources=DRTULU_V2_SUBSOURCES if v2 else None,
        min_musique_hops=V2_MIN_MUSIQUE_HOPS if v2 else 0,
        english_only=v2,
        quotas=quotas,
        per_source=args.per_source,
    )
    write_jsonl(pool, args.out)
    print(stats.model_dump_json(indent=2))
    with pl.Config(tbl_rows=50):
        print(summarize(pool))
    print(f"wrote {len(pool)} prompts -> {args.out}")


if __name__ == "__main__":
    main()
