"""Disjoint RL prompt pool for multi-agent GRPO (Milestone 3.1).

Builds two clean, decontaminated, SFT-disjoint pools:

1. **Stage 1 (`stage1`, short-form verifiable):**
   Held-out train questions from MuSiQue (3-4 hop), 2WikiMultiHopQA, HotpotQA,
   and BioASQ — strictly excluding every question used in SFT pools
   (``prompts_v2.jsonl``, ``prompts_think.jsonl``, etc.) and decontaminated
   against all evaluation benchmarks via ``data/decontam.py``.
2. **Stage 2 (`stage2`, 50/50 mixed short + DR-Tulu long-form):**
   Interleaves Stage 1 short-form questions 50/50 with academic/paper long-form
   rubric questions from ``rl-research/dr-tulu-rl-data`` (ScholarQA ``sqa_1k``
   + OpenScholar ``os_0915``, ~1,944 rows; explicitly excludes SearchArena
   ``sa_3k`` open-web rows and any FRAMES/eval duplicates).

Both output JSONLs are stratified-interleaved so ANY prefix slice stays
balanced across sources and answer kinds.

CLI:
    python -m mas_deepr_eden.grpo.prompts build \\
        --out-dir runs/data/rl \\
        --exclude runs/data/prompts_v2.jsonl runs/data/prompts_think.jsonl \\
                  runs/data/eval/indomain.jsonl \\
        --n-short 2000 --n-long 2000 --seed 1

    python -m mas_deepr_eden.grpo.prompts check-reachability \\
        --prompts runs/data/rl/rl_prompts_stage2.jsonl \\
        --mcp-url http://127.0.0.1:8765/mcp --n 100 \\
        --out runs/data/rl/reachability.json
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from mas_deepr_eden.data.decontam import (
    DEFAULT_NGRAM,
    DEFAULT_SHORT_JACCARD,
    EvalIndex,
    build_index,
    check_text,
    decontaminate,
    load_eval_index,
    normalize_text,
)
from mas_deepr_eden.data.prompt_pool import (
    DRTULU_RL_REPO_ID,
    V2_MIN_MUSIQUE_HOPS,
    is_english,
    multihop_items,
    musique_hops,
    source_group,
)
from mas_deepr_eden.sft.preflight import ToolCaller, fastmcp_caller
from mas_deepr_eden.sft.schema import PromptItem, RubricItem

logger = logging.getLogger(__name__)

# Academic / paper sub-sources in rl-research/dr-tulu-rl-data (wiki_paper scope).
# Excludes rl_rag_train_sa_3k_longform_rubrics_adaptive_rubric (SearchArena open-web).
DRTULU_RL_ACADEMIC_SUBSTRINGS: tuple[str, ...] = ("sqa_1k", "os_0915")
DRTULU_RL_SOURCE = "dr_tulu_rl"
# Final thesis benchmarks that MUST be present in the eval decontamination index.
REQUIRED_EVAL_SOURCES: tuple[str, ...] = (
    "frames",
    "research_qa",
    "health_bench",
    "simpleqa",
)
# Safe default below the ~1,892 post-decontam academic rows in dr-tulu-rl-data.
DEFAULT_N_LONG = 1800
DEFAULT_EXCLUDE_NGRAM = 8
DEFAULT_EXCLUDE_MIN_OVERLAP = 0.5


class RLPoolReport(BaseModel):
    """Audit report for the built RL prompt pools (saved alongside JSONLs)."""

    seed: int
    n_stage1: int
    n_stage2: int
    stage2_short: int
    stage2_long: int
    candidates: dict[str, int] = Field(default_factory=dict)
    dropped_subsource: dict[str, int] = Field(default_factory=dict)
    dropped_duplicates: dict[str, int] = Field(default_factory=dict)
    dropped_excluded: dict[str, int] = Field(default_factory=dict)
    dropped_contaminated: dict[str, int] = Field(default_factory=dict)
    dropped_filters: dict[str, int] = Field(default_factory=dict)
    available_by_group: dict[str, int] = Field(default_factory=dict)
    stage1_by_group: dict[str, int] = Field(default_factory=dict)
    stage2_by_group: dict[str, int] = Field(default_factory=dict)
    eval_sources: dict[str, int] = Field(default_factory=dict)
    eval_skipped: dict[str, str] = Field(default_factory=dict)
    excluded_files: dict[str, int] = Field(default_factory=dict)
    stage1_ids_sha256: str = ""
    stage2_ids_sha256: str = ""


def _ids_sha256(items: Iterable[PromptItem]) -> str:
    joined = "\n".join(item.question_id for item in items)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _drtulu_rl_subsource(raw_source: str) -> str:
    lowered = raw_source.lower()
    if "sqa_1k" in lowered or "scholarqa" in lowered:
        return "scholarqa"
    if "os_0915" in lowered or "openscholar" in lowered:
        return "openscholar"
    if "sa_3k" in lowered or "search_arena" in lowered:
        return "search_arena"
    return raw_source or "unknown"


def parse_drtulu_rl_row(
    row: Mapping[str, Any],
    index: int,
    *,
    allowed_substrings: Sequence[str] = DRTULU_RL_ACADEMIC_SUBSTRINGS,
) -> tuple[PromptItem | None, str | None]:
    """Convert one ``rl-research/dr-tulu-rl-data`` row into a ``PromptItem``.

    Returns ``(item, None)`` when kept or ``(None, reason)`` when skipped.
    """
    raw_source = str(row.get("source") or "")
    subsource = _drtulu_rl_subsource(raw_source)
    if allowed_substrings and not any(s in raw_source for s in allowed_substrings):
        return None, f"subsource:{subsource}"

    # Extract user prompt from messages list (or ground_truth query fallback).
    messages = row.get("messages") or []
    prompt = ""
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user":
                prompt = str(msg.get("content") or "").strip()
                break

    raw_gt = row.get("ground_truth")
    gt_obj: dict[str, Any] = {}
    if isinstance(raw_gt, str) and raw_gt.strip():
        try:
            parsed = json.loads(raw_gt)
            if isinstance(parsed, dict):
                gt_obj = parsed
        except json.JSONDecodeError:
            return None, "bad_ground_truth_json"
    elif isinstance(raw_gt, dict):
        gt_obj = raw_gt

    if not prompt:
        prompt = str(gt_obj.get("query") or gt_obj.get("Question") or "").strip()
    if not prompt:
        return None, "empty_prompt"

    raw_rubrics = gt_obj.get("rubrics") or []
    rubrics: list[RubricItem] = []
    titles: list[str] = []
    for r in raw_rubrics:
        if not isinstance(r, dict):
            continue
        desc = str(
            r.get("description") or r.get("rubric_item") or r.get("Ingredient") or ""
        ).strip()
        if not desc:
            continue
        try:
            weight = float(r.get("weight", 1.0))
        except (TypeError, ValueError):
            weight = 1.0
        rubrics.append(RubricItem(criterion=desc, weight=weight))
        titles.append(str(r.get("title") or r.get("Handle") or ""))

    if not rubrics:
        return None, "empty_rubrics"

    qid = f"drtulu-rl-{subsource}-{index:05d}"
    item = PromptItem(
        question_id=qid,
        source=DRTULU_RL_SOURCE,
        prompt=prompt,
        kind="long_form",
        answer=None,
        rubrics=rubrics,
        metadata={
            "drtulu_rl_subsource": subsource,
            "drtulu_rl_raw_source": raw_source,
            "drtulu_rl_index": index,
            "rubric_titles": titles,
        },
    )
    return item, None


def rl_group(item: PromptItem) -> str:
    """Group key for RL prompt sampling and reporting."""
    if item.source == DRTULU_RL_SOURCE:
        sub = item.metadata.get("drtulu_rl_subsource")
        return f"{DRTULU_RL_SOURCE}/{sub}" if sub else DRTULU_RL_SOURCE
    return source_group(item)


def load_exclusions(paths: Sequence[Path]) -> tuple[set[str], set[str], dict[str, int]]:
    """Read ``(question_ids, normalized_prompts, file_counts)`` from JSONL files.

    Raises ``FileNotFoundError`` if any explicitly provided path is missing
    (never silently treats a missing exclude file as empty).
    """
    ids: set[str] = set()
    norms: set[str] = set()
    counts: dict[str, int] = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"exclude file not found: {path}")
        n = 0
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                qid = row.get("question_id")
                if qid:
                    ids.add(str(qid))
                prompt = row.get("prompt")
                if isinstance(prompt, str) and prompt.strip():
                    norms.add(normalize_text(prompt))
                n += 1
        counts[path.name] = n
    return ids, norms, counts


def interleave_groups(
    grouped: Mapping[str, Sequence[PromptItem]],
    *,
    seed: int = 0,
) -> list[PromptItem]:
    """Stratified interleaving so every prefix matches the group mix."""
    rng = random.Random(seed)
    positioned: list[tuple[float, str, int, PromptItem]] = []
    for group in sorted(grouped):
        items = list(grouped[group])
        rng.shuffle(items)
        n = len(items)
        for k, item in enumerate(items):
            positioned.append(((k + 0.5) / n, group, k, item))
    positioned.sort(key=lambda t: (t[0], t[1], t[2]))
    return [item for _, _, _, item in positioned]


def interleave_short_long(
    short_items: Sequence[PromptItem],
    long_items: Sequence[PromptItem],
    *,
    short_ratio: float = 0.5,
) -> list[PromptItem]:
    """Interleave short and long pools cleanly at ``short_ratio`` (default 50/50)."""
    if not short_items:
        return list(long_items)
    if not long_items:
        return list(short_items)
    ratio = max(0.05, min(0.95, short_ratio))
    # Cap larger side to preserve exact ratio while using as much data as possible.
    max_total = int(min(len(short_items) / ratio, len(long_items) / (1.0 - ratio)))
    n_short = min(len(short_items), max(1, round(max_total * ratio)))
    n_long = min(len(long_items), max(1, max_total - n_short))
    s_slice = list(short_items[:n_short])
    l_slice = list(long_items[:n_long])

    positioned: list[tuple[float, int, PromptItem]] = []
    for k, item in enumerate(s_slice):
        positioned.append(((k + 0.5) / len(s_slice), 0, item))
    for k, item in enumerate(l_slice):
        positioned.append(((k + 0.5) / len(l_slice), 1, item))
    positioned.sort(key=lambda t: (t[0], t[1]))
    return [item for _, _, item in positioned]


def build_rl_pools(
    *,
    short_candidates: Sequence[PromptItem],
    long_candidates: Sequence[PromptItem],
    eval_index: EvalIndex,
    exclude_ids: set[str] | None = None,
    exclude_norms: set[str] | None = None,
    excluded_file_counts: Mapping[str, int] | None = None,
    n_short: int = 2000,
    n_long: int = DEFAULT_N_LONG,
    short_ratio_stage2: float = 0.5,
    min_musique_hops: int = V2_MIN_MUSIQUE_HOPS,
    exclude_ngram: int = DEFAULT_EXCLUDE_NGRAM,
    exclude_min_overlap: float = DEFAULT_EXCLUDE_MIN_OVERLAP,
    english_only: bool = True,
    seed: int = 1,
) -> tuple[list[PromptItem], list[PromptItem], RLPoolReport]:
    """Pure, deterministic RL pool construction for Stage 1 & Stage 2."""
    ex_ids = exclude_ids or set()
    ex_norms = exclude_norms or set()
    exclude_index = (
        build_index({"excluded": ex_norms}, n=exclude_ngram) if ex_norms else None
    )

    all_candidates = list(short_candidates) + list(long_candidates)
    cand_counts = Counter(rl_group(item) for item in all_candidates)

    # 1. Dedupe by normalized prompt.
    seen_norms: set[str] = set()
    deduped: list[PromptItem] = []
    dup_counts: Counter[str] = Counter()
    for item in all_candidates:
        norm = normalize_text(item.prompt)
        if not norm or norm in seen_norms:
            dup_counts[rl_group(item)] += 1
            continue
        seen_norms.add(norm)
        deduped.append(item)

    # 2. Exclude SFT / eval-in-domain questions (by id, exact text, OR n-gram overlap).
    after_exclude: list[PromptItem] = []
    excl_counts: Counter[str] = Counter()
    for item in deduped:
        norm = normalize_text(item.prompt)
        if item.question_id in ex_ids or norm in ex_norms:
            excl_counts[rl_group(item)] += 1
            continue
        if (
            exclude_index is not None
            and check_text(
                item.prompt,
                exclude_index,
                min_overlap=exclude_min_overlap,
                short_jaccard=DEFAULT_SHORT_JACCARD,
            ).contaminated
        ):
            excl_counts[rl_group(item)] += 1
            continue
        after_exclude.append(item)

    # 3. Decontaminate against eval benchmarks.
    clean, contam_hits = decontaminate(after_exclude, eval_index)
    contam_counts: Counter[str] = Counter()
    for item, res in contam_hits:
        contam_counts[f"{rl_group(item)}->{res.source}"] += 1

    # 4. Quality/scope filters (English, MuSiQue hop floor, non-empty target).
    filtered: list[PromptItem] = []
    filter_counts: Counter[str] = Counter()
    for item in clean:
        grp = rl_group(item)
        if english_only and not is_english(item.prompt):
            filter_counts[f"non_english:{grp}"] += 1
            continue
        hops = musique_hops(item.question_id)
        if hops is not None and hops < min_musique_hops:
            filter_counts[f"hops:{grp}"] += 1
            continue
        if item.kind == "short_form" and not (item.answer or "").strip():
            filter_counts[f"missing_answer:{grp}"] += 1
            continue
        if item.kind == "long_form" and not item.rubrics:
            filter_counts[f"missing_rubrics:{grp}"] += 1
            continue
        filtered.append(item)

    avail_counts = Counter(rl_group(item) for item in filtered)

    short_by_group: dict[str, list[PromptItem]] = defaultdict(list)
    long_by_group: dict[str, list[PromptItem]] = defaultdict(list)
    for item in filtered:
        if item.kind == "short_form":
            short_by_group[rl_group(item)].append(item)
        else:
            long_by_group[rl_group(item)].append(item)

    # Balanced sampling across short groups and across long groups.
    short_interleaved = interleave_groups(short_by_group, seed=seed)[:n_short]
    long_interleaved = interleave_groups(long_by_group, seed=seed + 17)[:n_long]

    stage1 = list(short_interleaved)
    stage2 = interleave_short_long(
        short_interleaved, long_interleaved, short_ratio=short_ratio_stage2
    )

    report = RLPoolReport(
        seed=seed,
        n_stage1=len(stage1),
        n_stage2=len(stage2),
        stage2_short=sum(1 for x in stage2 if x.kind == "short_form"),
        stage2_long=sum(1 for x in stage2 if x.kind == "long_form"),
        candidates=dict(sorted(cand_counts.items())),
        dropped_duplicates=dict(sorted(dup_counts.items())),
        dropped_excluded=dict(sorted(excl_counts.items())),
        dropped_contaminated=dict(sorted(contam_counts.items())),
        dropped_filters=dict(sorted(filter_counts.items())),
        available_by_group=dict(sorted(avail_counts.items())),
        stage1_by_group=dict(sorted(Counter(rl_group(x) for x in stage1).items())),
        stage2_by_group=dict(sorted(Counter(rl_group(x) for x in stage2).items())),
        eval_sources=dict(sorted(eval_index.sources.items())),
        eval_skipped=dict(sorted(eval_index.skipped.items())),
        excluded_files=dict(excluded_file_counts or {}),
        stage1_ids_sha256=_ids_sha256(stage1),
        stage2_ids_sha256=_ids_sha256(stage2),
    )
    return stage1, stage2, report


def load_drtulu_rl_long_candidates(
    *,
    repo_id: str = DRTULU_RL_REPO_ID,
    allowed_substrings: Sequence[str] = DRTULU_RL_ACADEMIC_SUBSTRINGS,
) -> tuple[list[PromptItem], dict[str, int]]:
    """Load academic/paper long-form prompts from ``rl-research/dr-tulu-rl-data``."""
    from datasets import load_dataset

    ds = load_dataset(repo_id, split="train")
    items: list[PromptItem] = []
    dropped: Counter[str] = Counter()
    for idx, row in enumerate(ds):
        item, reason = parse_drtulu_rl_row(
            row, idx, allowed_substrings=allowed_substrings
        )
        if item is None:
            dropped[reason or "unknown"] += 1
        else:
            items.append(item)
    return items, dict(sorted(dropped.items()))


def load_short_rl_candidates(
    *,
    include_hotpotqa: bool = True,
) -> list[PromptItem]:
    """Load short-form multi-hop + biomedical train candidates."""
    from mas_deepr.config import Settings  # type: ignore[import-untyped, unused-ignore]
    from mas_deepr.data import (  # type: ignore[import-untyped, unused-ignore]
        load_hotpotqa,
        load_musique,
    )

    from mas_deepr_eden.data.extra_sources import load_bioasq, load_twowiki

    settings = Settings()
    questions = [
        *load_musique(settings),
        *load_twowiki(settings),
        *load_bioasq(settings),
        *(load_hotpotqa(settings) if include_hotpotqa else []),
    ]
    return multihop_items(questions)


def write_prompt_jsonl(path: Path, items: Sequence[PromptItem]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(item.model_dump_json() + "\n")
    tmp.replace(path)


def _has_search_hit(result: object) -> bool:
    """True when an MCP academic search result returned at least one paper hit."""
    if result is None:
        return False
    if isinstance(result, str):
        text = result.strip()
        if not text or text in ("[]", "{}", "null", '""'):
            return False
        if text.startswith(("[mcp_call_failed", "[fetch_failed")):
            return False
        return '"url"' in text or "http://" in text or "https://" in text
    if isinstance(result, list):
        return len(result) > 0
    if isinstance(result, dict):
        if result.get("error"):
            return False
        for key in ("results", "papers", "data", "items"):
            val = result.get(key)
            if isinstance(val, list):
                return len(val) > 0
        return bool(result.get("url") or result.get("doi"))
    return False


async def check_reachability(
    prompts_path: Path,
    *,
    mcp_url: str,
    n: int = 100,
    seed: int = 0,
    concurrency: int = 8,
    caller: ToolCaller | None = None,
) -> dict[str, Any]:
    """Probe ``n`` long-form prompts against live MCP academic search tools.

    Uses ``fastmcp_caller(mcp_url)`` (proper MCP ``initialize`` + session ID)
    by default so HTTP MCP servers accept tool calls instead of returning 400.
    """
    rows = [
        PromptItem.model_validate_json(line)
        for line in prompts_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    long_rows = [r for r in rows if r.kind == "long_form"]
    rng = random.Random(seed)
    sample = rng.sample(long_rows, min(n, len(long_rows)))

    call = caller or fastmcp_caller(mcp_url)
    sem = asyncio.Semaphore(max(1, concurrency))
    hits_by_group: Counter[str] = Counter()
    total_by_group: Counter[str] = Counter()
    errors = 0

    async def _probe_one(item: PromptItem) -> None:
        nonlocal errors
        grp = rl_group(item)
        total_by_group[grp] += 1
        query = " ".join(item.prompt.split()[:14])
        async with sem:
            try:
                res = await asyncio.wait_for(
                    call(
                        "semantic_scholar_search",
                        {"query": query, "max_results": 3},
                    ),
                    timeout=30.0,
                )
            except Exception:
                errors += 1
                return
            if isinstance(res, str) and res.strip().startswith(
                ("[mcp_call_failed", "[fetch_failed")
            ):
                errors += 1
                return
            if _has_search_hit(res):
                hits_by_group[grp] += 1

    await asyncio.gather(*[_probe_one(item) for item in sample])

    total = sum(total_by_group.values())
    total_hits = sum(hits_by_group.values())
    return {
        "n_probed": total,
        "hits": total_hits,
        "reachable_pct": round(100.0 * total_hits / total, 2) if total else 0.0,
        "errors": errors,
        "by_group": {
            g: {
                "probed": total_by_group[g],
                "hits": hits_by_group[g],
                "reachable_pct": round(100.0 * hits_by_group[g] / total_by_group[g], 2),
            }
            for g in sorted(total_by_group)
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build disjoint Stage 1 & Stage 2 RL pools")
    p_build.add_argument("--out-dir", type=Path, required=True)
    p_build.add_argument("--exclude", type=Path, nargs="*", default=[])
    p_build.add_argument("--n-short", type=int, default=2000)
    p_build.add_argument("--n-long", type=int, default=DEFAULT_N_LONG)
    p_build.add_argument("--short-ratio-stage2", type=float, default=0.5)
    p_build.add_argument("--min-musique-hops", type=int, default=V2_MIN_MUSIQUE_HOPS)
    p_build.add_argument("--exclude-ngram", type=int, default=DEFAULT_EXCLUDE_NGRAM)
    p_build.add_argument(
        "--exclude-min-overlap", type=float, default=DEFAULT_EXCLUDE_MIN_OVERLAP
    )
    p_build.add_argument("--no-hotpotqa", action="store_true")
    p_build.add_argument("--seed", type=int, default=1)
    p_build.add_argument("--ngram", type=int, default=DEFAULT_NGRAM)
    p_build.add_argument("--eval-index-cache", type=Path, default=None)

    p_reach = sub.add_parser(
        "check-reachability",
        help="Probe academic search reachability for long-form RL prompts",
    )
    p_reach.add_argument("--prompts", type=Path, required=True)
    p_reach.add_argument("--mcp-url", required=True)
    p_reach.add_argument("--n", type=int, default=100)
    p_reach.add_argument("--seed", type=int, default=0)
    p_reach.add_argument("--concurrency", type=int, default=8)
    p_reach.add_argument("--out", type=Path, default=None)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if args.cmd == "check-reachability":
        res = asyncio.run(
            check_reachability(
                args.prompts,
                mcp_url=args.mcp_url,
                n=args.n,
                seed=args.seed,
                concurrency=args.concurrency,
            )
        )
        text = json.dumps(res, indent=1)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0

    from mas_deepr.config import Settings  # type: ignore[import-untyped, unused-ignore]

    ex_ids, ex_norms, ex_counts = load_exclusions(args.exclude)
    eval_index = load_eval_index(
        Settings(),
        n=args.ngram,
        cache_path=args.eval_index_cache,
        strict_sources=REQUIRED_EVAL_SOURCES,
    )

    short_cands = load_short_rl_candidates(include_hotpotqa=not args.no_hotpotqa)
    long_cands, dropped_sub = load_drtulu_rl_long_candidates()
    stage1, stage2, report = build_rl_pools(
        short_candidates=short_cands,
        long_candidates=long_cands,
        eval_index=eval_index,
        exclude_ids=ex_ids,
        exclude_norms=ex_norms,
        excluded_file_counts=ex_counts,
        n_short=args.n_short,
        n_long=args.n_long,
        short_ratio_stage2=args.short_ratio_stage2,
        min_musique_hops=args.min_musique_hops,
        exclude_ngram=args.exclude_ngram,
        exclude_min_overlap=args.exclude_min_overlap,
        seed=args.seed,
    )
    report.dropped_subsource = dropped_sub

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    write_prompt_jsonl(out_dir / "rl_prompts_stage1.jsonl", stage1)
    write_prompt_jsonl(out_dir / "rl_prompts_stage2.jsonl", stage2)
    (out_dir / "rl_prompts.report.json").write_text(
        report.model_dump_json(indent=1) + "\n", encoding="utf-8"
    )
    print(report.model_dump_json(indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
