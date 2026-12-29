"""Prompt pool for the 8B thinking SFT data (teacher Qwen3-235B-Thinking).

A seeded, stratified subset of the v2 pool (``runs/data/prompts_v2.jsonl``),
so the thinking data covers the same questions the non-thinking teacher saw
and the in-domain tracking set stays held out. Stages:

    exclude   drop question ids listed in ``--exclude`` files (in-domain eval
              set, its near-duplicates, the GRPO pool): never generated
    tiers     per question, from the v2 filter verdicts (``--verdicts``):
              ``kept`` (v2 trajectory passed the filter), ``rejected`` (it
              did not), ``unseen`` (no verdict, e.g. generation failed)
    quotas    ``--quota GROUP=N`` per source group (DR-Tulu items split by
              sub-source, as in ``prompt_pool.source_group``). Within a group
              ``hard_fraction`` of N comes from rejected/unseen questions
              (harder: room for the thinking teacher to do better), the rest
              from kept ones (high yield); a short tier is filled from the
              other one
    all-kept  ``--all-kept``: instead of quotas, EVERY question the v2 filter kept
              (after exclusions), i.e. exactly the questions the 4B SFT run
              trained and validated on; no rejected/unseen ones (decided
              2026-12-27: same questions as 4B, comparable runs)
    all-hard  ``--all-hard``: every rejected/unseen question (after exclusions):
              the rest of the v2 pool, generated later as backlog (user,
              2026-12-27: eventually all 14,720 v2 questions)
    order     interleaved by group: item k of a group with n picks sits at
              (k + 0.5) / n, so ANY prefix of the file is stratified too.
              generate.py works through the file in order, so a run cut short
              (``--set limit=N`` or time) still yields a balanced dataset

Output rows are the v2 ``PromptItem`` rows unchanged except
``metadata["think_pool"] = {"tier", "v2_reason"}`` (yield by tier later).
A report (``<out>.report.json``) records inputs (sha256), seed, quotas,
counts per group x tier and the sha256 of the ordered question ids.

    python -m mas_deepr_eden.data.think_pool --prompts runs/data/prompts_v2.jsonl \\
        --verdicts runs/gen/v2/filtered.verdicts.jsonl \\
        --exclude runs/data/eval/indomain.jsonl runs/data/rl_prompts.jsonl \\
        --out runs/data/prompts_think.jsonl [--all-kept]
"""

import argparse
import hashlib
import json
import logging
import random
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from mas_deepr_eden.sft.schema import PromptItem

logger = logging.getLogger(__name__)

Tier = Literal["kept", "rejected", "unseen"]
TIERS: tuple[Tier, ...] = ("kept", "rejected", "unseen")
DRTULU_SOURCE = "dr_tulu_sft"
# 6000 questions: DR-Tulu's long-form core (OpenScholar) 40 %, the rest
# multi-hop / biomedical / entity short-form. v2 kept-question counts per group
# (2026-12-26): openscholar 3459, 2wiki 1587, bioasq 887, musique 737, popqa 520.
DEFAULT_QUOTAS: dict[str, int] = {
    f"{DRTULU_SOURCE}/openscholar": 2400,
    "musique": 1000,
    "2wiki": 1000,
    "bioasq": 1000,
    f"{DRTULU_SOURCE}/popqa_tydiqa_en": 600,
}
DEFAULT_HARD_FRACTION = 0.2
DEFAULT_SEED = 0


class Verdict(BaseModel):
    """The fields of one v2 filter verdict row (``filtered.verdicts.jsonl``)."""

    question_id: str
    kept: bool
    reason: str | None = None


class PoolReport(BaseModel):
    """Everything needed to reproduce and audit the pool."""

    n: int
    seed: int
    mode: Literal["quotas", "all_kept", "all_hard"] = "quotas"
    hard_fraction: float
    quotas: dict[str, int]
    inputs: dict[str, str]  # file name -> sha256
    excluded: dict[str, int] = Field(default_factory=dict)  # file name -> ids hit
    available: dict[str, dict[str, int]] = Field(default_factory=dict)
    picked: dict[str, dict[str, int]] = Field(default_factory=dict)
    short: dict[str, int] = Field(default_factory=dict)  # group -> missing picks
    duplicates_dropped: list[str] = Field(default_factory=list)  # later rows of an id
    ids_sha256: str = ""


def source_group(item: PromptItem) -> str:
    """Same grouping as ``prompt_pool.source_group`` (DR-Tulu by sub-source)."""
    if item.source == DRTULU_SOURCE:
        sub = item.metadata.get("drtulu_source")
        return f"{DRTULU_SOURCE}/{sub}" if sub else DRTULU_SOURCE
    return item.source


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ids_sha256(ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def read_prompts(path: Path) -> list[PromptItem]:
    with path.open(encoding="utf-8") as f:
        return [PromptItem.model_validate_json(line) for line in f if line.strip()]


def read_ids(path: Path) -> set[str]:
    """``question_id`` of every row of a JSONL file."""
    ids: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ids.add(str(json.loads(line)["question_id"]))
    return ids


def read_verdicts(path: Path) -> dict[str, Verdict]:
    """One verdict per question (sample 0; a later row for a question wins)."""
    out: dict[str, Verdict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                v = Verdict.model_validate_json(line)
                out[v.question_id] = v
    return out


def tier_of(qid: str, verdicts: Mapping[str, Verdict]) -> tuple[Tier, str | None]:
    v = verdicts.get(qid)
    if v is None:
        return "unseen", None
    return ("kept", None) if v.kept else ("rejected", v.reason)


def pick_group(
    kept: Sequence[PromptItem],
    hard: Sequence[PromptItem],
    n: int,
    hard_fraction: float,
    rng: random.Random,
) -> list[PromptItem]:
    """n items: round(n * hard_fraction) from ``hard``, the rest from ``kept``;
    a short side is filled from the other. Returned in random order."""
    kept_s = list(kept)
    hard_s = list(hard)
    rng.shuffle(kept_s)
    rng.shuffle(hard_s)
    want_hard = min(round(n * hard_fraction), len(hard_s))
    want_kept = min(n - want_hard, len(kept_s))
    want_hard = min(n - want_kept, len(hard_s))  # kept short -> more hard
    picks = kept_s[:want_kept] + hard_s[:want_hard]
    rng.shuffle(picks)
    return picks


def interleave(groups: Mapping[str, Sequence[PromptItem]]) -> list[PromptItem]:
    """Item k of a group with n items at (k + 0.5) / n: every prefix stratified."""
    keyed = [
        ((k + 0.5) / len(items), name, k, item)
        for name, items in groups.items()
        for k, item in enumerate(items)
    ]
    keyed.sort(key=lambda x: (x[0], x[1], x[2]))
    return [x[3] for x in keyed]


def build_pool(
    items: Sequence[PromptItem],
    verdicts: Mapping[str, Verdict],
    excludes: Mapping[str, set[str]],
    quotas: Mapping[str, int],
    *,
    hard_fraction: float = DEFAULT_HARD_FRACTION,
    seed: int = DEFAULT_SEED,
    take_all: Literal["kept", "hard"] | None = None,
) -> tuple[list[PromptItem], PoolReport]:
    """The ordered pool + its report (inputs left for the caller to fill).

    ``take_all``: ``quotas`` must be empty; every group gets all its kept
    (``hard_fraction`` 0) or all its rejected + unseen (1) questions; the
    quotas used land in the report."""
    if take_all is not None:
        if quotas:
            raise ValueError("take_all takes no quotas")
        if not verdicts:
            raise ValueError("take_all needs the v2 verdicts")
        hard_fraction = 0.0 if take_all == "kept" else 1.0
    if not 0.0 <= hard_fraction <= 1.0:
        raise ValueError(f"hard_fraction must be in [0, 1], got {hard_fraction}")
    # generation keys everything by question_id: keep the first row of an id
    # (v2 has one BioASQ id with two prompt wordings; v2 generated the first)
    seen: set[str] = set()
    unique: list[PromptItem] = []
    dups: list[str] = []
    for it in items:
        if it.question_id in seen:
            dups.append(it.question_id)
            continue
        seen.add(it.question_id)
        unique.append(it)
    if dups:
        logger.warning("%d duplicate question_id rows dropped: %s", len(dups), dups[:5])
    items = unique
    known = {source_group(it) for it in items}
    unknown = sorted(set(quotas) - known)
    if unknown:
        raise ValueError(f"quota for unknown groups {unknown}; known: {sorted(known)}")
    report = PoolReport(
        n=0,
        seed=seed,
        mode=(
            "quotas"
            if take_all is None
            else "all_kept"
            if take_all == "kept"
            else "all_hard"
        ),
        hard_fraction=hard_fraction,
        quotas=dict(quotas),
        inputs={},
        duplicates_dropped=sorted(set(dups)),
    )
    excluded_ids: set[str] = set()
    for name, ids in excludes.items():
        report.excluded[name] = len(ids & seen)
        excluded_ids |= ids
    by_group: dict[str, dict[Tier, list[PromptItem]]] = {}
    for it in items:
        if it.question_id in excluded_ids:
            continue
        g = source_group(it)
        if g not in quotas and take_all is None:
            continue
        tier, reason = tier_of(it.question_id, verdicts)
        meta = dict(it.metadata)
        meta["think_pool"] = {"tier": tier, "v2_reason": reason}
        tagged = it.model_copy(update={"metadata": meta})
        by_group.setdefault(g, {t: [] for t in TIERS})[tier].append(tagged)
    if take_all is not None:
        quotas = {
            g: len(tiers["kept"])
            if take_all == "kept"
            else len(tiers["rejected"]) + len(tiers["unseen"])
            for g, tiers in by_group.items()
        }
        quotas = {g: n for g, n in quotas.items() if n}
        report.quotas = dict(quotas)
    rng = random.Random(seed)
    picked: dict[str, list[PromptItem]] = {}
    for g in sorted(quotas):  # sorted: seeded-deterministic
        tiers = by_group.get(g, {t: [] for t in TIERS})
        report.available[g] = {t: len(tiers[t]) for t in TIERS}
        hard = tiers["rejected"] + tiers["unseen"]
        picks = pick_group(tiers["kept"], hard, quotas[g], hard_fraction, rng)
        if len(picks) < quotas[g]:
            report.short[g] = quotas[g] - len(picks)
            logger.warning("group %s: %d of %d available", g, len(picks), quotas[g])
        report.picked[g] = dict(
            Counter(p.metadata["think_pool"]["tier"] for p in picks)
        )
        picked[g] = picks
    pool = interleave(picked)
    report.n = len(pool)
    report.ids_sha256 = ids_sha256(it.question_id for it in pool)
    return pool, report


def write_pool(pool: Sequence[PromptItem], report: PoolReport, out: Path) -> Path:
    """Atomic writes: the pool, then the report (the report means complete)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    rep = out.with_name(out.name + ".report.json")
    rep.unlink(missing_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for it in pool:
            f.write(it.model_dump_json() + "\n")
    tmp.replace(out)
    rtmp = rep.with_name(rep.name + ".tmp")
    rtmp.write_text(report.model_dump_json(indent=1) + "\n", encoding="utf-8")
    rtmp.replace(rep)
    return rep


def _parse_quota(raw: str) -> tuple[str, int]:
    group, sep, n = raw.rpartition("=")
    if not sep or not group or not n.isdigit():
        raise argparse.ArgumentTypeError(f"--quota GROUP=N expected, got {raw!r}")
    return group, int(n)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--prompts", type=Path, required=True, help="v2 pool JSONL")
    p.add_argument("--verdicts", type=Path, help="v2 filtered.verdicts.jsonl")
    p.add_argument("--exclude", type=Path, nargs="*", default=[])
    p.add_argument("--quota", type=_parse_quota, action="append", default=[])
    p.add_argument("--hard-fraction", type=float, default=DEFAULT_HARD_FRACTION)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--all-kept",
        action="store_true",
        help="every v2-kept question (after exclusions); no quotas, no hard tier",
    )
    mode.add_argument(
        "--all-hard",
        action="store_true",
        help="every rejected/unseen v2 question (after exclusions); no quotas",
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    a = _parse_args(argv)
    take_all: Literal["kept", "hard"] | None = (
        "kept" if a.all_kept else "hard" if a.all_hard else None
    )
    if take_all and a.quota:
        print(f"--all-{take_all} takes no --quota", file=sys.stderr)
        return 2
    if take_all and not a.verdicts:
        print(f"--all-{take_all} needs --verdicts", file=sys.stderr)
        return 2
    quotas: dict[str, int] = (
        {} if take_all else dict(a.quota) if a.quota else dict(DEFAULT_QUOTAS)
    )
    items = read_prompts(a.prompts)
    verdicts = read_verdicts(a.verdicts) if a.verdicts else {}
    excludes = {p.name: read_ids(p) for p in a.exclude if p.is_file()}
    missing = [str(p) for p in a.exclude if not p.is_file()]
    if missing:  # a typo must not silently leak eval questions into training
        print(f"exclude file(s) missing: {missing}", file=sys.stderr)
        return 2
    pool, report = build_pool(
        items,
        verdicts,
        excludes,
        quotas,
        hard_fraction=a.hard_fraction,
        seed=a.seed,
        take_all=take_all,
    )
    inputs = [a.prompts, *([a.verdicts] if a.verdicts else []), *a.exclude]
    report.inputs = {p.name: file_sha256(p) for p in inputs}
    rep = write_pool(pool, report, a.out)
    print(
        json.dumps(
            {
                "out": str(a.out),
                "n": report.n,
                "mode": report.mode,
                "picked": report.picked,
                "short": report.short,
                "report": str(rep),
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
