"""Counts only (no eval text printed): benchmark overlap and token lengths."""

import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from mas_deepr.config import Settings  # type: ignore[import-untyped, unused-ignore]
from transformers import AutoTokenizer

from mas_deepr_eden.data.decontam import (
    EVAL_LOADERS,
    build_index,
    check_text,
    normalize_text,
)
from mas_deepr_eden.data.prompt_pool import load_rl_holdout_texts


def unique(texts: list[str]) -> list[str]:
    return list({normalize_text(t): t for t in texts if normalize_text(t)}.values())


def overlap(a: list[str], b: list[str], n: int) -> tuple[int, int]:
    """(exact, n-gram only) count of texts in ``a`` that match ``b``."""
    index = build_index({"b": b}, n=n)
    reasons = [check_text(t, index).reason for t in a]
    return reasons.count("exact"), reasons.count("ngram")


def pct(xs: list[int]) -> str:
    s = sorted(xs)
    q = lambda p: s[min(len(s) - 1, int(p * len(s)))]  # noqa: E731
    over = " ".join(
        f">{k // 1000}k={100 * sum(x > k for x in s) / len(s):.0f}%"
        for k in (6000, 16000, 24576)
    )
    return f"n={len(s)} p50={q(0.5)} p90={q(0.9)} p99={q(0.99)} max={s[-1]} {over}"


def main() -> None:
    repo = Path(sys.argv[1])
    settings = Settings(data_dir=Path.home() / ".cache" / "mas_deepr_eden" / "data")
    sets: dict[str, list[str]] = {}
    for name, load in EVAL_LOADERS.items():
        raw = [q.prompt for q in load(settings)]
        sets[name] = unique(raw)
        print(f"EVAL {name}: n={len(raw)} internal_dups={len(raw) - len(sets[name])}")
    for a, b in combinations(sets, 2):
        e, g = overlap(sets[a], sets[b], 13)
        if e or g:
            print(f"EVAL-EVAL {a} vs {b}: exact={e} ngram13={g}")
    evals = [t for s in sets.values() for t in s]
    pool = [
        json.loads(line)["prompt"]
        for line in (repo / "runs/data/prompts.jsonl").read_text().splitlines()
    ]
    rl = unique(load_rl_holdout_texts())
    print(f"SIZES sft_pool={len(pool)} unique={len(unique(pool))} rl_unique={len(rl)}")
    for n in (13, 8):
        for label, a, b in (
            ("sft_pool vs eval", pool, evals),
            ("rl_data vs eval", rl, evals),
            ("sft_pool vs rl_data", pool, rl),
        ):
            e, g = overlap(a, b, n)
            print(f"OVERLAP n={n} {label}: exact={e} ngram={g} of {len(a)}")
    for name, a in (("rl_data", rl),):
        for ev, b in sets.items():
            e, g = overlap(a, b, 13)
            if e or g:
                print(f"DETAIL {name} vs {ev}: exact={e} ngram13={g}")

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    tokens: dict[str, list[int]] = defaultdict(list)
    for line in (repo / "runs/gen/v1/telemetry/llm_calls.jsonl").open():
        row = json.loads(line)
        if row.get("input_tokens"):
            tokens[f"call_input {row['role']}"].append(row["input_tokens"])
    for path in (repo / "runs/gen/v1").glob("records-*.jsonl"):
        for line in path.open():
            row = json.loads(line)
            ids = tokenizer.apply_chat_template(
                row["messages"],
                tools=row["tools"] or None,
                tokenize=True,
                return_dict=False,
            )
            tokens[f"record {row['role']}"].append(len(ids))
    for key in sorted(tokens):
        print(f"TOKENS {key}: {pct(tokens[key])}")


if __name__ == "__main__":
    main()
