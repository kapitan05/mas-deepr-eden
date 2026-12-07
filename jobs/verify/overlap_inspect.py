"""Write every pool/eval and rl/eval overlap with both texts, for review.

Output (not stdout): OUT/overlaps.jsonl. Stdout: counts only.
Usage: overlap_inspect.py POOL.jsonl OUT_DIR [N]
"""

import json
import sys
from pathlib import Path

from datasets import load_dataset
from mas_deepr.config import Settings  # type: ignore[import-untyped, unused-ignore]

from mas_deepr_eden.data.decontam import EVAL_LOADERS, ngram_hashes, tokenize
from mas_deepr_eden.data.prompt_pool import DRTULU_RL_REPO_ID, rl_holdout_texts


def grams(text: str, n: int) -> set[int]:
    return ngram_hashes(tokenize(text), n)


def main() -> None:
    pool_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    out.mkdir(parents=True, exist_ok=True)
    settings = Settings(data_dir=Path.home() / ".cache" / "mas_deepr_eden" / "data")
    evals = {
        name: [q.prompt for q in load(settings)] for name, load in EVAL_LOADERS.items()
    }
    index: dict[int, list[tuple[str, int]]] = {}
    for name, texts in evals.items():
        for i, text in enumerate(texts):
            for g in grams(text, n):
                index.setdefault(g, []).append((name, i))
    pool = [json.loads(line) for line in pool_path.open()]
    rl_rows = list(load_dataset(DRTULU_RL_REPO_ID, split="train"))
    candidates = [
        ("pool", p["question_id"], p["source"], p["prompt"]) for p in pool
    ] + [
        ("rl", str(i), str(r.get("source") or r.get("dataset") or "?"), t)
        for i, r in enumerate(rl_rows)
        for t in rl_holdout_texts([r])[:1]
    ]
    exact = {
        " ".join(tokenize(t)): (name, i)
        for name, texts in evals.items()
        for i, t in enumerate(texts)
    }
    counts: dict[str, int] = {}
    with (out / "overlaps.jsonl").open("w") as handle:
        for kind, qid, source, text in candidates:
            hit = exact.get(" ".join(tokenize(text)))
            mine = grams(text, n)
            shared: dict[tuple[str, int], int] = {}
            for g in mine:
                for key in index.get(g, []):
                    shared[key] = shared.get(key, 0) + 1
            if not hit and not shared:
                continue
            name, i = hit or max(shared, key=lambda k: shared[k])
            n_shared = shared.get((name, i), 0)
            row = {
                "kind": kind,
                "id": qid,
                "source": source,
                "eval": name,
                "eval_index": i,
                "exact": hit is not None,
                "shared_ngrams": n_shared,
                "frac_of_candidate": round(n_shared / max(len(mine), 1), 3),
                "candidate": text,
                "eval_text": evals[name][i],
                "keys": list(rl_rows[int(qid)].keys()) if kind == "rl" else None,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            key = f"{kind}:{name}:{'exact' if hit else 'ngram'}"
            counts[key] = counts.get(key, 0) + 1
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
