"""One real sample + counts per train/eval dataset (for the data overview).

Public benchmark text only. Prints JSON lines, long fields clipped.
"""

import json
from collections import Counter
from pathlib import Path
from typing import Any

from mas_deepr.config import Settings
from mas_deepr.data import load_hotpotqa, load_musique
from mas_deepr.data.browsecomp import load_browsecomp
from mas_deepr.data.dr_tulu_rl_data import load_dr_tulu_paper_rubrics
from mas_deepr.data.frames import load_frames
from mas_deepr.data.health_bench import load_health_bench
from mas_deepr.data.research_qa import load_research_qa
from mas_deepr.data.research_rubrics import load_research_rubrics


def clip(text: object, n: int = 400) -> str:
    s = str(text or "")
    return s if len(s) <= n else s[:n] + f"... [+{len(s) - n}]"


def show(name: str, questions: list[Any]) -> None:
    q = questions[min(3, len(questions) - 1)]
    rubrics = q.rubrics or []
    weights = Counter(
        "neg" if r.weight < 0 else "pos" for qq in questions for r in (qq.rubrics or [])
    )
    print(
        json.dumps(
            {
                "dataset": name,
                "n": len(questions),
                "splits": dict(Counter(x.split for x in questions)),
                "with_answer": sum(bool(x.answer) for x in questions),
                "with_rubrics": sum(bool(x.rubrics) for x in questions),
                "rubrics_per_q": round(
                    sum(len(x.rubrics or []) for x in questions) / len(questions), 1
                ),
                "rubric_weight_signs": dict(weights),
                "prompt_tokens_approx_mean": round(
                    sum(len(x.prompt.split()) for x in questions) / len(questions)
                ),
                "sample": {
                    "prompt": clip(q.prompt),
                    "answer": clip(q.answer, 200),
                    "rubrics": [
                        {"w": r.weight, "text": clip(getattr(r, "description", r), 160)}
                        for r in rubrics[:4]
                    ],
                    "n_rubrics": len(rubrics),
                },
            }
        )
    )


def main() -> None:
    s = Settings()
    for name, loader in (
        ("frames", load_frames),
        ("research_qa", load_research_qa),
        ("health_bench", load_health_bench),
        ("research_rubrics", load_research_rubrics),
        ("browsecomp", load_browsecomp),
        ("dr_tulu_rl_data(sqa+os)", load_dr_tulu_paper_rubrics),
        ("musique", load_musique),
        ("hotpotqa", load_hotpotqa),
    ):
        try:
            show(name, loader(s))
        except Exception as exc:
            print(
                json.dumps(
                    {"dataset": name, "error": f"{type(exc).__name__}: {exc}"[:300]}
                )
            )

    pool = Path("runs/data/prompts.jsonl")
    if pool.exists():
        rows = [json.loads(line) for line in pool.open()]
        print(
            json.dumps(
                {
                    "dataset": "sft_prompt_pool",
                    "n": len(rows),
                    "by_source_kind": dict(
                        Counter(f"{r['source']}/{r.get('kind')}" for r in rows)
                    ),
                    "with_answer": sum(bool(r.get("answer")) for r in rows),
                }
            )
        )
        seen: set[str] = set()
        for r in rows:
            key = f"{r['source']}/{r.get('kind')}"
            if key in seen:
                continue
            seen.add(key)
            print(
                json.dumps(
                    {
                        "sft_sample": key,
                        "prompt": clip(r["prompt"]),
                        "answer": clip(r.get("answer"), 200),
                        "answer_origin": (r.get("metadata") or {}).get("answer_origin"),
                    }
                )
            )


if __name__ == "__main__":
    main()
