"""Small tests during training: 100 questions of each final benchmark per saved
model (jobs/sft/track_final.sh writes evals/step-N/track/<bench>/). Scores come
from per_question.jsonl; the base model is scored on the same questions, taken
from its full benchmark runs."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mas_deepr_eden.thesis.final import BENCHES, bootstrap_ci, question_scores

Row = dict[str, Any]
_STEP = re.compile(r"^step-(\d+)$")


def _score(scores: Mapping[str, float]) -> Row:
    values = list(scores.values())
    return {
        "score": sum(values) / len(values),
        "n": len(values),
        "ci95": bootstrap_ci(values),
    }


def tracking_rows(
    run_dir: Path, base_dir: Path, epochs: Mapping[int, float]
) -> list[Row]:
    """One row per tested model, step 0 = the base model on the same questions.
    Only finished benchmarks (results.json) count."""
    rows: list[Row] = []
    asked: dict[str, set[str]] = {}
    found = (
        (int(m[1]), d)
        for d in (run_dir / "evals").glob("step-*")
        if (m := _STEP.match(d.name))
    )
    for step, d in sorted(found):
        benches: Row = {}
        for bench in BENCHES:
            place = d / "track" / bench
            scores = question_scores(place / "per_question.jsonl")
            if scores and (place / "results.json").exists():
                benches[bench] = _score(scores)
                asked.setdefault(bench, set()).update(scores)
        if benches:
            rows.append({"step": step, "epoch": epochs.get(step), "benches": benches})
    base: Row = {}
    for bench, ids in asked.items():
        scores = question_scores(base_dir / bench / "per_question.jsonl")
        same = {q: s for q, s in scores.items() if q in ids}
        if len(same) == len(ids):
            base[bench] = _score(same)
    if base:
        rows.insert(0, {"step": 0, "epoch": 0.0, "benches": base})
    return rows
