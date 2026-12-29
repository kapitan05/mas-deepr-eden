"""Final-benchmark tables for the thesis: per model x bench headline metrics,
a failure breakdown from ``per_question.jsonl``, and paired comparisons of each
model against the base model on the same questions.

Input: ``<eval_root>/<model>/<bench>/{results.json, per_question.jsonl}`` as
written by ``mas_deepr_eden.sft.eval_final grade``. Read-only. Smoke labels
(``smoke-*``) are skipped. Single runs: the 95% intervals are bootstrap over
questions (percentile, fixed seed). They show how much a score depends on which
questions were asked, not how much a second run would differ.
"""

import json
import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

Row = dict[str, Any]
BENCHES = ("frames", "research_qa", "healthbench", "simpleqa", "sqav2")
SQAV2_METRICS = (
    "ingredient_recall",
    "answer_precision",
    "citation_precision",
    "citation_recall",
)
GRADED_SHORT = ("frames", "simpleqa")  # A correct / B incorrect / C not attempted
TOOL_BUCKETS = (
    (0, 0, "0"),
    (1, 2, "1-2"),
    (3, 5, "3-5"),
    (6, 9, "6-9"),
    (10, 10**9, "10+"),
)
CORRECT_AT = 0.5  # short-form: score >= this counts as correct (scores are 0/1)
RUBRIC_TIE = 0.05  # long-form: |a - b| below this per question is a tie
BOOTSTRAP = 2000  # resamples for the 95% intervals


def _rows(path: Path) -> list[Row]:
    out: list[Row] = []
    try:
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and "question_id" in row:
                    out.append(row)
    except OSError:
        return []
    return out


def _calls(path: Path) -> list[Row]:
    """A telemetry log (one JSON object per line); [] when it is not there."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out: list[Row] = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            out.append(row)
    return out


def usage(rows: Sequence[Row], telemetry: Path) -> Row:
    """Means per question. Model calls, tokens and the tool names come from the
    run's own logs, so published answers of other systems do not have them."""
    n = len(rows)
    if not n:
        return {}
    out: Row = {
        "tool_calls": _mean(_num(r.get("n_tool_calls")) or 0.0 for r in rows),
        "answer_chars": _mean(_num(r.get("answer_chars")) or 0.0 for r in rows),
    }
    llm = _calls(telemetry / "llm_calls.jsonl")
    if llm:
        out["model_calls"] = round(len(llm) / n, 2)
        for key, field in (("written", "output_tokens"), ("read", "input_tokens")):
            total = sum(_num(c.get(field)) or 0.0 for c in llm)
            out[f"tokens_{key}"] = round(total / n)
    tools = Counter(
        str(c.get("tool_name")) for c in _calls(telemetry / "tool_calls.jsonl")
    )
    if tools:
        out["tools"] = dict(tools.most_common())
    return out


def _num(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _mean(values: Iterable[float]) -> float | None:
    vals = list(values)
    # 6 digits: tables round once more, 4 would turn 43.845 into 43.9
    return round(statistics.fmean(vals), 6) if vals else None


def _frac(count: int, n: int) -> float | None:
    return round(count / n, 4) if n else None


def question_scores(path: Path) -> dict[str, float]:
    """Score of every question in one per_question.jsonl."""
    return {str(r.get("question_id")): _num(r.get("score")) or 0.0 for r in _rows(path)}


def bootstrap_ci(values: Sequence[float]) -> list[float] | None:
    """95% percentile interval of the mean over resampled questions."""
    n = len(values)
    if n < 2:
        return None
    rng = random.Random(0)
    means = sorted(statistics.fmean(rng.choices(values, k=n)) for _ in range(BOOTSTRAP))
    lo, hi = int(0.025 * BOOTSTRAP), int(0.975 * BOOTSTRAP) - 1
    return [round(means[lo], 4), round(means[hi], 4)]


# ResearchQA rubric levels, worst to best
RQA_LEVELS = ("Not at all", "Barely", "Moderately", "Mostly", "Completely")


def tool_bucket(n: int) -> str:
    for lo, hi, name in TOOL_BUCKETS:
        if lo <= n <= hi:
            return name
    return "0"


def breakdown(rows: Sequence[Row], bench: str) -> Row:
    """Failure breakdown of one model on one bench."""
    n = len(rows)
    if not n:
        return {"n": 0}
    scores = [_num(r.get("score")) or 0.0 for r in rows]
    out: Row = {"n": n, "score_mean": _mean(scores), "ci95": bootstrap_ci(scores)}
    status = Counter(str(r.get("status")) for r in rows)
    out["status"] = {k: _frac(v, n) for k, v in sorted(status.items())}
    if bench in GRADED_SHORT:
        grades = Counter(str(r.get("grade")) for r in rows)
        out["correct"] = _frac(grades.get("A", 0), n)
        out["incorrect"] = _frac(grades.get("B", 0), n)
        out["not_attempted"] = _frac(n - grades.get("A", 0) - grades.get("B", 0), n)
        top = Counter(
            str(r.get("predicted") or "").strip()[:40].lower()
            for r in rows
            if r.get("grade") not in ("A", "B")
        )
        out["not_attempted_top"] = [[k, v] for k, v in top.most_common(5)]
    tools = [int(_num(r.get("n_tool_calls")) or 0) for r in rows]
    out["tool_calls_mean"] = _mean(tools)
    out["tool_calls_median"] = statistics.median(tools)
    out["no_tool_calls"] = _frac(sum(t == 0 for t in tools), n)
    by_bucket: dict[str, list[float]] = defaultdict(list)
    for t, s in zip(tools, scores, strict=True):
        by_bucket[tool_bucket(t)].append(s)
    out["score_by_tool_calls"] = {
        name: {"n": len(by_bucket[name]), "score": _mean(by_bucket[name])}
        for _, _, name in TOOL_BUCKETS
        if by_bucket.get(name)
    }
    chars = [int(_num(r.get("answer_chars")) or 0) for r in rows]
    out["answer_chars_median"] = statistics.median(chars)
    if bench == "research_qa":
        out["coverage_mean"] = _mean(
            c for r in rows if (c := _num(r.get("coverage"))) is not None
        )
        levels = Counter(str(x) for r in rows for x in r.get("labels") or [])
        out["rubric_levels"] = {
            k: _frac(levels[k], sum(levels.values())) for k in RQA_LEVELS
        }
    if bench == "sqav2":
        for key in SQAV2_METRICS:
            out[key] = _mean(_num(r.get(key)) or 0.0 for r in rows)
        answered = [r for r in rows if r.get("status") == "answered"]
        out["citations_mean"] = _mean(
            float(_num(r.get("n_citations")) or 0.0) for r in answered
        )
        urls = sum(int(_num(r.get("n_cited_urls")) or 0) for r in answered)
        seen = sum(int(_num(r.get("n_cited_urls_seen")) or 0) for r in answered)
        out["cited_urls_seen"] = _frac(seen, urls)
    if bench == "healthbench":
        out["negative"] = _frac(sum(s < 0 for s in scores), n)
        criteria = [c for r in rows for c in r.get("rubric") or []]
        for key, sign in (("wanted_met", 1), ("unwanted_met", -1)):
            met = [bool(c["met"]) for c in criteria if c["points"] * sign > 0]
            out[key] = _frac(sum(met), len(met))
        themes: dict[str, list[float]] = defaultdict(list)
        for r, s in zip(rows, scores, strict=True):
            for tag in r.get("tags") or []:
                if isinstance(tag, str) and tag.startswith("theme:"):
                    themes[tag.removeprefix("theme:")].append(s)
        out["score_by_theme"] = {
            k: {"n": len(v), "score": _mean(v)} for k, v in sorted(themes.items())
        }
    return out


def paired(model: Sequence[Row], base: Sequence[Row], bench: str) -> Row:
    """``model`` vs ``base`` on the questions both have (per-question wins)."""
    a = {r["question_id"]: _num(r.get("score")) or 0.0 for r in model}
    b = {r["question_id"]: _num(r.get("score")) or 0.0 for r in base}
    common = sorted(set(a) & set(b))
    if not common:
        return {"n": 0}
    out: Row = {
        "n": len(common),
        "model_mean": _mean(a[q] for q in common),
        "base_mean": _mean(b[q] for q in common),
    }
    out["diff"] = round((out["model_mean"] or 0.0) - (out["base_mean"] or 0.0), 6)
    out["diff_ci95"] = bootstrap_ci([a[q] - b[q] for q in common])
    if bench in GRADED_SHORT:
        cells = Counter((a[q] >= CORRECT_AT, b[q] >= CORRECT_AT) for q in common)
        out["both_correct"] = cells.get((True, True), 0)
        out["only_model"] = cells.get((True, False), 0)
        out["only_base"] = cells.get((False, True), 0)
        out["neither"] = cells.get((False, False), 0)
    else:
        out["model_better"] = sum(a[q] - b[q] >= RUBRIC_TIE for q in common)
        out["base_better"] = sum(b[q] - a[q] >= RUBRIC_TIE for q in common)
        out["tie"] = len(common) - out["model_better"] - out["base_better"]
    return out


def _headline(results: Mapping[str, Any]) -> Row:
    metrics = results.get("metrics")
    keep = {
        k: v
        for k, v in (metrics.items() if isinstance(metrics, Mapping) else [])
        if not k.startswith("status/") and _num(v) is not None
    }
    return {
        "headline": _num(results.get("headline")),
        "model_id": results.get("model_id"),
        "created": results.get("created"),
        "metrics": keep,
    }


def final_section(eval_root: Path, base: str = "base-qwen3-8b-think") -> Row:
    """{"models", "paired", "judge_agreement"} over ``<eval_root>/<model>/<bench>``."""
    models: Row = {}
    per_q: dict[str, dict[str, list[Row]]] = {}
    agreements: Row = {}
    for model_dir in sorted(p for p in eval_root.glob("*") if p.is_dir()):
        label = model_dir.name
        if label.startswith("smoke-"):
            continue
        for bench in BENCHES:
            d = model_dir / bench
            try:
                results = json.loads((d / "results.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                results = None
            rows = _rows(d / "per_question.jsonl")
            try:
                agree = json.loads(
                    (d / "judge_agreement.json").read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                agree = None
            if isinstance(agree, Mapping):
                agreements.setdefault(label, {})[bench] = dict(agree)
            if results is None and not rows:
                continue
            entry: Row = _headline(results) if isinstance(results, Mapping) else {}
            entry["breakdown"] = breakdown(rows, bench)
            entry["usage"] = usage(rows, d / "gen" / "telemetry")
            models.setdefault(label, {})[bench] = entry
            per_q.setdefault(label, {})[bench] = rows
    comparisons: Row = {}
    for label, benches in per_q.items():
        if label == base or base not in per_q:
            continue
        for bench, rows in benches.items():
            base_rows = per_q[base].get(bench)
            if base_rows:
                comparisons.setdefault(label, {})[bench] = paired(
                    rows, base_rows, bench
                )
    out: Row = {"base": base, "models": models, "paired": comparisons}
    if agreements:
        out["judge_agreement"] = agreements
    return out
