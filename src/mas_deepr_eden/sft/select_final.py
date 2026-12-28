"""Pick the final SFT checkpoint after the tracking eval. Stdlib only.

User decision 2026-12-28 #5: train 5 epochs, export epoch 3 (+ epoch 1 and the
final step); after the tracking eval, ``FINAL_MODEL`` = the better of epoch 3
and the final step (epoch 5), so the final-benchmark tasks start on it.

Score of a step = mean of the tracking metrics both candidates have, among:
FRAMES subset accuracy, ResearchQA subset rubric score, in-domain short
accuracy, in-domain long score (graded.json over metrics.json). A tie keeps
the final step. Writes ``<run>/FINAL_MODEL`` (first line: the step's weights
dir, repo-relative) and ``FINAL_MODEL.json`` (scores, rule); never overwrites
an existing FINAL_MODEL (a human choice wins).

Usage::

    python3 src/mas_deepr_eden/sft/select_final.py --run-dir runs/sft/qwen3-8b-think \\
        --repo . --epoch 3

Exit 0: written (or already there); 2: a candidate has no tracking metrics.
"""

import argparse
import json
import os
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path

# (name, keys in order of preference)
METRICS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("frames_acc", ("graded/frames/short/acc", "eval/frames/short/acc")),
    ("rqa_score", ("graded/research_qa/long/score",)),
    ("indomain_short", ("graded/indomain/short/acc", "eval/indomain/short/acc")),
    ("indomain_long", ("graded/indomain/long/score",)),
)


def step_metrics(step_dir: Path) -> dict[str, float]:
    merged: dict[str, float] = {}
    for name in ("metrics.json", "graded.json"):  # graded wins
        path = step_dir / name
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            merged.update({k: v for k, v in data.items() if isinstance(v, int | float)})
    out: dict[str, float] = {}
    for name, keys in METRICS:
        for key in keys:
            if key in merged:
                out[name] = float(merged[key])
                break
    return out


def final_step(eval_root: Path) -> int | None:
    steps = [
        int(p.name.split("-", 1)[1])
        for p in eval_root.glob("step-*")
        if p.name.split("-", 1)[1].isdigit() and (p / "READY").exists()
    ]
    steps = [s for s in steps if s > 0]
    return max(steps) if steps else None


def choose(
    candidates: Sequence[tuple[str, int, dict[str, float]]],
) -> tuple[tuple[str, int, dict[str, float]], list[str], dict[str, float]]:
    """(winner, compared metric names, score per label). Last candidate wins ties."""
    common = [name for name, _ in METRICS if all(name in m for _, _, m in candidates)]
    if not common:
        raise ValueError("no tracking metric common to all candidates")
    scores = {
        label: statistics.mean(m[n] for n in common) for label, _, m in candidates
    }
    best = candidates[-1]
    for cand in candidates:
        if scores[cand[0]] > scores[best[0]]:
            best = cand
    return best, common, scores


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--epoch", type=int, default=3, help="the earlier candidate")
    args = parser.parse_args(argv)
    run_dir = args.run_dir if args.run_dir.is_absolute() else args.repo / args.run_dir
    out = run_dir / "FINAL_MODEL"
    if out.exists():
        print(json.dumps({"final_model": "exists", "path": str(out)}))
        return 0
    eval_root = run_dir / "evals"
    last = final_step(eval_root)
    marker = eval_root / f"epoch-{args.epoch}"
    if last is None or not marker.exists():
        print(json.dumps({"error": f"no final step or no {marker.name}"}))
        return 2
    early = int(marker.read_text().split()[0])
    candidates = []
    for label, step in ((f"epoch-{args.epoch}", early), ("final", last)):
        metrics = step_metrics(eval_root / f"step-{step}")
        if not metrics:
            print(
                json.dumps({"error": f"step-{step} ({label}) has no tracking metrics"})
            )
            return 2
        candidates.append((label, step, metrics))
    if early == last:
        candidates = candidates[1:]
    (label, step, _), common, scores = choose(candidates)
    weights = eval_root / f"step-{step}"
    try:
        rel = weights.resolve().relative_to(args.repo.resolve())
    except ValueError:
        rel = weights
    (weights / "KEEP").touch()
    report = {
        "chosen": label,
        "step": step,
        "weights": str(rel),
        "rule": "mean of common tracking metrics; tie -> final step",
        "metrics_compared": common,
        "scores": {k: round(v, 4) for k, v in scores.items()},
        "candidates": {lbl: {"step": s, **m} for lbl, s, m in candidates},
        "written": time.strftime("%F %T"),
    }
    atomic_write(run_dir / "FINAL_MODEL.json", json.dumps(report, indent=1) + "\n")
    atomic_write(out, f"{rel}\n")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
