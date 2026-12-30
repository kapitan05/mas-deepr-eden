"""Pick the final SFT checkpoint after the tracking eval. Stdlib only.

User decision 2026-12-28 #5: train 5 epochs, export epoch 3 (+ epoch 1 and the
final step); after the tracking eval, ``FINAL_MODEL`` = the better of epoch 3
and the final step (epoch 5), so the final-benchmark tasks start on it.

Score of a step = mean over the tracking benches both candidates have fully
graded (track_final.py, user 2026-12-28: FRAMES 100, ResearchQA 100,
HealthBench 100, SimpleQA 100, SQAv2 100 with the final protocol; no
in-domain set). A tie keeps the final step. Writes ``<run>/FINAL_MODEL``
(first line: the step's weights dir, repo-relative) and ``FINAL_MODEL.json``
(scores, rule); never overwrites an existing FINAL_MODEL (a human choice wins).

Usage::

    python3 src/mas_deepr_eden/sft/select_final.py --run-dir runs/sft/qwen3-8b-think \\
        --repo . --epoch 3

Exit 0: written (or already there); 2: a candidate has no tracking metrics.

``--fallback`` (user 2026-12-30: never wait for a human, no idle GPUs): compare
only when both candidates have all five subsets graded; otherwise write the
final step (epoch 5; epoch 3 if the final export is missing) and say why in
FINAL_MODEL.json. Exit 2 then only when no export is READY at all. Called by
track_final.sh (SELECT_FALLBACK=1) and by the login-node keeper when the
tracking task fails or runs past its deadline (FINAL_FALLBACK).
"""

import argparse
import json
import os
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mas_deepr_eden.sft.track_final import BENCHES, model_scores, subset_ids

SETS = Path("runs/data/eval_final/track")


def step_metrics(step_dir: Path, sets: Path) -> dict[str, float]:
    """{bench: subset score} of the benches fully graded in step_dir/track."""
    if not (sets / "manifest.json").exists():
        return {}
    return model_scores(step_dir / "track", subset_ids(sets))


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
    common = [name for name in BENCHES if all(name in m for _, _, m in candidates)]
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


def ready_step(eval_root: Path, step: int | None) -> bool:
    return step is not None and (eval_root / f"step-{step}" / "READY").exists()


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--epoch", type=int, default=3, help="the earlier candidate")
    parser.add_argument(
        "--fallback",
        action="store_true",
        help="incomplete tracking: final step instead of exit 2 (user 12-30)",
    )
    parser.add_argument("--reason", default="", help="why the fallback ran (report)")
    args = parser.parse_args(argv)
    run_dir = args.run_dir if args.run_dir.is_absolute() else args.repo / args.run_dir
    out = run_dir / "FINAL_MODEL"
    if out.exists():
        print(json.dumps({"final_model": "exists", "path": str(out)}))
        return 0
    eval_root = run_dir / "evals"
    last = final_step(eval_root)
    marker = eval_root / f"epoch-{args.epoch}"
    early: int | None = None
    if marker.exists():
        early = int(marker.read_text().split()[0])
    candidates = []
    problem = ""
    if last is None or early is None:
        problem = f"no final step or no {marker.name}"
    else:
        for label, step in ((f"epoch-{args.epoch}", early), ("final", last)):
            metrics = step_metrics(eval_root / f"step-{step}", args.repo / SETS)
            if not metrics:
                problem = f"step-{step} ({label}) has no tracking metrics"
                break
            if args.fallback and set(metrics) != set(BENCHES):
                problem = f"step-{step} ({label}) graded {sorted(metrics)} only"
                break
            candidates.append((label, step, metrics))
    fallback: dict[str, str] = {}
    if problem and not args.fallback:
        print(json.dumps({"error": problem}))
        return 2
    if problem:
        if ready_step(eval_root, last):
            label, step = "final", int(last or 0)
        elif ready_step(eval_root, early):
            label, step = f"epoch-{args.epoch}", int(early or 0)
        else:
            print(json.dumps({"error": f"{problem}; no READY export to fall back to"}))
            return 2
        fallback = {"fallback": "incomplete tracking", "problem": problem}
        if args.reason:
            fallback["reason"] = args.reason
        common: list[str] = []
        scores: dict[str, float] = {}
        candidates = []
    else:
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
        "rule": (
            "fallback (user 12-30): tracking incomplete -> final step (epoch 5)"
            if fallback
            else "mean of the tracking benches both have; tie -> final step"
        ),
        **fallback,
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
