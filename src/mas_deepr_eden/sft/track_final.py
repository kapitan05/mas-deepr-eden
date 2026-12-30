"""Tracking evals on the final benchmarks (user decision 2026-12-28).

Fixed subsets of the five final sets, no in-domain set: FRAMES 100 and
ResearchQA 100 (the tracking subsets of the earlier SFT runs, runs/data/eval),
HealthBench 100 and SimpleQA 100 (the first 100 of DR-Tulu's seed-42 order,
which the final files keep), SQAv2 all 100. Every export ``evals/step-N/`` of
an SFT or GRPO run is evaluated with the final protocol (jobs/sft/eval_final.sh
on these sets; results in ``evals/step-N/track/<bench>/``). Models with full
final results (base, teacher, DR-Tulu answers) are scored on the same ids from
their ``per_question.jsonl``, without a new run. Score of a bench = mean
per-question ``score`` over the subset (= the final headline metric).

  build-sets  runs/data/eval_final/track/<bench>.jsonl + manifest.json
  pending     READY exports without track/DONE, one dir per line
  summary     evals/TRACKING.tsv + tracking.json (+ W&B once per step)

Stdlib only (W&B imported only by ``summary --wandb``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

BENCHES = ("frames", "research_qa", "healthbench", "simpleqa", "sqav2")
FROM_TRACKING = ("frames", "research_qa")  # reuse the runs/data/eval subsets
REFS = ("base-qwen3-8b-think", "teacher-qwen3-235b-think", "dr-tulu-8b-published")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def atomic_write(path: Path, text: str, mode: int | None = None) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    if mode is not None:
        os.chmod(tmp, mode)
    os.replace(tmp, path)


def build_sets(
    sets_dir: Path, tracking_dir: Path, out_dir: Path, n: int = 100
) -> dict[str, Any]:
    """Write the tracking subsets (same rows as the final sets) + manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "created": time.strftime("%FT%T"),
        "n": n,
        "rule": "frames/research_qa: runs/data/eval tracking ids; others: first n",
        "benches": {},
    }
    for bench in BENCHES:
        src = sets_dir / f"{bench}.jsonl"
        rows = read_jsonl(src)
        by_id = {str(r["question_id"]): r for r in rows}
        tfile = tracking_dir / f"{bench}.jsonl"
        if bench in FROM_TRACKING and tfile.exists():
            want = [str(r["question_id"]) for r in read_jsonl(tfile)][:n]
            missing = [q for q in want if q not in by_id]
            if missing:
                raise SystemExit(f"{bench}: {len(missing)} tracking ids not in {src}")
            chosen, origin = [by_id[q] for q in want], f"ids of {tfile.name}"
        else:
            chosen, origin = rows[:n], f"first {n} of {src.name}"
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen)
        private = src.stat().st_mode & 0o077 == 0  # SQAv2 terms: keep it 0600
        atomic_write(out_dir / src.name, text, 0o600 if private else None)
        manifest["benches"][bench] = {
            "n": len(chosen),
            "path": src.name,
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "origin": origin,
            "ids": [str(r["question_id"]) for r in chosen],
        }
    atomic_write(out_dir / "manifest.json", json.dumps(manifest, indent=1) + "\n")
    return manifest


def subset_ids(sets: Path) -> dict[str, list[str]]:
    data = json.loads((sets / "manifest.json").read_text(encoding="utf-8"))
    return {b: list(v["ids"]) for b, v in data["benches"].items()}


def step_of(path: Path) -> int | None:
    tail = path.name.split("-", 1)[-1]
    return int(tail) if path.name.startswith("step-") and tail.isdigit() else None


def exports(run_dir: Path, *, with_pruned: bool = False) -> list[Path]:
    """READY exports with weights, step > 0, by step; ``with_pruned`` adds the
    tracked exports whose weights were deleted later (WEIGHTS_PRUNED,
    prune_exports.py), so their rows stay in TRACKING.tsv."""
    out = []
    for d in (run_dir / "evals").glob("step-*"):
        s = step_of(d)
        if not s:
            continue
        live = (d / "READY").exists() and any(d.glob("*.safetensors"))
        if live or (with_pruned and (d / "WEIGHTS_PRUNED").exists()):
            out.append((s, d))
    return [d for _, d in sorted(out)]


def pending(run_dir: Path) -> list[Path]:
    return [d for d in exports(run_dir) if not (d / "track" / "DONE").exists()]


def bench_score(bench_dir: Path, ids: Sequence[str]) -> tuple[float, int] | None:
    """(mean score over the subset ids, n graded) from per_question.jsonl."""
    pq = bench_dir / "per_question.jsonl"
    if not pq.exists():
        return None
    want = set(ids)
    scores = [
        float(r.get("score") or 0.0)
        for r in read_jsonl(pq)
        if str(r.get("question_id")) in want
    ]
    return (statistics.mean(scores), len(scores)) if scores else None


def model_scores(root: Path, ids: dict[str, list[str]]) -> dict[str, float]:
    """{bench: score} for benches whose subset is fully graded under root."""
    out = {}
    for bench in BENCHES:
        got = bench_score(root / bench, ids.get(bench, []))
        if got is not None and got[1] == len(ids.get(bench, [])):
            out[bench] = got[0]
    return out


def mean5(scores: dict[str, float]) -> float | None:
    return (
        statistics.mean(scores[b] for b in BENCHES)
        if set(BENCHES) <= set(scores)
        else None
    )


def summary(
    run_dir: Path, repo: Path, sets: Path, *, wandb: bool = False
) -> dict[str, Any]:
    ids = subset_ids(sets)
    rows: list[dict[str, Any]] = []
    for label in REFS:
        root = repo / "runs" / "eval_final" / label
        if root.is_dir():
            sc = model_scores(root, ids)
            if sc:
                rows.append({"label": label, "step": None, **sc, "mean": mean5(sc)})
    for d in exports(run_dir, with_pruned=True):
        sc = model_scores(d / "track", ids)
        rows.append({"label": d.name, "step": step_of(d), **sc, "mean": mean5(sc)})
    head = ["label", "step", *BENCHES, "mean"]

    def cell(v: object) -> str:
        return f"{v:.4f}" if isinstance(v, float) else ("" if v is None else str(v))

    tsv = "\t".join(head) + "\n"
    tsv += "".join("\t".join(cell(r.get(k)) for k in head) + "\n" for r in rows)
    atomic_write(run_dir / "evals" / "TRACKING.tsv", tsv)
    report = {"subsets": {b: len(v) for b, v in ids.items()}, "rows": rows}
    atomic_write(
        run_dir / "evals" / "tracking.json", json.dumps(report, indent=1) + "\n"
    )
    if wandb:
        log_wandb(run_dir, rows)
    return report


def log_wandb(run_dir: Path, rows: list[dict[str, Any]]) -> None:
    """Once per complete step: track/<bench>, track/mean at train/global_step."""
    todo = [
        r
        for r in rows
        if r["step"]
        and r["mean"] is not None
        and not (run_dir / "evals" / r["label"] / "track" / "WANDB_LOGGED").exists()
    ]
    if not todo or not os.environ.get("WANDB_API_KEY"):
        return
    ident = run_dir / "wandb_run.json"
    if ident.exists():
        data = json.loads(ident.read_text(encoding="utf-8"))
        run_id, group = f"{data['run_id']}-eval", str(data.get("group", run_dir.name))
    else:
        run_id, group = f"track-{run_dir.name}", run_dir.name
    try:
        import wandb as wb

        run = wb.init(
            project=os.environ.get("WANDB_PROJECT") or "mas-deepr-eden",
            id=run_id,
            name=run_id,
            group=group,
            job_type="eval",
            resume="allow",
        )
        run.define_metric("train/global_step")
        run.define_metric("track/*", step_metric="train/global_step")
        for r in todo:
            metrics = {f"track/{b}": r[b] for b in BENCHES}
            run.log(
                {**metrics, "track/mean": r["mean"], "train/global_step": r["step"]}
            )
            (run_dir / "evals" / r["label"] / "track" / "WANDB_LOGGED").touch()
        run.finish()
    except Exception as exc:  # never fail an eval for W&B
        print(f"track_final: W&B log failed: {exc!r}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-sets")
    b.add_argument("--sets-dir", type=Path, default=Path("runs/data/eval_final"))
    b.add_argument("--tracking-dir", type=Path, default=Path("runs/data/eval"))
    b.add_argument("--out-dir", type=Path, default=Path("runs/data/eval_final/track"))
    b.add_argument("--n", type=int, default=100)
    p = sub.add_parser("pending")
    p.add_argument("--run-dir", type=Path, required=True)
    s = sub.add_parser("summary")
    s.add_argument("--run-dir", type=Path, required=True)
    s.add_argument("--repo", type=Path, default=Path("."))
    s.add_argument("--sets", type=Path, default=Path("runs/data/eval_final/track"))
    s.add_argument("--wandb", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "build-sets":
        m = build_sets(args.sets_dir, args.tracking_dir, args.out_dir, args.n)
        print(json.dumps({b: v["n"] for b, v in m["benches"].items()}))
    elif args.cmd == "pending":
        for d in pending(args.run_dir):
            print(d)
    else:
        sets = args.sets if args.sets.is_absolute() else args.repo / args.sets
        rep = summary(args.run_dir, args.repo, sets, wandb=args.wandb)
        print(json.dumps({r["label"]: r["mean"] for r in rep["rows"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
