"""Delete the weights of SFT exports nobody needs any more (user OK 2026-12-29:
home quota for the GRPO backup copy). An export ``<run>/evals/step-N`` loses its
``*.safetensors`` only when ALL hold:

- the run is finished (``TRAIN_DONE``) and its final model is chosen
  (``FINAL_MODEL`` names a READY export with weights), and this is not it;
- the weights are on Hugging Face (``ON_HF``, written after a verified push);
- its tracking eval is done (``track/DONE``);
- no open board task (not done / cancelled) names it, directly or through a
  marker file such as ``evals/EPOCH1_MODEL``.

Kept: config/tokenizer files, ``track/`` results, KEEP. ``READY`` is replaced
by ``WEIGHTS_PRUNED`` (json: when, size, where on HF), so no task loads it.

    python -m mas_deepr_eden.sft.prune_exports --run-dir runs/sft/qwen3-8b-think \\
        [--repo ~/mas-deepr-eden] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from mas_deepr_eden.queue.board import Board


def _resolve(repo: Path, value: str) -> Path:
    p = Path(value.strip())
    return p if p.is_absolute() else repo / p


def _first_line(path: Path) -> str:
    try:
        lines = path.read_text().splitlines()
    except (OSError, UnicodeDecodeError):
        return ""
    return lines[0].strip() if lines else ""


def _points_to(repo: Path, value: str, target: Path) -> bool:
    """``value`` (a task env value or requires path) names ``target``, directly
    or as a marker file whose first line does."""
    if not value or len(value) > 4096:
        return False
    tgt = target.resolve()
    for token in value.replace(",", " ").split():
        if "/" not in token:
            continue
        p = _resolve(repo, token)
        try:
            if p.resolve() == tgt:
                return True
            if p.is_file() and p.stat().st_size < 4096:
                line = _first_line(p)
                if line and _resolve(repo, line).resolve() == tgt:
                    return True
        except OSError:
            continue
    return False


def open_references(board: Board, repo: Path, export: Path) -> list[str]:
    """Ids of open (not done / cancelled) tasks that name ``export``."""
    tasks, _ = board.load_tasks()
    statuses = board.statuses(tasks)
    out = []
    for tid, t in tasks.items():
        if statuses[tid][0] in ("done", "cancelled"):
            continue
        values = [*t.env.values(), *t.requires]
        if any(_points_to(repo, v, export) for v in values):
            out.append(tid)
    return sorted(out)


def _size_gb(paths: list[Path]) -> float:
    return round(sum(p.stat().st_size for p in paths) / 1024**3, 1)


def plan(
    run_dir: Path, repo: Path, board: Board
) -> tuple[list[Path], list[tuple[Path, str]]]:
    """(exports to prune, [(export, why kept)])."""
    keep: list[tuple[Path, str]] = []
    if not (run_dir / "TRAIN_DONE").exists():
        return [], [(run_dir, "no TRAIN_DONE")]
    line = _first_line(run_dir / "FINAL_MODEL")
    final = _resolve(repo, line) if line else None
    if (
        final is None
        or not (final / "READY").exists()
        or not any(final.glob("*.safetensors"))
    ):
        return [], [(run_dir, "no READY FINAL_MODEL")]
    prune: list[Path] = []
    for d in sorted((run_dir / "evals").glob("step-*")):
        if not d.is_dir() or not any(d.glob("*.safetensors")):
            continue
        if d.resolve() == final.resolve():
            keep.append((d, "final model"))
        elif not (d / "ON_HF").exists():
            keep.append((d, "not on HF"))
        elif not (d / "track" / "DONE").exists():
            keep.append((d, "tracking eval not done"))
        else:
            refs = open_references(board, repo, d)
            if refs:
                keep.append((d, "open tasks: " + ", ".join(refs)))
            else:
                prune.append(d)
    return prune, keep


def prune_weights(export: Path, hf_repo: str | None) -> float:
    files = sorted(export.glob("*.safetensors"))
    gb = _size_gb(files)
    record = {
        "t": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gb": gb,
        "files": [f.name for f in files],
        "hf_repo": hf_repo or "HF_MODEL_REPO (.env)",
        "hf_path": export.name,
        "why": "home quota for the GRPO backup copy (user OK 2026-12-29)",
    }
    tmp = export / "WEIGHTS_PRUNED.tmp"
    tmp.write_text(json.dumps(record) + "\n")
    tmp.replace(export / "WEIGHTS_PRUNED")
    (export / "READY").unlink(missing_ok=True)
    for f in files:
        f.unlink()
    return gb


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--repo", default=os.environ.get("REPO", "."))
    ap.add_argument("--queue-root", default=None, help="default <repo>/runs/queue")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    repo = Path(a.repo).expanduser().resolve()
    run_dir = _resolve(repo, a.run_dir)
    board = Board(Path(a.queue_root) if a.queue_root else repo / "runs/queue", repo)
    prune, keep = plan(run_dir, repo, board)
    for d, why in keep:
        print(f"[prune-exports] kept {d.name}: {why}", flush=True)
    for d in prune:
        if a.dry_run:
            print(f"[prune-exports] would prune {d.name}", flush=True)
            continue
        gb = prune_weights(d, os.environ.get("HF_MODEL_REPO"))
        msg = f"export {d.name} weights deleted ({gb} GB; on HF, tracked, no open task)"
        print(f"[prune-exports] {msg}", flush=True)
        with open(run_dir / "events.log", "a") as f:
            f.write(
                f"{time.strftime('%Y-%m-%d %H:%M:%S')} "
                f"job={os.environ.get('SLURM_JOB_ID', 'manual')} {msg}\n"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
