"""Is the SFT training data complete and current? Stdlib only.

Jobs call this before training (``jobs/sft/train_sft.sbatch``) so a job
never trains on half-generated, unfiltered or stale data. Each stage is
judged from files alone:

    generation  every question of the prompt pool has a line in the
                generation dir's done.jsonl or failed.jsonl
    filter      <filtered>.stats.json exists (the filter writes its outputs
                only on success) and was computed from exactly the current
                records-*.jsonl shards (``records_fingerprint``)
    export      <data_dir>/dataset_stats.json exists (the export deletes it
                first and writes it last) and lists <filtered> by sha256
                among its inputs and every --exclude file among its
                exclusions

Usage::

    python3 src/mas_deepr_eden/sft/data_ready.py --prompts P --gen-dir G \\
        --filtered G/filtered.jsonl --data-dir D --exclude E \\
        [--extra P2:G2 ...] [--filter-policy step_drop]

``--extra``: more (prompt pool, generation dir) sets filtered together with
the main one (their generation must be complete; their shards count in the
fingerprint). ``--filter-policy``: the filter output must say it used this
policy, else the filter is run again (from its score cache).

Prints one JSON status line (counts and file names only). Exit codes:
0 ready, 10 export needed, 11 filter needed, 12 generation incomplete,
13 an input is missing.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

READY = 0
NEED_EXPORT = 10
NEED_FILTER = 11
GEN_INCOMPLETE = 12
MISSING_INPUT = 13

_STAGE = {
    READY: "ready",
    NEED_EXPORT: "need_export",
    NEED_FILTER: "need_filter",
    GEN_INCOMPLETE: "generation_incomplete",
    MISSING_INPUT: "missing_input",
}
_SHARD_GLOB = "records-*.jsonl"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shard_files(gen_dir: Path) -> list[Path]:
    return sorted(gen_dir.glob(_SHARD_GLOB))


def records_fingerprint(paths: Iterable[Path]) -> str:
    """sha256 over (file name, size) of record shards.

    Shards are append-only, so name + size identify their content; names
    (not paths) so the node-local copy a job filtered and the home copy
    give the same value.
    """
    lines = sorted(f"{p.name}\t{p.stat().st_size}\n" for p in paths)
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def _jsonl_rows(path: Path) -> Iterable[dict[str, object]]:
    """Rows of a JSONL file; a torn line (killed writer) is skipped."""
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


def generation_status(prompts: Path, gen_dir: Path) -> dict[str, object]:
    """Questions of the pool without a finished (done or failed) sample."""
    sources: dict[str, str] = {}
    for row in _jsonl_rows(prompts):
        qid = row.get("question_id")
        if isinstance(qid, str):
            sources.setdefault(qid, str(row.get("source", "unknown")))
    finished: set[str] = set()
    for name in ("done.jsonl", "failed.jsonl"):
        for row in _jsonl_rows(gen_dir / name):
            qid = row.get("question_id")
            if isinstance(qid, str):
                finished.add(qid)
    missing = [q for q in sources if q not in finished]
    return {
        "questions": len(sources),
        "finished": len(sources) - len(missing),
        "missing": len(missing),
        "missing_by_source": dict(Counter(sources[q] for q in missing)),
    }


def filter_status(
    filtered: Path,
    gen_dir: Path,
    extra_dirs: Sequence[Path] = (),
    policy: str | None = None,
) -> dict[str, object]:
    stats_path = filtered.with_suffix(".stats.json")
    if not filtered.exists() or not stats_path.exists():
        return {"filtered": False, "reason": "no filter output"}
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    shards = shard_files(gen_dir) + [s for d in extra_dirs for s in shard_files(d)]
    want = records_fingerprint(shards)
    got = stats.get("records_fingerprint")
    if got != want:
        reason = "no records_fingerprint" if got is None else "records changed"
        return {"filtered": False, "reason": reason}
    if policy is not None and stats.get("filter_policy") != policy:
        return {
            "filtered": False,
            "reason": f"filter policy {stats.get('filter_policy')} != {policy}",
        }
    size, digest = stats.get("out_bytes"), stats.get("out_sha256")
    if size is None or digest is None:
        return {"filtered": False, "reason": "no out_sha256 in stats"}
    if filtered.stat().st_size != size or file_sha256(filtered) != digest:
        # e.g. the node -> home copy was cut: never export a partial file
        return {"filtered": False, "reason": "filtered file differs from stats"}
    return {
        "filtered": True,
        "kept_records": stats.get("kept_records"),
        "kept_questions": stats.get("kept_questions"),
    }


def export_status(
    data_dir: Path, filtered: Path, exclude: Sequence[Path]
) -> dict[str, object]:
    stats_path = data_dir / "dataset_stats.json"
    if not stats_path.exists():
        return {"exported": False, "reason": "no dataset_stats.json"}
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    inputs = stats.get("inputs")
    excluded = stats.get("exclude_files")
    if not isinstance(inputs, list) or not isinstance(excluded, list):
        return {"exported": False, "reason": "export without provenance"}
    input_hashes = {i.get("sha256") for i in inputs if isinstance(i, dict)}
    if file_sha256(filtered) not in input_hashes:
        return {"exported": False, "reason": "exported from other records"}
    excluded_hashes = {e.get("sha256") for e in excluded if isinstance(e, dict)}
    for path in exclude:
        if file_sha256(path) not in excluded_hashes:
            return {"exported": False, "reason": f"{path.name} not excluded"}
    name = stats.get("dataset_name", "mas_deepr_sft")
    part = stats.get(name) if isinstance(name, str) else None
    records = part.get("records") if isinstance(part, dict) else None
    return {"exported": True, "train_records": records}


def check(
    *,
    prompts: Path,
    gen_dir: Path,
    filtered: Path,
    data_dir: Path,
    exclude: Sequence[Path] = (),
    extra: Sequence[tuple[Path, Path]] = (),
    filter_policy: str | None = None,
) -> tuple[int, dict[str, object]]:
    """(exit code, status) for the earliest stage that is not done."""
    status: dict[str, object] = {}
    extra_paths = [p for pair in extra for p in pair]
    for path in (prompts, gen_dir, *exclude, *extra_paths):
        if not path.exists():
            status["missing"] = str(path)
            return MISSING_INPUT, {"stage": _STAGE[MISSING_INPUT], **status}
    status["generation"] = gen = generation_status(prompts, gen_dir)
    if gen["missing"]:
        return GEN_INCOMPLETE, {"stage": _STAGE[GEN_INCOMPLETE], **status}
    for extra_prompts, extra_dir in extra:
        part = generation_status(extra_prompts, extra_dir)
        status[f"generation:{extra_dir.name}"] = part
        if part["missing"]:
            return GEN_INCOMPLETE, {"stage": _STAGE[GEN_INCOMPLETE], **status}
    status["filter"] = filt = filter_status(
        filtered, gen_dir, [d for _, d in extra], filter_policy
    )
    if not filt["filtered"]:
        return NEED_FILTER, {"stage": _STAGE[NEED_FILTER], **status}
    status["export"] = exp = export_status(data_dir, filtered, exclude)
    if not exp["exported"]:
        return NEED_EXPORT, {"stage": _STAGE[NEED_EXPORT], **status}
    return READY, {"stage": _STAGE[READY], **status}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--gen-dir", type=Path, required=True)
    parser.add_argument("--filtered", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="*", default=[])
    parser.add_argument(
        "--extra", action="append", default=[], metavar="PROMPTS:GEN_DIR"
    )
    parser.add_argument("--filter-policy", default=None)
    args = parser.parse_args(argv)
    extra: list[tuple[Path, Path]] = []
    for pair in args.extra:
        prompts_part, sep, dir_part = pair.partition(":")
        if not sep or not prompts_part or not dir_part:
            parser.error(f"--extra wants PROMPTS:GEN_DIR, got {pair!r}")
        extra.append((Path(prompts_part), Path(dir_part)))
    code, status = check(
        prompts=args.prompts,
        gen_dir=args.gen_dir,
        filtered=args.filtered,
        data_dir=args.data_dir,
        exclude=args.exclude,
        extra=extra,
        filter_policy=args.filter_policy or None,
    )
    print(json.dumps(status, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main())
