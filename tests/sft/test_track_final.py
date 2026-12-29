"""track_final: tracking subsets of the final benchmarks, pending exports,
summary with reference rows from full final results."""

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

import mas_deepr_eden.sft.track_final as tf


def _write(path: Path, rows: Sequence[Mapping[str, object]], mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    os.chmod(path, mode)


def _final_sets(tmp_path: Path) -> tuple[Path, Path]:
    sets, tracking = tmp_path / "eval_final", tmp_path / "eval"
    for b in tf.BENCHES:
        rows = [{"question_id": f"{b}-{i}", "prompt": "q"} for i in range(5)]
        _write(sets / f"{b}.jsonl", rows, 0o600 if b == "sqav2" else 0o644)
    _write(
        tracking / "frames.jsonl",
        [{"question_id": "frames-3"}, {"question_id": "frames-1"}],
    )
    _write(tracking / "research_qa.jsonl", [{"question_id": "research_qa-4"}])
    return sets, tracking


def test_build_sets_reuses_tracking_ids_and_keeps_sqav2_private(tmp_path: Path) -> None:
    sets, tracking = _final_sets(tmp_path)
    out = tmp_path / "track"
    m = tf.build_sets(sets, tracking, out, n=2)
    assert m["benches"]["frames"]["ids"] == ["frames-3", "frames-1"]
    assert m["benches"]["research_qa"]["ids"] == ["research_qa-4"]
    assert m["benches"]["healthbench"]["ids"] == ["healthbench-0", "healthbench-1"]
    assert (out / "sqav2.jsonl").stat().st_mode & 0o077 == 0
    assert (out / "frames.jsonl").read_text().count("\n") == 2
    _write(tracking / "frames.jsonl", [{"question_id": "frames-99"}])
    with pytest.raises(SystemExit):  # a tracking id must be in the final set
        tf.build_sets(sets, tracking, out, n=2)


def test_pending_summary_and_refs(tmp_path: Path) -> None:
    sets, tracking = _final_sets(tmp_path)
    tset = tmp_path / "repo/runs/data/eval_final/track"
    tf.build_sets(sets, tracking, tset, n=2)
    ids = tf.subset_ids(tset)
    run = tmp_path / "repo/runs/sft/r"
    for step in (10, 20):
        d = run / f"evals/step-{step}"
        d.mkdir(parents=True)
        (d / "READY").touch()
        (d / "model.safetensors").touch()
    (run / "evals/step-30").mkdir()  # not READY: not an export yet
    assert [p.name for p in tf.pending(run)] == ["step-10", "step-20"]
    for b in tf.BENCHES:  # step-10 fully graded at 0.5; step-20 only frames
        _write(
            run / f"evals/step-10/track/{b}/per_question.jsonl",
            [{"question_id": q, "score": 0.5} for q in ids[b]],
        )
    _write(
        run / "evals/step-20/track/frames/per_question.jsonl",
        [{"question_id": q, "score": 1.0} for q in ids["frames"]],
    )
    (run / "evals/step-10/track/DONE").touch()
    assert [p.name for p in tf.pending(run)] == ["step-20"]
    base = tmp_path / "repo/runs/eval_final/base-qwen3-8b-think"
    for b in tf.BENCHES:  # full results: the subset ids score 1.0, others 0
        rows = [{"question_id": f"{b}-{i}", "score": 0.0} for i in range(5)]
        for r in rows:
            if r["question_id"] in ids[b]:
                r["score"] = 1.0
        _write(base / b / "per_question.jsonl", rows)
    rep = tf.summary(run, tmp_path / "repo", tset)
    by = {r["label"]: r for r in rep["rows"]}
    assert by["base-qwen3-8b-think"]["mean"] == 1.0
    assert by["step-10"]["mean"] == 0.5 and by["step-10"]["step"] == 10
    assert by["step-20"]["mean"] is None and by["step-20"]["frames"] == 1.0
    tsv = (run / "evals/TRACKING.tsv").read_text().splitlines()
    assert tsv[0].split("\t")[-1] == "mean" and len(tsv) == 4
