"""data_ready: training data must be generated, filtered and exported in full."""

import json
from pathlib import Path

import pytest

from mas_deepr_eden.sft import data_ready
from mas_deepr_eden.sft.data_ready import (
    GEN_INCOMPLETE,
    MISSING_INPUT,
    NEED_EXPORT,
    NEED_FILTER,
    READY,
    check,
    file_sha256,
    records_fingerprint,
    shard_files,
)
from mas_deepr_eden.sft.export_llamafactory import main as export_main
from mas_deepr_eden.sft.schema import SFTRecord


def _jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _record(qid: str) -> SFTRecord:
    return SFTRecord.model_validate(
        {
            "record_id": f"{qid}#s0:regen:manager:0",
            "question_id": qid,
            "source": "musique",
            "role": "manager",
            "origin": "regen",
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": "1. plan"},
            ],
            "teacher_model": "fake",
            "metadata": {"sample_index": 0, "kind": "short_form"},
        }
    )


@pytest.fixture
def layout(tmp_path: Path) -> dict[str, Path]:
    """Pool of 3 questions, all generated; shards written; no filter yet."""
    qids = ("q1", "q2", "q3")
    prompts = _jsonl(
        tmp_path / "prompts.jsonl",
        [{"question_id": q, "source": "musique"} for q in qids],
    )
    gen = tmp_path / "gen"
    _jsonl(gen / "done.jsonl", [{"question_id": q, "status": "ok"} for q in qids])
    shard = gen / "records-00000.jsonl"
    shard.write_text("".join(_record(q).model_dump_json() + "\n" for q in qids))
    exclude = _jsonl(tmp_path / "indomain.jsonl", [{"question_id": "q3"}])
    return {
        "prompts": prompts,
        "gen": gen,
        "filtered": gen / "filtered.jsonl",
        "data": tmp_path / "data",
        "exclude": exclude,
    }


def _check(layout: dict[str, Path]) -> tuple[int, dict[str, object]]:
    return check(
        prompts=layout["prompts"],
        gen_dir=layout["gen"],
        filtered=layout["filtered"],
        data_dir=layout["data"],
        exclude=[layout["exclude"]],
    )


def _fake_filter(layout: dict[str, Path]) -> None:
    """What sft.filter writes on success: kept records, then stats."""
    shard = layout["gen"] / "records-00000.jsonl"
    layout["filtered"].write_text(shard.read_text())
    stats = {
        "kept_records": 3,
        "kept_questions": 3,
        "records_fingerprint": records_fingerprint(shard_files(layout["gen"])),
        "out_bytes": layout["filtered"].stat().st_size,
        "out_sha256": file_sha256(layout["filtered"]),
    }
    layout["filtered"].with_suffix(".stats.json").write_text(json.dumps(stats))


def _export(layout: dict[str, Path], *, exclude: bool = True) -> None:
    args = ["--records", str(layout["filtered"]), "--out-dir", str(layout["data"])]
    args += ["--skip-template-check"]
    if exclude:
        args += ["--exclude-questions", str(layout["exclude"])]
    export_main(args)


def test_generation_incomplete_counts_missing_by_source(
    layout: dict[str, Path],
) -> None:
    _jsonl(layout["gen"] / "done.jsonl", [{"question_id": "q1"}])
    _jsonl(layout["gen"] / "failed.jsonl", [{"question_id": "q2"}])  # counts
    with (layout["gen"] / "done.jsonl").open("a") as handle:
        handle.write('{"question_id": "q3"')  # torn line: not finished
    code, status = _check(layout)
    assert code == GEN_INCOMPLETE
    assert status["generation"] == {
        "questions": 3,
        "finished": 2,
        "missing": 1,
        "missing_by_source": {"musique": 1},
    }


def test_stages_in_order_until_ready(layout: dict[str, Path]) -> None:
    code, status = _check(layout)
    assert code == NEED_FILTER and status["stage"] == "need_filter"

    _fake_filter(layout)
    code, status = _check(layout)
    assert code == NEED_EXPORT
    assert status["export"] == {"exported": False, "reason": "no dataset_stats.json"}

    _export(layout)
    code, status = _check(layout)
    assert code == READY, status
    assert status["export"] == {"exported": True, "train_records": 2}


def test_new_records_after_filtering_need_a_new_filter(
    layout: dict[str, Path],
) -> None:
    _fake_filter(layout)
    _export(layout)
    with (layout["gen"] / "records-00000.jsonl").open("a") as handle:
        handle.write(_record("q9").model_dump_json() + "\n")
    code, status = _check(layout)
    assert code == NEED_FILTER
    assert status["filter"] == {"filtered": False, "reason": "records changed"}


def test_export_must_match_filtered_and_exclusions(layout: dict[str, Path]) -> None:
    _fake_filter(layout)
    _export(layout, exclude=False)
    code, status = _check(layout)
    assert code == NEED_EXPORT
    assert status["export"]["reason"] == "indomain.jsonl not excluded"  # type: ignore[index]

    _export(layout)
    layout["filtered"].write_text(_record("q1").model_dump_json() + "\n")
    _fake_filter_stats_only(layout)
    code, status = _check(layout)
    assert code == NEED_EXPORT
    assert status["export"]["reason"] == "exported from other records"  # type: ignore[index]


def _fake_filter_stats_only(layout: dict[str, Path]) -> None:
    path = layout["filtered"].with_suffix(".stats.json")
    stats = json.loads(path.read_text())
    stats["out_bytes"] = layout["filtered"].stat().st_size
    stats["out_sha256"] = file_sha256(layout["filtered"])
    path.write_text(json.dumps(stats))


def test_partial_copy_of_filtered_needs_filter(layout: dict[str, Path]) -> None:
    """Mirror cut mid-file: stats say N bytes, the file has fewer."""
    _fake_filter(layout)
    data = layout["filtered"].read_bytes()
    layout["filtered"].write_bytes(data[: len(data) // 2])
    code, status = _check(layout)
    assert code == NEED_FILTER
    assert status["filter"] == {
        "filtered": False,
        "reason": "filtered file differs from stats",
    }


def test_missing_input(layout: dict[str, Path]) -> None:
    layout["exclude"].unlink()
    code, status = _check(layout)
    assert code == MISSING_INPUT and status["missing"] == str(layout["exclude"])


def test_fingerprint_uses_names_not_paths(tmp_path: Path) -> None:
    for d in ("home", "node"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "records-00000.jsonl").write_text("abc\n")
    assert records_fingerprint(shard_files(tmp_path / "home")) == records_fingerprint(
        shard_files(tmp_path / "node")
    )
    (tmp_path / "node" / "records-00000.jsonl").write_text("abcd\n")
    assert records_fingerprint(shard_files(tmp_path / "home")) != records_fingerprint(
        shard_files(tmp_path / "node")
    )


def test_cli_prints_status_and_returns_code(
    layout: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    args = [
        "--prompts",
        str(layout["prompts"]),
        "--gen-dir",
        str(layout["gen"]),
        "--filtered",
        str(layout["filtered"]),
        "--data-dir",
        str(layout["data"]),
        "--exclude",
        str(layout["exclude"]),
    ]
    assert data_ready.main(args) == NEED_FILTER
    assert json.loads(capsys.readouterr().out)["stage"] == "need_filter"


def test_extra_set_and_filter_policy(layout: dict[str, Path], tmp_path: Path) -> None:
    """An extra (pool, gen dir) set must be fully generated and filtered with the
    main one; a filter output from another policy is filtered again."""
    xprompts = _jsonl(tmp_path / "xprompts.jsonl", [{"question_id": "x1"}])
    xgen = tmp_path / "xgen"
    xgen.mkdir()
    xshard = xgen / "records-00000.jsonl"
    xshard.write_text(_record("x1").model_dump_json() + "\n")

    def run(policy: str | None = "step_drop") -> tuple[int, dict[str, object]]:
        return check(
            prompts=layout["prompts"],
            gen_dir=layout["gen"],
            filtered=layout["filtered"],
            data_dir=layout["data"],
            exclude=[layout["exclude"]],
            extra=[(xprompts, xgen)],
            filter_policy=policy,
        )

    code, status = run()
    assert code == GEN_INCOMPLETE and "generation:xgen" in status
    _jsonl(xgen / "done.jsonl", [{"question_id": "x1", "status": "ok"}])
    assert run()[0] == NEED_FILTER
    # filtered over the main shards only: the extra set's shards are missing
    _fake_filter(layout)
    code, status = run()
    assert code == NEED_FILTER and status["filter"] == {
        "filtered": False,
        "reason": "records changed",
    }
    stats_path = layout["filtered"].with_suffix(".stats.json")
    stats = json.loads(stats_path.read_text())
    stats["records_fingerprint"] = records_fingerprint(
        [*shard_files(layout["gen"]), xshard]
    )
    stats_path.write_text(json.dumps(stats))
    code, status = run()
    assert code == NEED_FILTER
    assert status["filter"]["reason"] == "filter policy None != step_drop"  # type: ignore[index]
    assert run(policy=None)[0] == NEED_EXPORT
    stats["filter_policy"] = "step_drop"
    stats_path.write_text(json.dumps(stats))
    assert run()[0] == NEED_EXPORT


def test_cli_extra_needs_pair(layout: dict[str, Path]) -> None:
    with pytest.raises(SystemExit):
        data_ready.main(
            [
                "--prompts", str(layout["prompts"]),
                "--gen-dir", str(layout["gen"]),
                "--filtered", str(layout["filtered"]),
                "--data-dir", str(layout["data"]),
                "--extra", "no-colon",
            ]
        )  # fmt: skip
