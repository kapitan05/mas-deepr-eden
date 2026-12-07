"""Resume / done-set / sharding logic of sft.generate with a fake runner."""

import asyncio
import json
from pathlib import Path

import pytest

from mas_deepr_eden.sft.generate import (
    EXIT_ABORTED,
    EXIT_INTERRUPTED,
    EXIT_OK,
    BucketSink,
    DoneEntry,
    GenerateConfig,
    GenerationLoop,
    Sample,
    SampleResult,
    ShardStore,
    TeacherRunner,
    exit_code,
    generate,
    is_transient,
    load_config,
    plan_samples,
    read_prompt_items,
    sample_id_for,
)
from mas_deepr_eden.sft.schema import (
    AnswerKind,
    ChatMessage,
    Exchange,
    PromptItem,
    SFTRecord,
)


def _item(i: int) -> PromptItem:
    return PromptItem(
        question_id=f"q{i}", source="musique", prompt=f"question {i}", kind="short_form"
    )


def _record(sample_id: str, role: str = "manager", index: int = 0) -> SFTRecord:
    return SFTRecord.model_validate(
        {
            "record_id": f"{sample_id}:{role}:{index}",
            "question_id": sample_id,
            "source": "musique",
            "role": role,
            "origin": "regen",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": "1. sub"},
            ],
            "teacher_model": "fake",
        }
    )


class FakeRunner:
    """Two records per sample; optional failures / blocking per sample id."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.fail: dict[str, list[BaseException]] = {}
        self.block: set[str] = set()

    async def __call__(self, item: PromptItem, sample_id: str) -> SampleResult:
        self.calls.append(sample_id)
        await asyncio.sleep(0)
        errors = self.fail.get(sample_id)
        if errors:
            raise errors.pop(0)
        if sample_id in self.block:
            await asyncio.sleep(3600)
        return SampleResult(
            records=[_record(sample_id), _record(sample_id, "synthesizer")],
            prompt_tokens=10,
            completion_tokens=5,
            n_calls=2,
        )


def _write_prompts(path: Path, n: int) -> None:
    path.write_text("".join(_item(i).model_dump_json() + "\n" for i in range(n)))


def _cfg(tmp_path: Path, **overrides: object) -> GenerateConfig:
    base: dict[str, object] = {
        "prompts": tmp_path / "prompts.jsonl",
        "out_dir": tmp_path / "out",
        "concurrency": 3,
        "retry_wait_s": 0.0,
        "retry_wait_max_s": 0.0,
        "shutdown_grace_s": 0.0,
        "log_every_s": 3600.0,
    }
    return GenerateConfig.model_validate({**base, **overrides})


def _shard_lines(out_dir: Path) -> dict[str, list[SFTRecord]]:
    return {
        p.name: [SFTRecord.model_validate_json(x) for x in p.read_text().splitlines()]
        for p in sorted(out_dir.glob("records-*.jsonl"))
    }


def test_sample_ids_and_plan() -> None:
    assert sample_id_for("q1", 0) == "q1"
    assert sample_id_for("q1", 2) == "q1#s2"
    samples = plan_samples(
        [_item(0), _item(1)], samples_per_question=2, skip={"q0#s1", "q1"}
    )
    assert [s.sample_id for s in samples] == ["q0", "q1#s1"]


def test_read_prompt_items_dedupes_and_limits(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    rows = [_item(0), _item(0), _item(1), _item(2)]
    path.write_text("\n".join(r.model_dump_json() for r in rows) + "\n\n")
    assert [i.question_id for i in read_prompt_items(path)] == ["q0", "q1", "q2"]
    assert [i.question_id for i in read_prompt_items(path, 2)] == ["q0", "q1"]


def test_load_config_overrides(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("prompts: p.jsonl\nout_dir: out\nconcurrency: 4\n")
    cfg = load_config(
        cfg_path,
        [
            "concurrency=8",
            "teacher-base-urls=http://a:8000/v1,http://a:8001/v1",
            "temperature=0.3",
        ],
    )
    assert cfg.concurrency == 8
    assert cfg.teacher_base_urls == ["http://a:8000/v1", "http://a:8001/v1"]
    assert cfg.temperature == 0.3
    with pytest.raises(ValueError):
        load_config(cfg_path, ["no_equals_sign"])
    with pytest.raises(ValueError):
        load_config(cfg_path, ["not_a_field=1"])


async def test_full_run_writes_shards_and_done(tmp_path: Path) -> None:
    _write_prompts(tmp_path / "prompts.jsonl", 5)
    cfg = _cfg(tmp_path, samples_per_question=2, shard_max_records=6)
    runner = FakeRunner()
    stats = await generate(cfg, runner)

    assert exit_code(stats) == EXIT_OK
    assert stats.ok == 10 and stats.failed == 0 and stats.records == 20
    assert stats.prompt_tokens == 100 and stats.completion_tokens == 50
    assert stats.records_by_role == {"manager": 10, "synthesizer": 10}
    shards = _shard_lines(cfg.out_dir)
    assert [len(v) for v in shards.values()] == [6, 6, 6, 2]
    records = [r for v in shards.values() for r in v]
    assert len({r.record_id for r in records}) == 20
    # question_id is the base id; the sample is in metadata + record_id
    second = [r for r in records if r.metadata["sample_index"] == 1]
    assert len(second) == 10
    assert all("#" not in r.question_id for r in records)
    assert all(r.record_id.startswith(r.metadata["sample_id"]) for r in records)
    done = (cfg.out_dir / "done.jsonl").read_text().splitlines()
    assert len(done) == 10
    assert json.loads((cfg.out_dir / "run_stats.json").read_text())["ok"] == 10


async def test_resume_skips_done_samples(tmp_path: Path) -> None:
    _write_prompts(tmp_path / "prompts.jsonl", 6)
    first = FakeRunner()
    await generate(_cfg(tmp_path, limit=4), first)
    assert sorted(first.calls) == ["q0", "q1", "q2", "q3"]

    second = FakeRunner()
    stats = await generate(_cfg(tmp_path), second)
    assert sorted(second.calls) == ["q4", "q5"]
    assert stats.skipped_done == 4 and stats.ok == 2
    records = [r for v in _shard_lines(tmp_path / "out").values() for r in v]
    assert len(records) == 12
    assert len({r.record_id for r in records}) == 12

    third = FakeRunner()
    stats = await generate(_cfg(tmp_path), third)
    assert third.calls == [] and stats.planned == 0
    assert exit_code(stats) == EXIT_OK


async def test_transient_error_retried_then_ok(tmp_path: Path) -> None:
    _write_prompts(tmp_path / "prompts.jsonl", 2)
    runner = FakeRunner()
    runner.fail["q0"] = [ConnectionError("reset"), ConnectionError("reset")]
    stats = await generate(_cfg(tmp_path, retry_attempts=3), runner)
    assert runner.calls.count("q0") == 3
    assert stats.ok == 2 and stats.failed == 0


async def test_failure_recorded_and_retried_on_resume(tmp_path: Path) -> None:
    _write_prompts(tmp_path / "prompts.jsonl", 3)
    runner = FakeRunner()
    runner.fail["q1"] = [ValueError("bad"), ConnectionError("x"), ConnectionError("y")]
    cfg = _cfg(tmp_path, retry_attempts=2)
    stats = await generate(cfg, runner)
    assert runner.calls.count("q1") == 1  # non-transient: no retry
    assert stats.ok == 2 and stats.failed == 1
    failed = [
        DoneEntry.model_validate_json(x)
        for x in (cfg.out_dir / "failed.jsonl").read_text().splitlines()
    ]
    assert [(f.sample_id, f.error) for f in failed] == [("q1", "ValueError")]
    assert "bad" not in (cfg.out_dir / "failed.jsonl").read_text()

    # retry_failed=False leaves it alone ...
    skipper = FakeRunner()
    await generate(_cfg(tmp_path, retry_failed=False), skipper)
    assert skipper.calls == []
    # ... the default reruns it (2 transient errors exhaust 2 attempts) ...
    stats = await generate(cfg, runner)
    assert stats.failed == 1 and runner.calls.count("q1") == 3
    # ... and then it succeeds.
    stats = await generate(cfg, runner)
    assert stats.ok == 1 and stats.failed == 0
    assert ShardStore(cfg.out_dir).failed == set()


async def test_question_timeout_marks_failed(tmp_path: Path) -> None:
    _write_prompts(tmp_path / "prompts.jsonl", 2)
    runner = FakeRunner()
    runner.block.add("q0")
    stats = await generate(_cfg(tmp_path, question_timeout_s=0.05), runner)
    assert stats.ok == 1 and stats.failed == 1
    assert runner.calls.count("q0") == 1  # a timeout is not retried in-run


async def test_abort_after_consecutive_failures(tmp_path: Path) -> None:
    _write_prompts(tmp_path / "prompts.jsonl", 30)
    runner = FakeRunner()
    for i in range(30):
        runner.fail[f"q{i}"] = [ValueError("down")]
    stats = await generate(
        _cfg(tmp_path, concurrency=1, max_consecutive_failures=3), runner
    )
    assert stats.aborted and exit_code(stats) == EXIT_ABORTED
    assert len(runner.calls) == 3


async def test_stop_request_flushes_and_resumes(tmp_path: Path) -> None:
    store = ShardStore(tmp_path / "out")
    runner = FakeRunner()
    runner.block.update({"q2", "q3"})
    loop = GenerationLoop(
        runner=runner, store=store, concurrency=2, shutdown_grace_s=0.0
    )
    samples = [Sample(item=_item(i), sample_index=0) for i in range(6)]

    async def _stop_when_blocked() -> None:
        while not {"q2", "q3"} <= set(runner.calls):
            await asyncio.sleep(0.001)
        loop.request_stop()

    stopper = asyncio.create_task(_stop_when_blocked())
    stats = await asyncio.wait_for(loop.run(samples), timeout=5)
    await stopper
    assert stats.interrupted and exit_code(stats) == EXIT_INTERRUPTED
    assert set(store.done) == {"q0", "q1"}  # in-flight ones were cancelled
    assert "q4" not in runner.calls

    resumed = ShardStore(tmp_path / "out")
    left = plan_samples(
        [_item(i) for i in range(6)], samples_per_question=1, skip=set(resumed.done)
    )
    assert [s.sample_id for s in left] == ["q2", "q3", "q4", "q5"]


def test_store_repairs_orphans_and_torn_lines(tmp_path: Path) -> None:
    out = tmp_path / "out"
    store = ShardStore(out, shard_max_records=100)
    for i in range(3):
        sample = Sample(item=_item(i), sample_index=0)
        store.commit(sample, [_record(sample.sample_id)])
    shard = out / "records-00000.jsonl"
    # Killed after the shard append of q9 but before its done line, then a
    # torn half-line in both files.
    with shard.open("a") as handle:
        handle.write(_record("q9").model_dump_json() + "\n")
        handle.write('{"record_id": "q10:man')
    with (out / "done.jsonl").open("a") as handle:
        handle.write('{"sample_id": "q1')

    repaired = ShardStore(out, shard_max_records=100)
    assert set(repaired.done) == {"q0", "q1", "q2"}
    ids = [r.question_id for r in repaired.iter_records()]
    assert ids == ["q0", "q1", "q2"]
    assert (out / "done.jsonl").read_text().count("\n") == 3
    # appending after the repair keeps both files valid
    sample = Sample(item=_item(9), sample_index=0)
    repaired.commit(sample, [_record("q9")])
    assert [r.question_id for r in ShardStore(out).iter_records()][-1] == "q9"
    assert len(ShardStore(out).done) == 4


def test_store_rolls_shards_and_continues_last(tmp_path: Path) -> None:
    out = tmp_path / "out"
    store = ShardStore(out, shard_max_records=3)
    for i in range(2):
        sample = Sample(item=_item(i), sample_index=0)
        store.commit(sample, [_record(sample.sample_id), _record(sample.sample_id)])
    # 4 records: a sample is never split, the shard closes once it is full
    assert [p.name for p in store.shard_paths()] == ["records-00000.jsonl"]
    store = ShardStore(out, shard_max_records=3)  # resume
    entry = store.commit(Sample(item=_item(2), sample_index=0), [_record("q2")])
    assert entry.shard == "records-00001.jsonl"
    empty = store.commit(Sample(item=_item(3), sample_index=0), [])
    assert empty.status == "empty" and empty.shard is None
    assert "q3" in ShardStore(out).done


def test_is_transient_walks_cause_chain() -> None:
    class APIConnectionError(Exception):
        pass

    wrapped = RuntimeError("agent failed")
    wrapped.__cause__ = APIConnectionError("boom")
    assert is_transient(wrapped)
    assert is_transient(ConnectionResetError())
    assert not is_transient(ValueError("x"))
    assert not is_transient(TimeoutError())


def _exchange(qid: str | None, seq: int) -> Exchange:
    return Exchange(
        question_id=qid,
        seq=seq,
        request_messages=[ChatMessage(role="user", content="u")],
        response=ChatMessage(role="assistant", content="a"),
        model="fake",
        prompt_tokens=7,
        completion_tokens=3,
    )


async def test_teacher_runner_buckets_and_discards_failed_attempts() -> None:
    teed: list[Exchange] = []
    sink = BucketSink(teed.append)
    attempts = {"n": 0}
    modes: list[AnswerKind] = []

    async def pipeline(prompt: str, sample_id: str, answer_mode: AnswerKind) -> None:
        attempts["n"] += 1
        modes.append(answer_mode)
        sink.write(_exchange(sample_id, attempts["n"]))
        sink.write(_exchange("other", 100 + attempts["n"]))
        sink.write(_exchange(None, 200))
        if attempts["n"] == 1:
            raise ConnectionError("first attempt dies")

    seen: list[tuple[int, str, str]] = []

    def assemble(
        exchanges: list[Exchange] | tuple[Exchange, ...], sample_id: str, source: str
    ) -> list[SFTRecord]:
        seen.append((len(exchanges), sample_id, source))
        return [_record(sample_id)]

    runner = TeacherRunner(pipelines=[pipeline], sink=sink, assemble=assemble)  # type: ignore[arg-type]
    with pytest.raises(ConnectionError):
        await runner(_item(0), "q0")
    result = await runner(_item(0), "q0")
    long_item = PromptItem(
        question_id="q1",
        source="dr_tulu_sft",
        prompt="long question",
        kind="long_form",
    )
    await runner(long_item, "q1")
    assert modes == ["short_form", "short_form", "long_form"]
    assert seen == [(1, "q0", "musique"), (1, "q1", "dr_tulu_sft")]
    assert (result.prompt_tokens, result.completion_tokens, result.n_calls) == (7, 3, 1)
    assert len(sink.pop("other")) == 3
    assert len(teed) == 9


async def test_rewrite_runner_adapter() -> None:
    from mas_deepr_eden.sft.generate import RewriteFailedError, RewriteRunner
    from mas_deepr_eden.sft.rewrite import RewriteOutcome

    class FakeRewriter:
        async def rewrite(self, trace: object) -> RewriteOutcome:
            qid = str(getattr(trace, "question_id", ""))
            if qid == "bad":
                return RewriteOutcome(question_id=qid, error="RewriteInvalidError: x")
            return RewriteOutcome(question_id=qid, records=[_record(qid)], attempts=2)

    class Trace:
        def __init__(self, qid: str) -> None:
            self.question_id = qid

    usage = {"q0": (11, 4)}
    runner = RewriteRunner(
        [FakeRewriter()],  # type: ignore[list-item]
        {"q0": Trace("q0"), "bad": Trace("bad")},  # type: ignore[dict-item]
        usage,
    )
    result = await runner(_item(0), "q0")
    assert len(result.records) == 1 and result.prompt_tokens == 11
    assert result.n_calls == 2 and usage == {}
    bad = PromptItem(
        question_id="bad", source="dr_tulu_sft", prompt="p", kind="long_form"
    )
    with pytest.raises(RewriteFailedError, match=r"^RewriteInvalidError$"):
        await runner(bad, "bad")
    missing = PromptItem(
        question_id="zz", source="dr_tulu_sft", prompt="p", kind="long_form"
    )
    with pytest.raises(RewriteFailedError):
        await runner(missing, "zz")
