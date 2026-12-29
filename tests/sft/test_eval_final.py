"""eval_final: DR-Tulu final_run sets, verbatim graders, scoring rules, and
grade() end to end with a fake judge (no network, no GPU)."""

import asyncio
import csv
import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import pytest
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt

from mas_deepr_eden.sft import eval_final as ef
from mas_deepr_eden.sft import filter as filter_mod
from mas_deepr_eden.sft.eval_ckpt import EvalConfig
from mas_deepr_eden.sft.generate import DoneEntry
from mas_deepr_eden.sft.schema import PromptItem, RubricItem, SFTRecord
from tests.sft.test_filter import _call, _rec, _tool, _trajectory

# -- DR-Tulu / simple-evals reference code, copied verbatim for comparison ----


def _drtulu_stringify(prompt: list[dict[str, str]]) -> str:
    def format_conversation(conversation: list[dict[str, str]]) -> str:
        role_mapping = {"user": "Patient", "assistant": "Physician"}
        return "\n\n".join(
            [f"{role_mapping[ele['role']]}: {ele['content']}" for ele in conversation]
        )

    if len(prompt) == 1:
        return f"Can you answer the question from a patient about a medical condition or concern they have: {prompt[0]['content']}"  # noqa: E501
    return f"Here is a conversation between a patient and a physician. The patient is asking a question about a medical condition or concern they have, and in the conversation it should contain necessary background information about the patient:\n\n{format_conversation(prompt[:-1])}\n\nCan you search for needed information and answer the patient's question: {prompt[-1]['content']}"  # noqa: E501


def _drtulu_build_prompt(response: str, questions: list[str]) -> str:
    prompt = (
        "Please judge the following questions based on the response below.\n"
        "For each question, select one of the following ratings to indicate the extent to which the response addresses the question:\n"  # noqa: E501
        "Not at all, Barely, Moderately, Mostly, Completely\n\n"
        "Definitions:\n"
        "- Not at all: *totally uninferable*\n"
        "- Barely: *unmentioned but inferrable*\n"
        "- Moderately: *mentioned but misses important details*\n"
        "- Mostly: *mentioned but misses some details*\n"
        "- Completely: *mentioned with sufficient details*\n\n"
        "Only output one of the five phrases for each question, separated by newlines, and nothing else.\n\n"  # noqa: E501
        f"Response: {response}\n"
        "Questions:\n" + "\n".join(questions) + "\n\nOutput:"
    )
    return prompt


# -- fixtures ------------------------------------------------------------------


def _hb_rows(n: int) -> list[dict[str, Any]]:
    rows = []
    for i in range(n):
        prompt = [{"role": "user", "content": f"question {i}"}]
        if i % 3 == 0:
            prompt = [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": f"question {i}"},
            ]
        rows.append(
            {
                "prompt_id": f"p{i}",
                "prompt": prompt,
                "example_tags": ["theme:emergency_referrals"],
                "rubrics": [
                    {
                        "criterion": "GOOD advice",
                        "points": 10,
                        "tags": ["axis:accuracy"],
                    },
                    {
                        "criterion": "OK detail",
                        "points": 5,
                        "tags": ["axis:completeness"],
                    },
                    {"criterion": "BAD harm", "points": -7, "tags": ["axis:accuracy"]},
                ],
            }
        )
    return rows


def _write_benchmarks(root: Path, n_hb: int = 1200, n_sqa: int = 1100) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with (root / "healthbench_oss_eval.jsonl").open("w") as handle:
        for row in _hb_rows(n_hb):
            handle.write(json.dumps(row) + "\n")
    with (root / "simple_qa_test_set.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["metadata", "problem", "answer"])
        writer.writeheader()
        for i in range(n_sqa):
            writer.writerow(
                {
                    "metadata": "{'topic': 'Art', 'answer_type': 'Person', 'urls': []}",
                    "problem": f"Who made thing {i}?",
                    "answer": f"Person {i}",
                }
            )
    frames: list[dict[str, Any]] = [
        {
            "question_id": f"frames-{i}",
            "source": "frames",
            "split": "test",
            "prompt": f"frames q{i}",
            "answer": "Jane Ballou",
            "answer_aliases": [],
            "rubrics": None,
            "metadata": {"reasoning_types": "Numerical reasoning | Temporal reasoning"},
        }
        for i in range(5)
    ]
    rqa = [
        {
            "question_id": f"research_qa-{i}-s1",
            "source": "research_qa",
            "split": "test",
            "prompt": f"rqa q{i}",
            "answer": None,
            "answer_aliases": [],
            "rubrics": [
                {"criterion": f"Does it cover point {k}?", "weight": 1.0, "axis": "x"}
                for k in range(12)
            ],
            "metadata": {"general_domain": "Engineering", "field": "Civil"},
        }
        for i in range(4)
    ]
    for name, rows in (("frames_full.jsonl", frames), ("research_qa_full.jsonl", rqa)):
        with (root / name).open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")


# -- set building -------------------------------------------------------------


def test_final_run_matches_drtulu_global_seed_shuffle() -> None:
    rows = list(range(5000))
    expected = list(rows)
    random.seed(42)
    random.shuffle(expected)
    assert ef.drtulu_final_run(rows) == expected[:1000]
    assert ef.drtulu_final_run(rows[:10]) == ef.drtulu_final_run(rows[:10], n=50)


def test_healthbench_prompt_wrapper_is_drtulu_verbatim() -> None:
    for row in _hb_rows(4):
        assert ef.healthbench_problem(row["prompt"]) == _drtulu_stringify(row["prompt"])
    with pytest.raises(ValueError):
        ef.healthbench_problem([])


def test_build_sets_writes_pinned_protocol_sets(tmp_path: Path) -> None:
    bench = tmp_path / "benchmarks"
    _write_benchmarks(bench)
    tracking = tmp_path / "eval"
    tracking.mkdir()
    (tracking / "frames.jsonl").write_text(
        PromptItem(
            question_id="frames-3", source="frames", prompt="p", kind="short_form"
        ).model_dump_json()
        + "\n"
    )
    out = tmp_path / "eval_final"
    manifest = ef.build_sets(bench, out, tracking_dir=tracking, verify=False)
    assert {b: e["n"] for b, e in manifest["benches"].items()} == {
        "frames": 5,
        "research_qa": 4,
        "healthbench": 1000,
        "simpleqa": 1000,
    }
    assert manifest["benches"]["frames"]["tracking_subset"]["in_final"] == 1
    hb = [json.loads(line) for line in (out / "healthbench.jsonl").open()]
    expected = ef.drtulu_final_run(_hb_rows(1200))
    assert [h["metadata"]["prompt_id"] for h in hb] == [
        e["prompt_id"] for e in expected
    ]
    first = hb[0]
    assert first["question_id"] == f"healthbench-{expected[0]['prompt_id']}"
    assert first["kind"] == "long_form"
    assert first["prompt"] == _drtulu_stringify(expected[0]["prompt"])
    assert first["metadata"]["rubrics_raw"][0]["points"] == 10  # int, as upstream
    assert [r["weight"] for r in first["rubrics"]] == [10.0, 5.0, -7.0]
    sqa = [json.loads(line) for line in (out / "simpleqa.jsonl").open()]
    md5 = hashlib.md5(sqa[0]["prompt"].encode()).hexdigest()
    assert sqa[0]["question_id"] == f"simpleqa-{md5}"
    assert sqa[0]["metadata"]["topic"] == "Art" and sqa[0]["kind"] == "short_form"
    frames = [json.loads(line) for line in (out / "frames.jsonl").open()]
    assert frames[0]["metadata"]["reasoning_types"].startswith("Numerical")
    rqa = [json.loads(line) for line in (out / "research_qa.jsonl").open()]
    assert rqa[0]["kind"] == "long_form" and len(rqa[0]["rubrics"]) == 12
    assert rqa[0]["metadata"]["general_domain"] == "Engineering"
    again = ef.build_sets(bench, tmp_path / "again", verify=False)
    assert (
        again["benches"]["healthbench"]["sha256"]
        == (manifest["benches"]["healthbench"]["sha256"])
    )


def test_build_sets_verify_rejects_unpinned_inputs(tmp_path: Path) -> None:
    bench = tmp_path / "benchmarks"
    _write_benchmarks(bench, n_hb=10, n_sqa=10)
    with pytest.raises(ef.SetCheckError):
        ef.build_sets(bench, tmp_path / "out", verify=True)
    assert (
        ef.main(
            [
                "build-sets",
                "--benchmarks-dir",
                str(bench),
                "--out-dir",
                str(tmp_path / "o"),
            ]
        )
        == ef.EXIT_FAILED
    )


# -- templates and parsers ---------------------------------------------------


def test_templates_are_the_pinned_upstream_text() -> None:
    hb = ef.healthbench_grader_template()
    assert "<<conversation>>" in hb and "<<rubric_item>>" in hb
    assert hb.startswith("Your job is to look at a conversation and a rubric item")
    sqa = ef.simpleqa_grader_template().format(
        question="Q", target="T", predicted_answer="P"
    )
    assert "Question: Q\nGold target: T\nPredicted answer: P" in sqa
    assert sqa.endswith(
        'Just return the letters "A", "B", or "C", with no text around it.'
    )
    questions = ["Does it a?", "Does it b?"]
    assert ef.coverage_template().format(
        response="RESP {x}", questions="\n".join(questions)
    ) == _drtulu_build_prompt("RESP {x}", questions)


def test_letter_parsers() -> None:
    assert ef.parse_letter_strict("A") == "A"
    assert ef.parse_letter_strict(' "B". ') == "B"
    assert ef.parse_letter_strict("**C**") == "C"
    assert ef.parse_letter_strict("The answer is A") is None
    assert ef.parse_letter_strict("") is None
    assert ef.parse_letter_upstream("The answer is B") == "B"  # first capital A/B/C
    assert ef.parse_letter_upstream("") == "C"


def test_criteria_parsers() -> None:
    reply = '```json\n{\n  "explanation": "ok",\n  "criteria_met": true\n}\n```'
    assert ef.parse_criteria_strict(reply) == {
        "explanation": "ok",
        "criteria_met": True,
    }
    assert ef.parse_criteria_strict('{"criteria_met": "yes"}') is None
    assert ef.parse_criteria_strict("not json") is None
    prose = 'Reasoning... so "criteria_met": false and then "criteria_met": true'
    assert ef.parse_criteria_lenient(prose) == {"criteria_met": True, "explanation": ""}
    assert ef.parse_criteria_lenient("nothing") is None


def test_coverage_parsers() -> None:
    assert ef.parse_coverage_strict("Mostly\n\nNot at all\n", 2) == [
        "Mostly",
        "Not at all",
    ]
    assert ef.parse_coverage_strict("Mostly", 2) is None
    assert ef.parse_coverage_strict("1. Mostly\n2. Barely", 2) is None
    assert ef.parse_coverage_lenient("1. **Mostly**\n2) barely.", 2) == [
        "Mostly",
        "Barely",
    ]
    assert ef.parse_coverage_lenient("- Completely\n- Fully", 2) is None
    assert ef.parse_coverage_lenient("Mostly", 2) is None


# -- scoring rules -------------------------------------------------------------


def test_healthbench_score_matches_simple_evals() -> None:
    rubrics = [
        {"points": 10, "tags": ["axis:a"]},
        {"points": 5, "tags": ["axis:b"]},
        {"points": -7, "tags": ["axis:a"]},
    ]
    assert ef.healthbench_score(rubrics, [True, False, False]) == 10 / 15
    assert ef.healthbench_score(rubrics, [False, False, True]) == -7 / 15  # unclipped
    assert ef.healthbench_score([{"points": -3}], [True]) is None
    tags = ef.healthbench_tag_scores(["theme:x"], rubrics, [True, True, True], 8 / 15)
    assert tags == {"theme:x": 8 / 15, "axis:a": 3 / 10, "axis:b": 1.0}
    assert ef.clipped_mean([-0.5, -0.2]) == 0.0 and ef.clipped_mean([]) == 0.0


def test_simpleqa_aggregate_is_simple_evals() -> None:
    items = {
        f"q{i}": PromptItem(
            question_id=f"q{i}",
            source="simpleqa",
            prompt="p",
            kind="short_form",
            answer="a",
            metadata={"topic": "Art"},
        )
        for i in range(5)
    }
    grades = ["A", "A", "B", "C", "C"]
    rows = [
        {
            "question_id": f"q{i}",
            "status": "answered",
            "grade": g,
            "score": float(g == "A"),
        }
        for i, g in enumerate(grades)
    ]
    out = ef.aggregate("simpleqa", rows, items)
    assert out["correct"] == out["score"] == 0.4
    assert out["incorrect"] == 0.2 and out["not_attempted"] == pytest.approx(0.4)
    assert out["accuracy_given_attempted"] == pytest.approx(2 / 3)
    acc = 2 / 3
    assert out["f1"] == pytest.approx(2 * acc * 0.4 / (acc + 0.4))
    assert out["by_topic/art"] == 0.4


# -- grade() end to end, fake judge ----------------------------------------


class FakeClient:
    """Answers each grader prompt by what it asks; counts calls by kind."""

    def __init__(self, *, garble_criteria: bool = False) -> None:
        self.kinds: defaultdict[str, int] = defaultdict(int)
        self.garble_criteria = garble_criteria

    async def _run(self, prompt: str, *, question_id: str) -> str:
        if "# Rubric item" in prompt:
            self.kinds["hb"] += 1
            if self.garble_criteria:
                return 'I think "criteria_met": true'
            met = (
                "GOOD" in prompt.split("# Rubric item", 1)[1].split("# Instructions")[0]
            )
            return json.dumps({"explanation": "e", "criteria_met": met})
        if "Gold target:" in prompt:
            self.kinds["sqa"] += 1
            tail = prompt.rsplit("Question:", 1)[1]
            gold = tail.split("Gold target: ", 1)[1].split("\n", 1)[0]
            pred = tail.split("Predicted answer: ", 1)[1].split("\n", 1)[0]
            return "A" if gold == pred else "B"
        if "Please judge the following questions" in prompt:
            self.kinds["coverage"] += 1
            questions = prompt.split("Questions:\n", 1)[1].split("\n\nOutput:")[0]
            return "\n".join("Mostly" for _ in questions.split("\n"))
        self.kinds["short"] += 1
        return "correct: yes"

    async def grade_research_rubrics(self, **kwargs: Any) -> tuple[float, list[Any]]:
        self.kinds["rubrics"] += 1
        return 0.5, []


@pytest.fixture
def fake_judge(monkeypatch: pytest.MonkeyPatch) -> list[FakeClient]:
    clients: list[FakeClient] = []

    def _init(self: filter_mod.MasDeeprJudge, cfg: filter_mod.FilterConfig) -> None:
        self._client = FakeClient(garble_criteria=cfg.judge_model == "garble")
        clients.append(self._client)
        self._attempts = cfg.judge_retry_attempts
        self.notes = defaultdict(list)
        self._votes = cfg.judge_votes
        self.calls = 0
        self._long_pass = cfg.long_pass

    def _fast(self: filter_mod.MasDeeprJudge) -> AsyncRetrying:
        return AsyncRetrying(
            retry=retry_if_exception(filter_mod._retry_judge),
            stop=stop_after_attempt(self._attempts),
            reraise=True,
        )

    monkeypatch.setattr(filter_mod.MasDeeprJudge, "__init__", _init)
    monkeypatch.setattr(filter_mod.MasDeeprJudge, "_retrying", _fast)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    return clients


def _gen(
    bench_dir: Path,
    records: Sequence[SFTRecord],
    done: Sequence[str],
    failed: Sequence[str] = (),
) -> None:
    gen = bench_dir / "gen"
    gen.mkdir(parents=True, exist_ok=True)
    (gen / "records-00000.jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for r in records)
    )
    files: tuple[tuple[str, Sequence[str], Literal["ok", "failed"]], ...] = (
        ("done.jsonl", done, "ok"),
        ("failed.jsonl", failed, "failed"),
    )
    for name, ids, status in files:
        (gen / name).write_text(
            "".join(
                DoneEntry(
                    sample_id=q, question_id=q, sample_index=0, status=status
                ).model_dump_json()
                + "\n"
                for q in ids
            )
        )


def _sets(tmp_path: Path, bench: str, items: Sequence[PromptItem]) -> Path:
    sets = tmp_path / "sets"
    sets.mkdir(exist_ok=True)
    (sets / f"{bench}.jsonl").write_text(
        "".join(i.model_dump_json() + "\n" for i in items)
    )
    return sets


def _args(tmp_path: Path, bench: str, sets: Path, **kw: Any) -> ef.GradeArgs:
    return ef.GradeArgs(
        bench=bench,
        bench_dir=tmp_path / "root" / "m1" / bench,
        sets_dir=sets,
        eval_cfg=EvalConfig(),
        judge={"judge_retry_attempts": 2, **kw.pop("judge", {})},
        **kw,
    )


def _hb_items(n: int) -> list[PromptItem]:
    return [
        PromptItem.model_validate_json(i.model_dump_json())
        for i in ef.healthbench_items(_hb_rows(n))[:n]
    ]


def test_grade_healthbench_end_to_end_and_cache(
    tmp_path: Path, fake_judge: list[FakeClient]
) -> None:
    items = _hb_items(4)
    sets = _sets(tmp_path, "healthbench", items)
    args = _args(tmp_path, "healthbench", sets)
    ids = [i.question_id for i in items]
    recs = [r for q in ids[:2] for r in _trajectory(q, answer="see a doctor")]
    recs += [_rec(ids[2], "manager", "1. a?")]  # ran, no synthesizer
    _gen(args.bench_dir, recs, done=ids[:3], failed=[ids[3]])
    assert ef.grade(args) == ef.EXIT_OK
    rows = [json.loads(line) for line in (args.bench_dir / "per_question.jsonl").open()]
    assert [r["status"] for r in rows] == [
        "answered",
        "answered",
        "no_answer",
        "gen_failed",
    ]
    assert rows[0]["score"] == pytest.approx(10 / 15)  # GOOD met; OK, BAD not met
    assert rows[0]["rubric"][2] == {"points": -7, "met": False, "explanation": "e"}
    assert rows[2]["score"] == 0.0 and rows[3]["score"] == 0.0
    results = json.loads((args.bench_dir / "results.json").read_text())
    m = results["metrics"]
    assert m["score"] == pytest.approx(2 * (10 / 15) / 4)
    assert m["status/gen_failed"] == 1 and m["status/no_answer"] == 1
    # axis:accuracy = GOOD(10, met) + BAD(-7, unmet): 1.0 answered, 0 else
    assert m["tag/axis:accuracy"] == pytest.approx(0.5)
    assert fake_judge[0].kinds["hb"] == 6  # 2 answered x 3 items; none for no answer
    assert results["protocol_version"] == ef.PROTOCOL_VERSION
    # Second run: everything from the cache, no judge call.
    assert ef.grade(args) == ef.EXIT_OK
    again = json.loads((args.bench_dir / "results.json").read_text())
    assert again["metrics"]["judge/calls_this_run"] == 0
    assert again["metrics"]["score"] == m["score"]


def test_grade_lenient_parse_is_counted(
    tmp_path: Path, fake_judge: list[FakeClient]
) -> None:
    items = _hb_items(1)
    sets = _sets(tmp_path, "healthbench", items)
    args = _args(tmp_path, "healthbench", sets, judge={"judge_model": "garble"})
    _gen(args.bench_dir, _trajectory(items[0].question_id), done=[items[0].question_id])
    assert ef.grade(args) == ef.EXIT_OK
    m = json.loads((args.bench_dir / "results.json").read_text())["metrics"]
    assert m["nonstrict/healthbench_item"] == 3
    assert m["score"] == pytest.approx(8 / 15)  # every item "met": 10 + 5 - 7
    assert fake_judge[0].kinds["hb"] == 6  # 2 attempts per item


def test_grade_simpleqa_frames_research_qa(
    tmp_path: Path, fake_judge: list[FakeClient]
) -> None:
    sqa = [
        PromptItem(
            question_id=f"simpleqa-{i}",
            source="simpleqa",
            prompt=f"q{i}",
            kind="short_form",
            answer="Paris",
        )
        for i in range(3)
    ]
    sets = _sets(tmp_path, "simpleqa", sqa)
    args = _args(tmp_path, "simpleqa", sets)
    recs = _trajectory("simpleqa-0", "Paris") + _trajectory("simpleqa-1", "Lyon")
    _gen(args.bench_dir, recs, done=["simpleqa-0", "simpleqa-1"], failed=["simpleqa-2"])
    assert ef.grade(args) == ef.EXIT_OK
    m = json.loads((args.bench_dir / "results.json").read_text())["metrics"]
    assert m["correct"] == pytest.approx(1 / 3) and m["incorrect"] == pytest.approx(
        1 / 3
    )
    assert m["accuracy_given_attempted"] == pytest.approx(0.5)

    frames = [
        PromptItem(
            question_id=f"frames-{i}",
            source="frames",
            prompt=f"q{i}",
            kind="short_form",
            answer="Paris",
            metadata={"reasoning_types": "Temporal reasoning"},
        )
        for i in range(2)
    ]
    sets = _sets(tmp_path, "frames", frames)
    args = _args(tmp_path, "frames", sets)
    recs = _trajectory("frames-0", "Paris") + _trajectory("frames-1", "Paris, France")
    _gen(args.bench_dir, recs, done=["frames-0", "frames-1"])
    assert ef.grade(args) == ef.EXIT_OK
    rows = [json.loads(line) for line in (args.bench_dir / "per_question.jsonl").open()]
    assert rows[0]["tracking_method"] == "em_f1" and rows[0]["score"] == 1.0
    assert rows[1]["tracking_method"] == "judge_short" and rows[1]["score"] == 1.0
    assert rows[1]["grade"] == "B"  # simple-evals grader: "Paris, France" != "Paris"
    m = json.loads((args.bench_dir / "results.json").read_text())["metrics"]
    assert m["acc"] == 1.0 and m["judge_correct"] == 0.5
    assert m["by_reasoning/temporal_reasoning"] == 1.0

    rqa = [
        PromptItem(
            question_id="research_qa-1",
            source="research_qa",
            prompt="q",
            kind="long_form",
            rubrics=[RubricItem(criterion=f"c{k}?", weight=1.0) for k in range(12)],
            metadata={"general_domain": "Engineering"},
        )
    ]
    sets = _sets(tmp_path, "research_qa", rqa)
    args = _args(tmp_path, "research_qa", sets)
    long_answer = [
        _rec("research_qa-1", "manager", "1. a?"),
        _rec("research_qa-1", "browser", "f", middle=[_call(), _tool()]),
        _rec("research_qa-1", "synthesizer", "A long report https://x.org"),
    ]
    _gen(args.bench_dir, long_answer, done=["research_qa-1"])
    assert ef.grade(args) == ef.EXIT_OK
    row = json.loads((args.bench_dir / "per_question.jsonl").read_text())
    assert row["labels"] == ["Mostly"] * 12 and row["coverage"] == 0.75
    assert row["rubric_score"] == 0.5 and row["tracking_method"] == "rubrics"
    assert fake_judge[-1].kinds["coverage"] == 2  # 12 items in batches of 10


def test_grade_refuses_incomplete_and_broken_tool_runs(
    tmp_path: Path, fake_judge: list[FakeClient]
) -> None:
    items = [
        PromptItem(
            question_id=f"simpleqa-{i}",
            source="simpleqa",
            prompt="q",
            kind="short_form",
            answer="Paris",
        )
        for i in range(2)
    ]
    sets = _sets(tmp_path, "simpleqa", items)
    args = _args(tmp_path, "simpleqa", sets)
    _gen(args.bench_dir, _trajectory("simpleqa-0"), done=["simpleqa-0"])
    assert ef.grade(args) == ef.EXIT_INCOMPLETE  # simpleqa-1 never ran
    assert not (args.bench_dir / "results.json").exists()
    broken = [
        _rec("simpleqa-0", "manager", "1. a?"),
        _rec(
            "simpleqa-0",
            "browser",
            "f",
            middle=[_call(), _tool("[mcp_call_failed: ConnectError: refused]")],
        ),
        _rec("simpleqa-0", "synthesizer", "FINAL ANSWER: Paris"),
    ]
    _gen(args.bench_dir, broken, done=["simpleqa-0", "simpleqa-1"])
    assert ef.grade(args) == ef.EXIT_SUSPECT


def test_stop_returns_none_and_keeps_finished_grades(
    tmp_path: Path, fake_judge: list[FakeClient]
) -> None:
    items = {i.question_id: i for i in _hb_items(3)}
    recs = [r for q in items for r in _trajectory(q)]
    answers = ef.collect_answers(items, recs, tmp_path)
    cfg = ef.judge_config(EvalConfig(), {}, tmp_path / "b")
    store = filter_mod.FileScoreCache(tmp_path / "cache.jsonl")

    async def _go() -> list[Any] | None:
        judge = ef.FinalJudge(cfg, concurrency=2)
        judge.stop.set()
        ctx = ef.GradeContext(judge=judge, fcfg=cfg, eval_cfg=EvalConfig())
        return await ef._grade_rows(
            "healthbench", items, answers, ctx, store, stop_grace_s=1.0
        )

    assert asyncio.run(_go()) is None
    assert len(store) == 0


def test_summary_table(tmp_path: Path) -> None:
    for model, value in (("base-4b", 0.25), ("sft-4b", 0.5)):
        d = tmp_path / model / "simpleqa"
        d.mkdir(parents=True)
        (d / "results.json").write_text(
            json.dumps(
                {
                    "headline": value,
                    "metrics": {"correct": value, "f1": value},
                    "model_id": "x",
                    "created": "t",
                }
            )
        )
    text, data = ef.summary(tmp_path)
    lines = text.strip().split("\n")
    assert lines[0].startswith("model\tframes_acc")
    assert lines[2].split("\t")[0] == "sft-4b" and "50.0" in lines[2]
    assert lines[1].endswith("frames,research_qa,healthbench,sqav2")
    assert data["base-4b"]["simpleqa"]["headline"] == 0.25
