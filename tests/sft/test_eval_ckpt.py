"""eval_ckpt: eval sets, probe scoring, per-set metrics, selection, prune."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mas_deepr_eden.sft.eval_ckpt import (
    EvalConfig,
    ProbeCase,
    ProbeReply,
    aggregate_probe,
    indomain_set,
    main,
    probe_cases,
    progress_score,
    prune,
    question_to_item,
    score_probe,
    score_set,
    score_step,
    step_of,
)
from mas_deepr_eden.sft.export_llamafactory import is_validation
from mas_deepr_eden.sft.filter import Scored, group_trajectories
from mas_deepr_eden.sft.schema import ChatMessage, PromptItem, SFTRecord
from tests.sft.test_filter import _item, _rec, _trajectory

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "wikipedia_search",
            "parameters": {"type": "object", "required": ["query"]},
        },
    }
]


def _pool(n: int) -> list[PromptItem]:
    sources = ("musique", "2wiki", "popqa", "openscholar")
    return [
        PromptItem(
            question_id=f"q{i}",
            source=sources[i % 4],
            prompt="p",
            kind="long_form" if sources[i % 4] == "openscholar" else "short_form",
            answer=None if sources[i % 4] == "openscholar" else "a",
        )
        for i in range(n)
    ]


def test_indomain_set_uses_only_validation_questions_and_mixes_sources() -> None:
    picked = indomain_set(_pool(2000), val_fraction=0.05, n_short=12, n_long=5)
    assert all(is_validation(i.question_id, 0.05) for i in picked)
    short = [i for i in picked if i.kind == "short_form"]
    assert len(short) == 12 and len([i for i in picked if i.kind == "long_form"]) == 5
    assert {i.source for i in short} == {"musique", "2wiki", "popqa"}
    again = indomain_set(_pool(2000), val_fraction=0.05, n_short=12, n_long=5)
    assert [i.question_id for i in again] == [i.question_id for i in picked]


def test_question_to_item_keeps_rubrics() -> None:
    rubric = SimpleNamespace(criterion="c", weight=2.0)
    question = SimpleNamespace(
        question_id="rqa-1",
        source="research_qa",
        prompt="p",
        answer=None,
        answer_aliases=[],
        rubrics=[rubric],
        split="test",
    )
    item = question_to_item(question)
    assert item.kind == "long_form" and item.rubrics and item.rubrics[0].weight == 2.0
    frames = question_to_item(
        SimpleNamespace(**{**vars(question), "rubrics": None, "answer": "x"})
    )
    assert frames.kind == "short_form" and frames.answer == "x"


def _case(role: str, target: ChatMessage) -> ProbeCase:
    return ProbeCase(record_id="r", role=role, messages=[], tools=TOOLS, target=target)


def test_score_probe_tool_call_checks() -> None:
    target = ChatMessage.model_validate(
        {
            "role": "assistant",
            "content": "why",
            "tool_calls": [
                {"id": "1", "function": {"name": "wikipedia_search", "arguments": "{}"}}
            ],
        }
    )
    case = _case("browser", target)
    good = score_probe(
        case,
        ProbeReply(
            content="reason", tool_calls=[("wikipedia_search", '{"query": "x"}')]
        ),
    )
    assert good["action_match"] == 1 and good["args_valid"] == 1
    assert good["tool_name_valid"] == 1 and good["reason_written"] == 1
    bad = score_probe(case, ProbeReply(content="", tool_calls=[("web_search", "{")]))
    assert bad["tool_name_valid"] == 0 and bad["args_valid"] == 0
    assert bad["reason_written"] == 0
    missing = score_probe(case, ProbeReply(tool_calls=[("wikipedia_search", "{}")]))
    assert missing["args_valid"] == 0  # required "query" absent
    leaked = score_probe(case, ProbeReply(content="<tool_call>{...}"))
    assert leaked["action_match"] == 0 and leaked["raw_tool_call_text"] == 1


def test_score_probe_final_answer_and_aggregate() -> None:
    case = _case(
        "synthesizer", ChatMessage(role="assistant", content="FINAL ANSWER: x")
    )
    replies = [ProbeReply(content="FINAL ANSWER: y"), ProbeReply(error="Timeout")]
    metrics = aggregate_probe([case, case], replies)
    assert metrics["probe/synthesizer/final_answer"] == 1.0
    assert metrics["probe/all/error"] == 0.5
    assert metrics["probe/all/n"] == 2.0


def test_probe_cases_cut_before_an_assistant_turn() -> None:
    records = [
        SFTRecord.model_validate(
            {
                **_rec(f"q{i}", "browser", "done").model_dump(),
                "record_id": f"q{i}:browser:0",
            }
        )
        for i in range(5)
    ]
    cases = probe_cases(records, per_role=3)
    assert len(cases) == 3
    for case in cases:
        assert case.target.role == "assistant"
        assert case.messages and case.messages[-1].role != "assistant"


def _write(path: Path, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(r + "\n" for r in rows))


def test_score_step_counts_missing_questions_as_wrong(tmp_path: Path) -> None:
    sets = tmp_path / "sets"
    items = [_item("a", "Paris"), _item("b", "Rome"), _item("c", "Oslo")]
    items.append(
        PromptItem(question_id="d", source="openscholar", prompt="q", kind="long_form")
    )
    _write(sets / "indomain.jsonl", [i.model_dump_json() for i in items])
    records = (
        _trajectory("a", "Paris")
        + _trajectory("b", "Berlin")
        + _trajectory("d", "See https://x.org/p for details")
    )
    step = tmp_path / "eval" / "step-150"
    _write(
        step / "gen" / "indomain" / "records-00000.jsonl",
        [r.model_dump_json() for r in records],
    )
    (step / "probe.json").write_text(json.dumps({"probe/all/n": 3.0}))
    metrics = score_step(step, EvalConfig(sets_dir=sets))
    assert metrics["eval/indomain/short/acc"] == pytest.approx(1 / 3)  # c never ran
    assert metrics["eval/indomain/ran"] == pytest.approx(3 / 4)
    assert metrics["eval/indomain/long/answered_cited"] == 1.0
    assert metrics["eval/indomain/by_source/musique"] == pytest.approx(
        metrics["eval/indomain/short/score"]
    )
    assert metrics["probe/all/n"] == 3.0
    assert "progress/interim" not in metrics  # frames / research_qa missing


def test_graded_long_failures_count_zero() -> None:
    """Judged: a long question that failed or never ran scores 0, not skipped
    (1 x 0.8 + 3 failures = 0.2, not 0.8). No judge: no long score at all."""
    items = {q: _item(q, None, source="research_qa") for q in ("a", "b", "c", "d")}
    records = [
        r
        for q in ("a", "b", "c")
        for r in _trajectory(q, "See https://x.org", source="research_qa")
    ]
    ran = {t.question_id: t for t in group_trajectories(records)}
    judged: dict[str, Scored | str] = {
        "a": Scored(ran["a"], 0.8, "rubrics"),
        "b": "no_synthesizer",
        "c": "grading_error",
    }  # d never ran
    cfg = EvalConfig()
    graded = score_set("research_qa", items, records, judged, cfg, judged=True)
    assert graded["eval/research_qa/long/score"] == pytest.approx(0.2)
    assert graded["eval/research_qa/by_source/research_qa"] == pytest.approx(0.2)
    no_judge: dict[str, Scored | str] = {"a": "no_judge", "b": "no_synthesizer"}
    interim = score_set("research_qa", items, records, no_judge, cfg)
    assert "eval/research_qa/long/score" not in interim
    assert "eval/research_qa/by_source/research_qa" not in interim


def test_progress_score_needs_every_part() -> None:
    parts = {
        "eval/frames/short/acc": 0.4,
        "eval/research_qa/long/answered_cited": 0.8,
        "eval/indomain/short/acc": 0.0,  # not part of the score
    }
    assert progress_score(parts, graded=False) == pytest.approx(0.6)
    assert progress_score({"eval/frames/short/acc": 0.4}, graded=False) is None
    assert progress_score({}, graded=True) is None


def test_prune_keeps_best_final_and_marked(tmp_path: Path) -> None:
    root = tmp_path / "evals"
    for step, score in ((100, 0.1), (200, 0.5), (300, 0.3), (400, 0.2), (500, 0.0)):
        d = root / f"step-{step}"
        d.mkdir(parents=True)
        (d / "model.safetensors").write_text("w")
        (d / "metrics.json").write_text(json.dumps({"progress/interim": score}))
    (root / "step-400" / "KEEP").write_text("")
    final = root / "step-600-final"
    final.mkdir()
    (final / "model.safetensors").write_text("w")
    (final / "metrics.json").write_text(json.dumps({"progress/interim": 0.0}))
    prune(root, keep=2)
    left = sorted(p.parent.name for p in root.glob("*/model.safetensors"))
    assert left == ["step-200", "step-300", "step-400", "step-600-final"]
    assert step_of(final) == 600


def test_cli_score_eval_root_writes_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    sets = tmp_path / "sets"
    _write(sets / "frames.jsonl", [_item("f1", "x").model_dump_json()])
    step = tmp_path / "evals" / "step-10"
    _write(
        step / "gen" / "frames" / "records-00000.jsonl",
        [r.model_dump_json() for r in _trajectory("f1", "x")],
    )
    assert (
        main(
            [
                "score",
                "--eval-root",
                str(tmp_path / "evals"),
                "--set",
                f"sets_dir={sets}",
            ]
        )
        == 0
    )
    metrics = json.loads((step / "metrics.json").read_text())
    assert metrics["eval/frames/short/acc"] == 1.0


def test_grade_with_dead_judge_writes_no_graded_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every judge call fails -> GradingFailedError, not 10 questions at 0."""
    from mas_deepr_eden.sft import eval_ckpt
    from mas_deepr_eden.sft import filter as filter_mod

    class DeadJudge:
        def __init__(self, cfg: object) -> None:
            self.notes: dict[str, list[str]] = {}

        async def grade_long(self, **_: object) -> bool:
            raise ConnectionError("judge down")

    monkeypatch.setattr(filter_mod, "MasDeeprJudge", DeadJudge)
    sets = tmp_path / "sets"
    qids = [f"r{i}" for i in range(10)]
    _write(
        sets / "research_qa.jsonl",
        [_item(q, None, source="research_qa").model_dump_json() for q in qids],
    )
    step = tmp_path / "evals" / "step-5"
    _write(
        step / "gen" / "research_qa" / "records-00000.jsonl",
        [
            r.model_dump_json()
            for q in qids
            for r in _trajectory(q, "See https://x.org", source="research_qa")
        ],
    )
    cfg = EvalConfig(sets_dir=sets)
    with pytest.raises(eval_ckpt.GradingFailedError):
        eval_ckpt.grade_step(step, cfg, {"judge_base_url": "http://localhost:9/v1"})
    assert not (step / "graded.json").exists()


def test_score_refuses_when_the_tool_server_broke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Most browser calls failed in transport -> metrics.suspect.json, exit 2."""
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    sets = tmp_path / "sets"
    _write(
        sets / "frames.jsonl", [_item(f"f{i}", "x").model_dump_json() for i in range(3)]
    )
    step = tmp_path / "evals" / "step-7"
    failed = "[mcp_call_failed: ConnectError]"
    _write(
        step / "gen" / "frames" / "records-00000.jsonl",
        [
            r.model_dump_json()
            for i in range(3)
            for r in _trajectory(f"f{i}", "x")
            if r.role != "browser"
        ]
        + [
            _rec(
                f"f{i}",
                "browser",
                "finding",
                middle=[
                    {
                        "role": "assistant",
                        "content": "why",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "function": {
                                    "name": "wikipedia_search",
                                    "arguments": "{}",
                                },
                            }
                        ],
                    },
                    {"role": "tool", "content": failed, "tool_call_id": "c1"},
                ],
            ).model_dump_json()
            for i in range(3)
        ],
    )
    cfg_path = tmp_path / "eval.yaml"
    cfg_path.write_text(f"sets_dir: {sets}\n")
    rc = main(["score", "--config", str(cfg_path), "--step-dir", str(step)])
    assert rc == 2
    assert not (step / "metrics.json").exists()
    suspect = json.loads((step / "metrics.suspect.json").read_text())
    assert suspect["eval/frames/tools/transport_failed"] == 1.0


def test_tool_errors_are_the_models_fault_not_the_servers() -> None:
    from mas_deepr_eden.sft.eval_ckpt import _transport_failure

    assert _transport_failure("[mcp_call_failed: ConnectError: refused]")
    assert _transport_failure("[mcp_call_failed: ReadTimeout: ]")
    assert not _transport_failure("[mcp_call_failed: ToolError: bad query]")
    assert not _transport_failure("Paris is the capital")


def test_log_backfills_wandb_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Step 0 is scored before the SFT run exists; `log` sends it later."""
    from mas_deepr_eden.sft import eval_ckpt

    calls: list[tuple[int, str]] = []

    def fake_log(
        metrics: object, *, step: int, run_id: str, group: str, label: str
    ) -> bool:
        calls.append((step, label))
        return True

    monkeypatch.setattr(eval_ckpt, "log_wandb", fake_log)
    sft = tmp_path / "sft"
    step0 = sft / "evals" / "step-0"
    step0.mkdir(parents=True)
    (step0 / "metrics.json").write_text(json.dumps({"progress/interim": 0.1}))
    (step0 / "graded.json").write_text(json.dumps({"progress/graded": 0.2}))
    (sft / "wandb_run.json").write_text(json.dumps({"run_id": "r1", "group": "g"}))
    args = ["log", "--eval-root", str(sft / "evals"), "--sft-output-dir", str(sft)]
    assert main(args) == 0 and calls == [(0, "eval"), (0, "graded")]
    assert main(args) == 0 and len(calls) == 2  # markers: not sent twice
    assert main(["log", "--eval-root", str(sft / "evals")]) == 1  # no identity


def test_summary_rows_show_state_and_numbers(tmp_path: Path) -> None:
    root = tmp_path / "evals"
    for name in ("step-0", "step-300", "step-1000", "step-1500-final"):
        (root / name).mkdir(parents=True)
    (root / "step-0" / "metrics.json").write_text(
        json.dumps({"progress/interim": 0.25})
    )
    (root / "step-0" / "graded.json").write_text(json.dumps({"progress/graded": 0.5}))
    (root / "step-300" / "metrics.suspect.json").write_text("{}")
    (root / "step-1000" / ".lock").mkdir()
    rc = main(["summary", "--eval-root", str(root)])
    assert rc == 0
    rows = [r.split("\t") for r in (root / "SUMMARY.tsv").read_text().splitlines()]
    assert rows[0][:4] == ["step", "state", "interim", "graded"]
    assert [r[:2] for r in rows[1:]] == [
        ["step-0", "graded"],
        ["step-300", "SUSPECT"],
        ["step-1000", "running"],
        ["step-1500-final", "todo"],
    ]
    assert rows[1][2:4] == ["0.250", "0.500"]
