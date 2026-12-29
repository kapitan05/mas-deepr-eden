import csv
import json
from pathlib import Path

from mas_deepr_eden.sft.data_report import (
    exclusion_ids,
    final_answer,
    leakage,
    main,
    record_role,
)


def _item(qid: str, source: str, prompt: str, answer: str = "x") -> str:
    return json.dumps(
        {
            "question_id": qid,
            "source": source,
            "prompt": prompt,
            "kind": "short_form",
            "answer": answer,
            "answer_aliases": [],
            "rubrics": None,
            "metadata": {},
        }
    )


def _record(qid: str, role: str, seq: int, text: str, sample: str = "") -> str:
    return json.dumps(
        {
            "record_id": f"{qid}:{role}:0",
            "question_id": qid,
            "source": "musique",
            "role": role,
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": text},
            ],
            "tools": [],
            "teacher_model": "t",
            "metadata": {"first_seq": seq, "sample_id": sample or qid},
        }
    )


def test_record_role_and_final_answer() -> None:
    assert record_role("musique-1:browser:3") == "browser"
    assert record_role("weird") == "other"
    recs = [json.loads(_record("q", "manager", 1, "plan"))]
    recs.append(json.loads(_record("q", "synthesizer", 9, "FINAL ANSWER: Paris")))
    assert final_answer(recs) == "FINAL ANSWER: Paris"
    assert final_answer(recs[:1]) == "plan"  # no synthesizer: last call
    assert final_answer([]) == ""


def test_leakage_exact_near_and_template_not_flagged() -> None:
    train = {
        "t1": "Which film has the director who was born earlier, Alpha or Beta?",
        "t2": "What is the capital of the country where the Eiffel Tower stands today?",
        "t3": "Describe the role of protein ratios in testosterone production in men "
        "with recent studies",
    }
    evals = {
        "dev": {
            "e1": "What is the capital of the country where the Eiffel Tower "
            "stands today?!",  # punctuation only
            "e2": "Which film has the director who was born earlier, Gamma or Delta?",
            "e3": "Describe the role of protein ratios in testosterone production in "
            "men with recent studies and cite 10 papers",
            "t1": "unrelated text that shares only the id",
        }
    }
    r = leakage(train, evals, n=8, threshold=0.5)["sets"]["dev"]
    assert [x["eval_id"] for x in r["exact"]] == ["e1"]
    near = {x["eval_id"]: x for x in r["near"]}
    assert "e3" in near and near["e3"]["train_id"] == "t3"
    assert 0.6 <= near["e3"]["overlap"] < 0.75  # 7 of 11 8-grams
    # template question: shares "which film has the director who was born"
    # (one 8-gram of several) -> below 0.5
    assert "e2" not in near
    assert r["same_id"] == ["t1"]
    result = leakage(train, evals, n=8, threshold=0.5)
    assert exclusion_ids(result, min_overlap=0.6) == ["t1", "t2", "t3"]
    assert exclusion_ids(result, min_overlap=0.75) == ["t1", "t2"]  # exact + id


def test_leakage_cli_writes_exclusion(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(
        "\n".join(
            [
                _item("a", "musique", "Who wrote the novel that inspired the film X?"),
                _item("b", "musique", "Who painted the ceiling of the chapel in Rome?"),
                _item(
                    "dev1", "musique", "Who wrote the novel that inspired the film X"
                ),
            ]
        )
        + "\n"
    )
    dev = tmp_path / "dev.jsonl"
    dev.write_text(
        _item("dev1", "musique", "Who wrote the novel that inspired the film X") + "\n"
    )
    out = tmp_path / "rep"
    excl = tmp_path / "excl.jsonl"
    rc = main(
        [
            "leakage",
            "--prompts", str(prompts),
            "--exclude", str(dev),
            "--eval", f"dev={dev}",
            "--out-dir", str(out),
            "--exclusion-out", str(excl),
        ]
    )  # fmt: skip
    assert rc == 0
    rows = [json.loads(line) for line in excl.read_text().splitlines()]
    assert rows == [{"question_id": "a"}]  # dev1 itself is excluded from train
    assert "exact" in (out / "leakage.md").read_text()
    assert json.loads((out / "leakage.json").read_text())["train_questions"] == 2


def test_filter_report_outputs(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(
        "\n".join(
            [
                _item("q1", "musique", "Q one?", "A1"),
                _item("q2", "2wiki", "Q two?", "A2"),
                _item("q3", "2wiki", "Q three?", "A3"),
            ]
        )
        + "\n"
    )
    gen = tmp_path / "gen"
    gen.mkdir()
    (gen / "records-00000.jsonl").write_text(
        "\n".join(
            [
                _record("q1", "manager", 1, "plan"),
                _record("q1", "synthesizer", 5, "FINAL ANSWER: A1"),
                _record("q2", "synthesizer", 5, "FINAL ANSWER: wrong"),
                _record("q3", "synthesizer", 5, "FINAL ANSWER: A3", sample="q3#s1"),
            ]
        )
        + "\n"
    )
    verdicts = tmp_path / "v.jsonl"
    verdicts.write_text(
        "\n".join(
            json.dumps(v)
            for v in [
                {
                    "question_id": "q1",
                    "sample_index": 0,
                    "source": "musique",
                    "kept": True,
                    "score": 1.0,
                    "method": "em_f1",
                    "grounding": "exact",
                    "record_rejects": {"q1:browser:0": ["fetch_failed"]},
                },
                {
                    "question_id": "q2",
                    "sample_index": 0,
                    "source": "2wiki",
                    "kept": False,
                    "reason": "below_threshold",
                    "score": 0.0,
                    "method": "em_f1",
                    "judge_notes": ["NO | wrong person"],
                },
                {
                    "question_id": "q3",
                    "sample_index": 1,
                    "source": "2wiki",
                    "kept": False,
                    "reason": "not_best",
                    "score": 1.0,
                },
            ]
        )
        + "\n"
    )
    stats = tmp_path / "s.json"
    stats.write_text(
        json.dumps(
            {
                "input_questions": 3,
                "input_records": 4,
                "kept_questions": 1,
                "kept_records": 2,
                "input_trajectories": 3,
                "input_by_role": {"manager": 1, "synthesizer": 3},
                "kept_by_role": {"manager": 1, "synthesizer": 1},
            }
        )
    )
    out = tmp_path / "report"
    rc = main(
        [
            "filter",
            "--verdicts", str(verdicts), "--stats", str(stats),
            "--prompts", str(prompts), "--records-dir", str(gen),
            "--out-dir", str(out), "--per-reason", "2",
        ]
    )  # fmt: skip
    assert rc == 0
    md = (out / "filter_report.md").read_text()
    assert "below_threshold" in md and "not_best" in md
    assert "FINAL ANSWER: wrong" in md  # example shows the final answer
    assert "scored line: wrong" in md  # ...and the line EM/F1 scored
    assert "`not_best`: another sample" in md  # glossary
    assert "judge (tail): NO | wrong person" in md  # judge note in examples
    assert "| fetch_failed | 0 | 1 | 0 | 0 |" in md  # record reject by role
    rep = json.loads((out / "filter_report.json").read_text())
    assert rep["aggregate"]["reasons"] == {
        "kept": 1,
        "below_threshold": 1,
        "not_best": 1,
    }
    assert rep["aggregate"]["by_source"]["2wiki"]["kept_questions"] == 0
    with (out / "audit_sheet.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert {r["sample_id"] for r in rows} == {"q1", "q2", "q3#s1"}
    by_id = {r["sample_id"]: r for r in rows}
    assert by_id["q3#s1"]["final_answer"] == "FINAL ANSWER: A3"
    assert by_id["q1"]["label_answer_correct"] == ""
    assert by_id["q1"]["scored_line"] == "A1"
    html = (out / "review.html").read_text()
    assert "q3#s1" in html and "below_threshold" in html
