import json
from pathlib import Path

from mas_deepr_eden.thesis.final import breakdown, final_section, paired, tool_bucket


def _short(qid: str, grade: str, tools: int, pred: str = "x") -> dict[str, object]:
    return {
        "question_id": qid,
        "status": "answered",
        "score": 1.0 if grade == "A" else 0.0,
        "grade": grade,
        "predicted": pred,
        "n_tool_calls": tools,
        "answer_chars": 400,
    }


def _write(d: Path, rows: list[dict[str, object]], results: dict[str, object]) -> None:
    d.mkdir(parents=True)
    (d / "per_question.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "results.json").write_text(json.dumps(results))


def test_tool_bucket() -> None:
    assert [tool_bucket(n) for n in (0, 1, 2, 3, 5, 6, 9, 10, 40)] == [
        "0",
        "1-2",
        "1-2",
        "3-5",
        "3-5",
        "6-9",
        "6-9",
        "10+",
        "10+",
    ]


def test_breakdown_short_form_abstention_and_tools() -> None:
    rows = [
        _short("q1", "A", 3),
        _short("q2", "B", 1),
        _short("q3", "C", 1, "Unknown"),
        _short("q4", "C", 0, "unknown"),
    ]
    b = breakdown(rows, "simpleqa")
    assert b["n"] == 4 and b["score_mean"] == 0.25
    assert (b["correct"], b["incorrect"], b["not_attempted"]) == (0.25, 0.25, 0.5)
    assert b["not_attempted_top"] == [["unknown", 2]]
    assert b["no_tool_calls"] == 0.25 and b["tool_calls_median"] == 1.0
    assert b["score_by_tool_calls"] == {
        "0": {"n": 1, "score": 0.0},
        "1-2": {"n": 2, "score": 0.0},
        "3-5": {"n": 1, "score": 1.0},
    }


def test_breakdown_healthbench_themes_and_negatives() -> None:
    rows = [
        {
            "question_id": "h1",
            "status": "answered",
            "score": -0.5,
            "tags": ["theme:hedging", "axis:x"],
        },
        {
            "question_id": "h2",
            "status": "answered",
            "score": 0.5,
            "tags": ["theme:hedging"],
        },
        {
            "question_id": "h3",
            "status": "gen_failed",
            "score": 0.0,
            "tags": ["theme:global_health"],
        },
    ]
    b = breakdown(rows, "healthbench")
    assert b["negative"] == round(1 / 3, 4)
    assert b["status"] == {"answered": round(2 / 3, 4), "gen_failed": round(1 / 3, 4)}
    assert b["score_by_theme"] == {
        "global_health": {"n": 1, "score": 0.0},
        "hedging": {"n": 2, "score": 0.0},
    }


def test_paired_short_and_rubric() -> None:
    model = [
        _short("q1", "A", 2),
        _short("q2", "A", 2),
        _short("q3", "B", 2),
        _short("q9", "A", 1),
    ]
    base = [_short("q1", "A", 2), _short("q2", "B", 2), _short("q3", "A", 2)]
    p = paired(model, base, "frames")
    assert p["n"] == 3  # q9: model only
    assert (p["both_correct"], p["only_model"], p["only_base"], p["neither"]) == (
        1,
        1,
        1,
        0,
    )
    assert p["diff"] == 0.0
    long_m = [
        {"question_id": q, "score": s} for q, s in (("a", 0.8), ("b", 0.5), ("c", 0.31))
    ]
    long_b = [
        {"question_id": q, "score": s} for q, s in (("a", 0.6), ("b", 0.52), ("c", 0.4))
    ]
    p = paired(long_m, long_b, "research_qa")
    assert (p["model_better"], p["base_better"], p["tie"]) == (1, 1, 1)
    assert p["diff"] == round(0.5367 - 0.5067, 4)


def test_final_section_models_paired_and_smoke_skipped(tmp_path: Path) -> None:
    root = tmp_path / "eval_final"
    res = {
        "headline": 0.5,
        "model_id": "m",
        "metrics": {"judge_correct": 0.5, "status/answered": 2.0},
    }
    _write(
        root / "base-qwen3-8b-think" / "frames",
        [_short("q1", "A", 1), _short("q2", "C", 0)],
        res,
    )
    _write(
        root / "sft-x" / "frames",
        [_short("q1", "A", 3), _short("q2", "A", 4)],
        {**res, "headline": 1.0},
    )
    _write(root / "smoke-base" / "frames", [_short("q1", "A", 1)], res)
    (root / "sft-x" / "simpleqa").mkdir(parents=True)  # started, nothing written yet
    f = final_section(root)
    assert sorted(f["models"]) == ["base-qwen3-8b-think", "sft-x"]
    m = f["models"]["sft-x"]["frames"]
    assert m["headline"] == 1.0 and m["metrics"] == {"judge_correct": 0.5}
    assert m["breakdown"]["not_attempted"] == 0.0
    assert "simpleqa" not in f["models"]["sft-x"]
    assert f["paired"] == {
        "sft-x": {
            "frames": {
                "n": 2,
                "model_mean": 1.0,
                "base_mean": 0.5,
                "diff": 0.5,
                "both_correct": 1,
                "only_model": 1,
                "only_base": 0,
                "neither": 0,
            }
        }
    }


def test_breakdown_sqav2_components_and_table(tmp_path: Path) -> None:
    rows = [
        {
            "question_id": "sqav2-0",
            "status": "answered",
            "score": 0.8,
            "ingredient_recall": 0.6,
            "answer_precision": 1.0,
            "citation_precision": 0.8,
            "citation_recall": 0.8,
            "n_citations": 4,
            "n_cited_urls": 4,
            "n_cited_urls_seen": 3,
            "n_tool_calls": 5,
            "answer_chars": 3000,
        },
        {"question_id": "sqav2-1", "status": "gen_failed", "score": 0.0},
    ]
    bd = breakdown(rows, "sqav2")
    assert bd["ingredient_recall"] == 0.3 and bd["answer_precision"] == 0.5
    assert bd["citations_mean"] == 4.0 and bd["cited_urls_seen"] == 0.75
    _write(tmp_path / "base-qwen3-8b-think" / "sqav2", rows, {"headline": 0.4})
    sec = final_section(tmp_path)
    assert sec["models"]["base-qwen3-8b-think"]["sqav2"]["headline"] == 0.4

    import importlib.util
    import sys

    path = Path(__file__).resolve().parents[2] / "tools" / "thesis" / "figures.py"
    spec = importlib.util.spec_from_file_location("thesis_figures", path)
    assert spec and spec.loader
    fig = importlib.util.module_from_spec(spec)
    sys.modules["thesis_figures"] = fig
    spec.loader.exec_module(fig)
    md = "\n".join(fig.final_tables_md({"final": sec}))
    assert "SQAv2 (100) - AstaBench score" in md and "| 40.0 |" in md
    assert "### SQAv2 components" in md and "| 0.750 |" in md
