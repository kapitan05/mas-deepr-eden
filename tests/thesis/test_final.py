import json
from pathlib import Path

from mas_deepr_eden.thesis.collect import source_table
from mas_deepr_eden.thesis.final import (
    breakdown,
    final_section,
    paired,
    tool_bucket,
    usage,
)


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
                "diff_ci95": [0.0, 1.0],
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


def test_breakdown_long_form_rubrics() -> None:
    base = {"status": "answered", "score": 0.5, "n_tool_calls": 2, "answer_chars": 9}
    rqa = [
        {**base, "question_id": "r1", "labels": ["Completely", "Not at all"]},
        {**base, "question_id": "r2", "labels": ["Completely", "Mostly"]},
        {**base, "question_id": "r3", "labels": None},  # not graded: not counted
    ]
    assert breakdown(rqa, "research_qa")["rubric_levels"] == {
        "Not at all": 0.25,
        "Barely": 0.0,
        "Moderately": 0.0,
        "Mostly": 0.25,
        "Completely": 0.5,
    }
    rubric = [
        {"points": 5, "met": True},
        {"points": 1, "met": False},
        {"points": -4, "met": True},
    ]
    hb = breakdown([{**base, "question_id": "h", "rubric": rubric}], "healthbench")
    assert (hb["wanted_met"], hb["unwanted_met"]) == (0.5, 1.0)


def test_drtulu_published_row_note_agreement_and_figures(tmp_path: Path) -> None:
    root = tmp_path / "eval_final"
    _write(
        root / "base-qwen3-8b-think" / "simpleqa",
        [_short("simpleqa-0", "A", 2), _short("simpleqa-1", "B", 1)],
        {"headline": 0.5, "model_id": "Qwen/Qwen3-8B", "metrics": {"correct": 0.5}},
    )
    _write(
        root / "dr-tulu-8b-published" / "simpleqa",
        [_short("simpleqa-0", "A", 4), _short("simpleqa-1", "A", 3)],
        {
            "headline": 0.709,
            "model_id": "rl-research/DR-Tulu-8B",
            "metrics": {"correct": 0.709},
        },
    )
    (root / "dr-tulu-8b-published" / "simpleqa" / "judge_agreement.json").write_text(
        json.dumps(
            {
                "bench": "simpleqa",
                "n": 1000,
                "our_mean": 0.702,
                "their_mean": 0.709,
                "mean_diff": -0.007,
                "mae": 0.025,
                "pearson_r": 0.9412,
                "spearman_rho": 0.9412,
                "agreement": 0.975,
                "cohen_kappa": 0.9398,
            }
        )
    )
    sec = final_section(root)
    assert "dr-tulu-8b-published" in sec["models"]
    assert sec["judge_agreement"]["dr-tulu-8b-published"]["simpleqa"]["n"] == 1000
    assert sec["paired"]["dr-tulu-8b-published"]["simpleqa"]["only_model"] == 1

    import importlib.util
    import sys

    path = Path(__file__).resolve().parents[2] / "tools" / "thesis" / "figures.py"
    spec = importlib.util.spec_from_file_location("thesis_figures", path)
    assert spec and spec.loader
    fig = importlib.util.module_from_spec(spec)
    sys.modules["thesis_figures"] = fig
    spec.loader.exec_module(fig)

    assert fig.model_name("dr-tulu-8b-published") == "DR-Tulu-8B (published answers)"
    assert fig.model_order(
        [
            "teacher-qwen3-235b-think",
            "dr-tulu-8b-published",
            "sft-qwen3-8b-think",
            "base-qwen3-8b-think",
        ]
    ) == [
        "base-qwen3-8b-think",
        "sft-qwen3-8b-think",
        "dr-tulu-8b-published",
        "teacher-qwen3-235b-think",
    ]
    md = "\n".join(fig.final_tables_md({"final": sec}))
    assert "DR-Tulu-8B (published answers)" in md
    assert "other tools (Google + Jina), single agent" in md
    assert "| DR-Tulu-8B (published answers) | n/a |" in md
    assert "### Judge agreement (our gpt-oss-120b vs published judge)" in md
    assert "0.941" in md and "kappa=0.940" in md

    fig_dir = tmp_path / "figs"
    fig_dir.mkdir()
    assert fig.fig_final_headline({"final": sec}, fig_dir) is True
    assert fig.fig_final_short_outcomes({"final": sec}, fig_dir) is True
    for name in ("final_headline", "final_short_outcomes"):
        assert (fig_dir / f"{name}.png").is_file()
        assert (fig_dir / f"{name}.pdf").is_file()


def test_usage_from_logs_and_without_logs(tmp_path: Path) -> None:
    rows = [_short("q1", "A", 3), _short("q2", "B", 1)]
    assert usage(rows, tmp_path) == {"tool_calls": 2.0, "answer_chars": 400.0}
    llm = [{"output_tokens": 10, "input_tokens": 100}, {"output_tokens": 30}]
    (tmp_path / "llm_calls.jsonl").write_text("\n".join(map(json.dumps, llm)))
    tools = [{"tool_name": t} for t in ("fetch_page", "wikipedia_search", "fetch_page")]
    (tmp_path / "tool_calls.jsonl").write_text("\n".join(map(json.dumps, tools)))
    u = usage(rows, tmp_path)
    assert (u["model_calls"], u["tokens_written"], u["tokens_read"]) == (1.0, 20, 50)
    assert u["tools"] == {"fetch_page": 2, "wikipedia_search": 1}


def test_source_table_means_over_kept_questions(tmp_path: Path) -> None:
    path = tmp_path / "every-question.csv"
    assert source_table(path) == []
    path.write_text(
        "question_id,source,kept,type,tool_calls,words_written,words_from_tools\n"
        "a,2wiki,True,short,2,100,10\n"
        "b,2wiki,True,short,4,300,30\n"
        "c,2wiki,False,short,9,900,90\n"
    )
    assert source_table(path) == [
        {
            "source": "2wiki",
            "type": "short",
            "questions": 3,
            "kept": 2,
            "tool_calls": 3.0,
            "words_written": 200.0,
            "words_from_tools": 20.0,
        }
    ]
