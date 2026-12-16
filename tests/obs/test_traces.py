import json
from pathlib import Path
from typing import Any

from mas_deepr_eden.obs.summarize import summarize_run
from mas_deepr_eden.obs.traces import source_summary, trace_rows
from mas_deepr_eden.sft.schema import PromptItem

BROWSER = "You are the Browser/Retrieval agent."
SYNTH = "You are the Synthesizer/Reasoner agent."


def _tool(name: str) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "parameters": {}}}


def _ex(
    qid: str,
    system: str,
    *,
    tools: list[str],
    calls: list[str] = (),  # type: ignore[assignment]
    content: str = "",
    prompt_tokens: int = 1000,
    finish: str = "stop",
) -> dict[str, Any]:
    return {
        "question_id": qid,
        "seq": 0,
        "request_messages": [{"role": "system", "content": system}],
        "tools": [_tool(t) for t in tools],
        "response": {
            "role": "assistant",
            "content": content,
            "tool_calls": [
                {
                    "id": str(i),
                    "type": "function",
                    "function": {"name": n, "arguments": "{}"},
                }
                for i, n in enumerate(calls)
            ],
        },
        "finish_reason": finish,
        "model": "m",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 10,
    }


def _exchanges() -> list[dict[str, Any]]:
    offered = ["wikipedia_search", "fetch_page"]
    return [
        # q1: clean
        _ex(
            "q1",
            BROWSER,
            tools=offered,
            calls=["wikipedia_search"],
            content="I need the birthplace.",
            prompt_tokens=3000,
        ),
        _ex("q1", BROWSER, tools=offered, prompt_tokens=5000),
        _ex("q1", SYNTH, tools=[], content="FINAL ANSWER: x"),
        # q2: invented tool, leaked final turn, context overflow
        _ex("q2", BROWSER, tools=offered, calls=["web_search", "fetch_page"]),
        _ex(
            "q2",
            BROWSER,
            tools=[],
            content="<tool_call>{}</tool_call>",
            prompt_tokens=20000,
        ),
        _ex("q2", SYNTH, tools=[], content="...", finish="length"),
    ]


def _prompts() -> dict[str, PromptItem]:
    return {
        "q1": PromptItem(
            question_id="q1", source="musique", prompt="Q one?", kind="short_form"
        ),
        "q2": PromptItem(
            question_id="q2",
            source="dr_tulu_sft",
            prompt="Q two?",
            kind="long_form",
            metadata={"drtulu_source": "openscholar"},
        ),
    }


def test_trace_rows_flag_each_flaw() -> None:
    rows = trace_rows(
        exchanges=_exchanges(),
        tool_rows=[
            {"question_id": "q1", "tool_name": "wikipedia_search"},
            {
                "question_id": "q2",
                "tool_name": "fetch_page",
                "error": "[fetch_failed: 403]",
            },
        ],
        verdicts=[
            {"question_id": "q1", "sample_index": 0, "kept": True, "score": 1.0},
            {
                "question_id": "q2",
                "sample_index": 0,
                "kept": False,
                "reason": "tainted_trajectory",
                "record_rejects": {"r": ["unoffered_tool_call"]},
            },
        ],
        prompts=_prompts(),
    )
    by_id = {r["sample_id"]: r for r in rows}
    q1, q2 = by_id["q1"], by_id["q2"]
    assert q1["source"] == "musique" and q1["kept"] is True
    assert q1["invalid_calls"] == 0 and q1["final_turn_leaks"] == 0
    assert q1["max_ctx_browser"] == 5000
    assert q2["source"] == "dr_tulu_sft/openscholar"
    assert q2["invalid_names"] == "web_search"
    assert q2["final_turns"] == 1 and q2["final_turn_leaks"] == 1
    assert q2["length_finishes"] == 1
    assert q2["tool_errors"] == 1 and q2["tool_error_kinds"] == "fetch_failed:1"
    assert q2["record_rejects"] == "unoffered_tool_call"

    summary = source_summary(rows)
    assert summary["musique"]["gates_ok"] is True
    bad = summary["dr_tulu_sft/openscholar"]
    assert bad["invalid_call_pct"] == 50.0
    assert bad["calls_without_reason_pct"] == 100.0
    assert bad["gates_ok"] is False
    assert "invalid_call_pct" in bad["gates_failed"]
    assert "yield_pct" in bad["gates_failed"]
    assert summary["all"]["samples"] == 2


def test_summarize_run_adds_traces_and_sources(tmp_path: Path) -> None:
    (tmp_path / "exchanges.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in _exchanges())
    )
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("".join(p.model_dump_json() + "\n" for p in _prompts().values()))
    summary = summarize_run(tmp_path, prompts)
    assert {r["sample_id"] for r in summary["traces"]} == {"q1", "q2"}
    assert set(summary["by_source"]) == {"all", "musique", "dr_tulu_sft/openscholar"}
    # no verdicts yet -> yield gate not applied
    assert "yield_pct" not in summary["by_source"]["musique"]["gates_failed"]
