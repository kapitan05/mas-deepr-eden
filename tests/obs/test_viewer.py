import json
import re
from pathlib import Path

from mas_deepr_eden.obs.viewer import main


def _record(role: str, seq: int, messages: list[dict[str, object]]) -> str:
    return json.dumps(
        {
            "record_id": f"q1:{role}:0",
            "question_id": "q1",
            "source": "musique",
            "role": role,
            "messages": messages,
            "tools": [],
            "teacher_model": "t",
            "metadata": {"first_seq": seq, "sample_id": "q1", "kind": "short_form"},
        }
    )


def test_page_holds_whole_trace_in_call_order(tmp_path: Path) -> None:
    evil = "</script><b>x</b>"
    (tmp_path / "records-00000.jsonl").write_text(
        _record("browser", 5, [{"role": "tool", "content": evil}])
        + "\n"
        + _record("manager", 1, [{"role": "user", "content": "hi"}]),
        encoding="utf-8",
    )
    (tmp_path / "filtered.verdicts.jsonl").write_text(
        json.dumps({"question_id": "q1", "sample_index": 0, "kept": True})
    )
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(
        json.dumps(
            {
                "question_id": "q1",
                "source": "musique",
                "prompt": "Who?",
                "kind": "short_form",
                "answer": "Ann",
            }
        )
    )
    main([str(tmp_path), "--prompts", str(prompts)])

    page = (tmp_path / "traces.html").read_text(encoding="utf-8")
    found = re.search(r'type="application/json">(.*?)</script>', page, re.S)
    assert found is not None
    (trace,) = json.loads(found[1])["traces"]
    assert [c["role"] for c in trace["calls"]] == ["manager", "browser"]
    assert trace["calls"][1]["messages"][0]["content"] == evil
    assert trace["gold"] == "Ann"
    assert trace["verdict"]["kept"] is True
