from pathlib import Path

from mas_deepr_eden.obs.context_report import (
    build_report,
    drtulu_reference,
    lost_at_cutoffs,
    recommend,
)
from mas_deepr_eden.sft.schema import ChatMessage, PromptItem, SFTRecord


def _record(qid: str, role: str, text: str) -> SFTRecord:
    return SFTRecord(
        record_id=f"{qid}:{role}:0",
        question_id=qid,
        source="musique",
        role=role,  # type: ignore[arg-type]
        origin="regen",
        messages=[
            ChatMessage(role="system", content="sys"),
            ChatMessage(role="user", content="q"),
            ChatMessage(role="tool", content=text),
            ChatMessage(role="assistant", content="a"),
        ],
        teacher_model="t",
    )


def test_lost_and_recommend() -> None:
    assert lost_at_cutoffs([1000, 9000, 30000])["8192"] == 66.67
    lost = {"8192": 10.0, "12288": 0.0, "16384": 0.0}
    lost.update({"20480": 0.0, "24576": 0.0, "28672": 0.0})
    table: dict[str, dict[str, object]] = {
        "browser|musique": {"n": 10, "lost_pct": lost}
    }
    assert recommend(table)["sft_cutoff"] == 12288


def test_build_report_groups_and_components(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    records = [_record(f"q{i}", "browser", "x" * (100 * i)) for i in range(1, 6)]
    (run / "records-00000.jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for r in records)
    )
    prompts = {
        f"q{i}": PromptItem(
            question_id=f"q{i}", source="2wiki", prompt="p", kind="short_form"
        )
        for i in range(1, 6)
    }
    report = build_report(
        [run],
        prompts=prompts,
        count_record=lambda r: sum(len(m.content or "") for m in r.messages),
        count_text=len,
    )
    rows = report["runs"]["run"]["sft_rows"]
    assert rows["browser|2wiki"]["n"] == 5 and rows["browser|2wiki"]["max"] == 505
    assert report["runs"]["run"]["components"]["browser"]["tool"] > 90


def test_drtulu_reference() -> None:
    ref = drtulu_reference(
        [
            {"source": "openscholar", "tokenized_length": 3000},
            {"source": "taskcraft", "tokenized_length": 17000},
        ]
    )
    assert ref["v2_kept"]["max"] == 3000 and ref["all"]["max"] == 17000
