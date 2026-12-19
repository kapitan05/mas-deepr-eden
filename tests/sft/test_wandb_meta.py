"""wandb_meta: stable run identity, shell env, masked sample rendering."""

import json
from pathlib import Path

import pytest

from mas_deepr_eden.sft.export_llamafactory import ShareGPTRow, render_qwen3_nothink
from mas_deepr_eden.sft.wandb_meta import (
    flatten,
    git_revisions,
    load_identity,
    main,
    masked_html,
    sample_rows,
    shell_env,
)

ROW: ShareGPTRow = {
    "conversations": [
        {"from": "system", "value": "sys"},
        {"from": "human", "value": "question <b>"},
        {
            "from": "function_call",
            "value": json.dumps({"name": "wikipedia_search", "arguments": {"q": 1}}),
        },
        {"from": "observation", "value": "SECRET_TOOL_RESULT"},
        {"from": "gpt", "value": "FINAL ANSWER: x"},
    ],
    "tools": "[]",
}


def test_identity_is_created_once_and_named_after_data(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "dataset_stats.json").write_text(
        json.dumps({"mas_deepr_sft": {"sha256": "abcdef0123456789"}})
    )
    first = load_identity(
        tmp_path / "out", data, dataset_name="mas_deepr_sft", prefix="p"
    )
    again = load_identity(
        tmp_path / "out", data, dataset_name="mas_deepr_sft", prefix="p"
    )
    assert first == again
    assert first.name.startswith("p-abcdef01-")
    assert first.eval_run_id == f"{first.run_id}-eval"
    env = shell_env(first, "proj")
    assert env["WANDB_RUN_ID"] == first.run_id and env["WANDB_RESUME"] == "allow"


def test_masked_html_marks_only_assistant_turns() -> None:
    page = masked_html(ROW)
    green = page.split('background:#d4f7d4">')[1:]
    trained = [piece.split("</span>")[0] for piece in green]
    assert len(trained) == 2
    assert "wikipedia_search" in trained[0] and "FINAL ANSWER: x" in trained[1]
    assert all("SECRET_TOOL_RESULT" not in text for text in trained)
    assert "question &lt;b&gt;" in page  # escaped


def test_masked_html_concatenates_to_training_text() -> None:
    import html as html_lib
    import re

    page = masked_html(ROW)
    text = "".join(
        html_lib.unescape(m)
        for m in re.findall(
            r'<span style="background:#[0-9a-f]+">(.*?)</span>', page, re.DOTALL
        )
    )
    assert text == render_qwen3_nothink(ROW)


def test_sample_rows_mixes_roles(tmp_path: Path) -> None:
    rows = tmp_path / "d.jsonl"
    records = tmp_path / "d.records.jsonl"
    rows.write_text("".join(json.dumps(ROW) + "\n" for _ in range(9)))
    records.write_text(
        "".join(
            json.dumps({"record_id": f"q{i}", "role": ("manager", "browser")[i % 2]})
            + "\n"
            for i in range(9)
        )
    )
    picked = sample_rows(rows, records, 4)
    assert len(picked) == 4
    assert sorted(str(r["role"]) for r, _ in picked) == [
        "browser",
        "browser",
        "manager",
        "manager",
    ]


def test_flatten_numbers_only() -> None:
    assert flatten({"a": {"b": 1, "c": "x", "d": True}, "e": 2.5}) == {
        "a/b": 1.0,
        "a/d": 1.0,
        "e": 2.5,
    }


def test_git_revisions_reads_lock_pin(tmp_path: Path) -> None:
    sha = "5752f7067ef455ced140ae929ed66b1fbf2f4704"
    (tmp_path / "uv.lock").write_text(
        f'source = {{ git = "https://github.com/kapitan05/mas-deepr.git?rev=x#{sha}" }}'
    )
    revs = git_revisions(tmp_path, "885a4ca")
    assert revs["mas_deepr"] == sha and revs["llamafactory"] == "885a4ca"


def test_main_without_key_prints_env_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("learning_rate: 4.0e-5\n")
    assert (
        main(
            [
                "--output-dir",
                str(tmp_path / "o"),
                "--data-dir",
                str(tmp_path),
                "--config",
                str(cfg),
            ]
        )
        == 0
    )
    lines = capsys.readouterr().out.splitlines()
    keys = {line.split("=", 1)[0] for line in lines}
    assert keys == {
        "WANDB_PROJECT",
        "WANDB_RUN_ID",
        "WANDB_RUN_GROUP",
        "WANDB_RESUME",
        "WANDB_JOB_TYPE",
        "SFT_RUN_NAME",
        "SFT_EVAL_RUN_ID",
    }
    assert not json.loads((tmp_path / "o" / "wandb_run.json").read_text())[
        "meta_logged"
    ]
