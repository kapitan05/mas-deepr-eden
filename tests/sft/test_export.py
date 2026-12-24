"""export_llamafactory: sharegpt shape + Qwen3 chat-template agreement."""

import json
from pathlib import Path
from typing import cast

import pytest

from mas_deepr_eden.sft.export_llamafactory import (
    DEFAULT_TOKENIZER,
    ChatTokenizer,
    ExportError,
    TemplateMismatchError,
    chat_template_check,
    dataset_info_entry,
    export_records,
    load_tokenizer,
    main,
    render_qwen3_nothink,
    split_parts,
    to_sharegpt,
)
from mas_deepr_eden.sft.schema import (
    ChatMessage,
    Role,
    SFTRecord,
    ToolCall,
    ToolCallFunction,
    ToolSpec,
)

TOOLS = [
    ToolSpec(
        function={
            "name": "wikipedia_search",
            "description": "Search Wikipedia — returns titles.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "title": "Query"}},
                "required": ["query"],
            },
        }
    ),
    ToolSpec(
        function={
            "name": "fetch_page",
            "description": "Fetch a URL as markdown.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        }
    ),
]


def _call(call_id: str, name: str, arguments: str) -> ToolCall:
    return ToolCall(
        id=call_id, function=ToolCallFunction(name=name, arguments=arguments)
    )


def _record(
    messages: list[ChatMessage],
    *,
    record_id: str = "q1:browser:0",
    tools: list[ToolSpec] | None = None,
) -> SFTRecord:
    role = cast(Role, record_id.split(":")[1])
    return SFTRecord(
        record_id=record_id,
        question_id="q1",
        source="musique",
        role=role,
        origin="regen",
        messages=messages,
        tools=TOOLS if tools is None else tools,
        teacher_model="gpt-oss-120b",
    )


def _browser_record() -> SFTRecord:
    """Text + parallel calls, then a content-less single call, then an answer."""
    return _record(
        [
            ChatMessage(role="system", content="You are the Browser agent."),
            ChatMessage(role="user", content="Who wrote “X”?"),
            ChatMessage(
                role="assistant",
                content="Let me search.",
                tool_calls=[
                    # Compact + unicode-escaped on the wire: export canonicalizes.
                    _call("a1", "wikipedia_search", '{"query":"X caf\\u00e9"}'),
                    _call("a2", "wikipedia_search", '{"query": "X author"}'),
                ],
            ),
            ChatMessage(role="tool", content='[{"title": "X"}]', tool_call_id="a1"),
            ChatMessage(role="tool", content="[]", tool_call_id="a2"),
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[_call("a3", "fetch_page", '{"url": "https://e.org/x"}')],
            ),
            ChatMessage(role="tool", content="# X\nby Jane Doe", tool_call_id="a3"),
            ChatMessage(role="assistant", content="Jane Doe. https://e.org/x"),
        ]
    )


def _manager_record() -> SFTRecord:
    return _record(
        [
            ChatMessage(role="system", content="You are the Manager agent."),
            ChatMessage(role="user", content="Who wrote X and when?"),
            ChatMessage(role="assistant", content="1. Who wrote X?\n2. When?"),
        ],
        record_id="q1:manager:0",
        tools=[],
    )


def test_sharegpt_shape() -> None:
    row = to_sharegpt(_browser_record())
    assert set(row) == {"conversations", "tools"}
    assert [turn["from"] for turn in row["conversations"]] == [
        "system",
        "human",
        "function_call",
        "observation",
        "function_call",
        "observation",
        "gpt",
    ]
    assert all(isinstance(turn["value"], str) for turn in row["conversations"])

    tools = json.loads(row["tools"])
    assert [tool["name"] for tool in tools] == ["wikipedia_search", "fetch_page"]

    parallel = row["conversations"][2]["value"]
    assert parallel.startswith("Let me search.\n<tool_call>[")
    assert parallel.endswith("]</tool_call>")
    calls = json.loads(parallel.split("<tool_call>")[1].removesuffix("</tool_call>"))
    assert calls == [
        {"name": "wikipedia_search", "arguments": {"query": "X café"}},
        {"name": "wikipedia_search", "arguments": {"query": "X author"}},
    ]
    # Parallel results merge into the one observation slot.
    assert row["conversations"][3]["value"] == (
        '[{"title": "X"}]\n</tool_response>\n<tool_response>\n[]'
    )
    assert json.loads(row["conversations"][4]["value"]) == {
        "name": "fetch_page",
        "arguments": {"url": "https://e.org/x"},
    }
    assert row["conversations"][-1] == {
        "from": "gpt",
        "value": "Jane Doe. https://e.org/x",
    }


def test_sharegpt_no_tools_and_dataset_info() -> None:
    row = to_sharegpt(_manager_record())
    assert [turn["from"] for turn in row["conversations"]] == ["system", "human", "gpt"]
    assert row["tools"] == "[]"

    entry = dataset_info_entry("mas_deepr_sft.jsonl")
    assert entry["file_name"] == "mas_deepr_sft.jsonl"
    assert entry["formatting"] == "sharegpt"
    assert entry["columns"] == {"messages": "conversations", "tools": "tools"}
    tags = entry["tags"]
    assert isinstance(tags, dict)
    assert tags["function_tag"] == "function_call"
    assert tags["observation_tag"] == "observation"


@pytest.mark.parametrize(
    "messages",
    [
        # ends on a tool result
        [
            ChatMessage(role="user", content="q"),
            ChatMessage(
                role="assistant", tool_calls=[_call("c", "fetch_page", '{"url": "u"}')]
            ),
            ChatMessage(role="tool", content="r", tool_call_id="c"),
        ],
        # two assistant turns in a row
        [
            ChatMessage(role="user", content="q"),
            ChatMessage(role="assistant", content="a"),
            ChatMessage(role="assistant", content="b"),
            ChatMessage(role="user", content="q"),
        ],
        # tool call never answered
        [
            ChatMessage(role="user", content="q"),
            ChatMessage(
                role="assistant", tool_calls=[_call("c", "fetch_page", '{"url": "u"}')]
            ),
            ChatMessage(role="user", content="q2"),
            ChatMessage(role="assistant", content="a"),
        ],
        # unparsable arguments
        [
            ChatMessage(role="user", content="q"),
            ChatMessage(
                role="assistant", tool_calls=[_call("c", "fetch_page", '{"url": ')]
            ),
            ChatMessage(role="tool", content="r", tool_call_id="c"),
            ChatMessage(role="assistant", content="a"),
        ],
        # raw markup leaked into assistant text next to a real call
        [
            ChatMessage(role="user", content="q"),
            ChatMessage(
                role="assistant",
                content="<tool_call>{}</tool_call>",
                tool_calls=[_call("c", "fetch_page", '{"url": "u"}')],
            ),
            ChatMessage(role="tool", content="r", tool_call_id="c"),
            ChatMessage(role="assistant", content="a"),
        ],
        # empty final answer
        [
            ChatMessage(role="user", content="q"),
            ChatMessage(role="assistant", content=" "),
        ],
        [],
    ],
)
def test_invalid_records_raise(messages: list[ChatMessage]) -> None:
    with pytest.raises(ExportError):
        to_sharegpt(_record(messages))


def test_render_qwen3_nothink_text() -> None:
    text = render_qwen3_nothink(to_sharegpt(_browser_record()))
    assert text.startswith(
        "<|im_start|>system\nYou are the Browser agent.\n\n# Tools\n"
    )
    assert (
        "<|im_start|>assistant\nLet me search.\n"
        '<tool_call>\n{"name": "wikipedia_search", "arguments": {"query": "X café"}}\n'
        "</tool_call>\n"
        '<tool_call>\n{"name": "wikipedia_search", "arguments": {"query": "X author"}}'
        "\n</tool_call><|im_end|>\n"
    ) in text
    assert (
        '<|im_start|>user\n<tool_response>\n[{"title": "X"}]\n</tool_response>\n'
        "<tool_response>\n[]\n</tool_response><|im_end|>\n"
    ) in text
    assert text.endswith("<|im_start|>assistant\nJane Doe. https://e.org/x<|im_end|>\n")


@pytest.fixture(scope="module")
def tokenizer() -> ChatTokenizer:
    try:
        return load_tokenizer(DEFAULT_TOKENIZER)
    except Exception as exc:  # offline / hub unavailable
        pytest.skip(f"tokenizer {DEFAULT_TOKENIZER} unavailable: {type(exc).__name__}")


def test_chat_template_check_matches_qwen3(tokenizer: ChatTokenizer) -> None:
    records = [_browser_record(), _manager_record()]
    checks = chat_template_check(records, tokenizer=tokenizer, max_tokens=24576)
    assert [c.record_id for c in checks] == ["q1:browser:0", "q1:manager:0"]
    assert all(c.errors == [] and not c.over_limit for c in checks)
    assert checks[0].n_tokens > checks[1].n_tokens > 10

    # Byte-for-byte: LLaMA-Factory training text == the served chat template.
    served = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "You are the Manager agent."},
            {"role": "user", "content": "Who wrote X and when?"},
            {"role": "assistant", "content": "1. Who wrote X?\n2. When?"},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )
    assert render_qwen3_nothink(to_sharegpt(_manager_record())) == served


def test_chat_template_check_flags_long_and_invalid(tokenizer: ChatTokenizer) -> None:
    checks = chat_template_check(
        [_browser_record()], tokenizer=tokenizer, max_tokens=20
    )
    assert checks[0].over_limit

    bad = _record([ChatMessage(role="user", content="q")], record_id="bad:browser:0")
    with pytest.raises(TemplateMismatchError, match="bad:browser:0"):
        chat_template_check([bad], tokenizer=tokenizer)
    lenient = chat_template_check([bad], tokenizer=tokenizer, strict=False)
    assert lenient[0].errors


def test_export_cli_writes_dataset(tmp_path: Path, tokenizer: ChatTokenizer) -> None:
    del tokenizer  # only here to skip when the hub is unreachable
    records = [
        _browser_record(),
        _manager_record(),
        _record([ChatMessage(role="user", content="q")], record_id="bad:browser:0"),
    ]
    records_path = tmp_path / "records.jsonl"
    records_path.write_text(
        "".join(r.model_dump_json() + "\n" for r in records), encoding="utf-8"
    )
    out_dir = tmp_path / "out"
    (out_dir).mkdir()
    (out_dir / "dataset_info.json").write_text('{"other": {"file_name": "o.json"}}')

    main(["--records", str(records_path), "--out-dir", str(out_dir)])

    rows = [
        json.loads(line)
        for line in (out_dir / "mas_deepr_sft.jsonl").read_text("utf-8").splitlines()
    ]
    assert len(rows) == 2
    assert all(set(row) == {"conversations", "tools"} for row in rows)
    info = json.loads((out_dir / "dataset_info.json").read_text("utf-8"))
    assert set(info) == {"other", "mas_deepr_sft"}
    assert info["mas_deepr_sft"]["file_name"] == "mas_deepr_sft.jsonl"
    kept = [
        SFTRecord.model_validate_json(line)
        for line in (out_dir / "mas_deepr_sft.records.jsonl")
        .read_text("utf-8")
        .splitlines()
    ]
    assert [r.record_id for r in kept] == ["q1:browser:0", "q1:manager:0"]
    assert all(r.n_tokens is not None and r.n_tokens > 0 for r in kept)


def test_export_without_tokenizer_and_max_tokens(
    tmp_path: Path, tokenizer: ChatTokenizer
) -> None:
    records = [_browser_record(), _manager_record()]
    counts = export_records(records, tmp_path / "a", template_check=False)
    assert counts == {"total": 2, "kept": 2, "invalid": 0, "over_max_tokens": 0}

    manager_tokens = chat_template_check([_manager_record()], tokenizer=tokenizer)[0]
    counts = export_records(
        records, tmp_path / "b", tokenizer=tokenizer, max_tokens=manager_tokens.n_tokens
    )
    assert counts == {"total": 2, "kept": 1, "invalid": 0, "over_max_tokens": 1}


def test_validation_split_is_by_question(tmp_path: Path) -> None:
    records = [
        record.model_copy(update={"question_id": f"q{i}"})
        for i in range(40)
        for record in (_browser_record(), _manager_record())
    ]
    path = tmp_path / "r.jsonl"
    path.write_text("".join(r.model_dump_json() + "\n" for r in records), "utf-8")
    args = ["--records", str(path), "--out-dir", str(tmp_path / "out")]
    main([*args, "--skip-template-check", "--val-fraction", "0.2"])

    def questions(name: str) -> list[str]:
        lines = (tmp_path / "out" / f"{name}.records.jsonl").read_text("utf-8")
        return [json.loads(line)["question_id"] for line in lines.splitlines()]

    train, val = questions("mas_deepr_sft"), questions("mas_deepr_sft_val")
    assert val and len(train) + len(val) == 80 and not set(train) & set(val)
    info = json.loads((tmp_path / "out" / "dataset_info.json").read_text("utf-8"))
    assert set(info) == {
        "mas_deepr_sft",
        "mas_deepr_sft_val",
        "mas_deepr_sft_val_browser",
        "mas_deepr_sft_val_manager",
    }


def test_per_role_val_sets_are_capped_and_eval_questions_excluded(
    tmp_path: Path,
) -> None:
    records = [
        record.model_copy(
            update={
                "question_id": f"q{i}",
                "record_id": f"q{i}:{record.role}:0",
                "metadata": {"kind": "short_form"},
            }
        )
        for i in range(60)
        for record in (_browser_record(), _manager_record())
    ]
    path = tmp_path / "r.jsonl"
    path.write_text("".join(r.model_dump_json() + "\n" for r in records), "utf-8")
    held = tmp_path / "eval.jsonl"
    held.write_text(
        "".join(json.dumps({"question_id": f"q{i}"}) + "\n" for i in range(5))
    )
    out = tmp_path / "out"
    main(
        [
            "--records",
            str(path),
            "--out-dir",
            str(out),
            "--skip-template-check",
            "--val-fraction",
            "0.3",
            "--val-per-role-max",
            "3",
            "--exclude-questions",
            str(held),
        ]
    )

    def questions(name: str) -> list[str]:
        lines = (out / f"{name}.records.jsonl").read_text("utf-8").splitlines()
        return [json.loads(line)["question_id"] for line in lines]

    everything = questions("mas_deepr_sft") + questions("mas_deepr_sft_val")
    assert not {f"q{i}" for i in range(5)} & set(everything)
    assert len(everything) == 110
    for role in ("browser", "manager"):
        part = questions(f"mas_deepr_sft_val_{role}")
        assert len(part) == 3
        assert set(part) <= set(questions("mas_deepr_sft_val"))
    stats = json.loads((out / "dataset_stats.json").read_text("utf-8"))
    assert stats["excluded_questions"] == 5 and stats["excluded_records"] == 10
    train = stats["mas_deepr_sft"]
    assert train["by_role"]["browser"] == train["by_role"]["manager"]
    assert train["by_kind"] == {"short_form": train["records"]}
    assert 0 < train["trained_char_share"] < 1
    assert len(train["sha256"]) == 64


def test_train_part_is_question_shuffled_and_stable() -> None:
    """Generation writes source blocks; LF max_samples takes a prefix
    unshuffled -> the train part must mix sources, keep questions whole."""
    records = [
        record.model_copy(
            update={
                "question_id": f"{source}-{i}",
                "record_id": f"{source}-{i}:{record.role}:0",
                "source": source,
            }
        )
        for source in ("2wiki", "bioasq", "musique", "openscholar")
        for i in range(50)
        for record in (_browser_record(), _manager_record())
    ]
    train = split_parts(records)["mas_deepr_sft"]
    assert len(train) == len(records)
    assert len({r.source for r in train[:40]}) == 4  # a prefix mixes sources
    questions = [r.question_id for r in train]
    assert all(questions[k] == questions[k + 1] for k in range(0, len(train), 2))
    again = split_parts(list(reversed(records)))["mas_deepr_sft"]
    assert [r.record_id for r in again] == [r.record_id for r in train]


def test_env_exclusion_and_provenance_in_stats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A queued job's override sets the exclusion; stats say what was used."""
    records = [
        _manager_record().model_copy(
            update={"question_id": f"q{i}", "record_id": f"q{i}:manager:0"}
        )
        for i in range(4)
    ]
    path = tmp_path / "filtered.jsonl"
    path.write_text("".join(r.model_dump_json() + "\n" for r in records), "utf-8")
    held = tmp_path / "indomain.jsonl"
    held.write_text(json.dumps({"question_id": "q0"}) + "\n")
    monkeypatch.setenv("SFT_EXPORT_EXCLUDE_QUESTIONS", str(held))
    out = tmp_path / "out"
    main(["--records", str(path), "--out-dir", str(out), "--skip-template-check"])

    kept = (out / "mas_deepr_sft.records.jsonl").read_text("utf-8").splitlines()
    assert {json.loads(x)["question_id"] for x in kept} == {"q1", "q2", "q3"}
    stats = json.loads((out / "dataset_stats.json").read_text("utf-8"))
    assert stats["dataset_name"] == "mas_deepr_sft"
    assert [i["name"] for i in stats["inputs"]] == ["filtered.jsonl"]
    assert stats["inputs"][0]["bytes"] == path.stat().st_size
    assert stats["exclude_files"][0]["questions"] == 1
    assert stats["excluded_questions"] == 1 and stats["excluded_records"] == 1


def test_failed_export_leaves_no_stats(tmp_path: Path) -> None:
    """dataset_stats.json = "export finished": a crash must not leave an old one."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "dataset_stats.json").write_text("{}")
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json\n", "utf-8")
    with pytest.raises(ValueError):
        main(["--records", str(bad), "--out-dir", str(out), "--skip-template-check"])
    assert not (out / "dataset_stats.json").exists()
