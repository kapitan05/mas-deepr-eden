"""assemble: synthetic exchanges for manager + 2 browsers + synthesizer."""

import json
from pathlib import Path

from mas_deepr.prompts.registry import (  # type: ignore[import-untyped, unused-ignore]
    load_prompt,
)

from mas_deepr_eden.sft.assemble import (
    assemble_exchanges,
    assemble_question,
    group_conversations,
    identify_role,
    main,
    read_jsonl,
    write_jsonl,
)
from mas_deepr_eden.sft.schema import (
    ChatMessage,
    Exchange,
    SFTRecord,
    ToolCall,
    ToolCallFunction,
    ToolSpec,
)

MANAGER = load_prompt("manager").instructions
BROWSER = load_prompt("browser").instructions
SYNTHESIZER = load_prompt("synthesizer").instructions
COMPRESSOR = load_prompt("compressor").instructions

SEARCH_TOOLS = [
    ToolSpec(function={"name": name, "parameters": {"type": "object"}})
    for name in ("wikipedia_search", "fetch_page")
]


def _msg(role: str, content: str | None = None) -> ChatMessage:
    return ChatMessage.model_validate({"role": role, "content": content})


def _call(call_id: str, name: str, **arguments: str) -> ToolCall:
    return ToolCall(
        id=call_id,
        function=ToolCallFunction(name=name, arguments=json.dumps(arguments)),
    )


def _assistant(content: str | None, *calls: ToolCall) -> ChatMessage:
    return ChatMessage(
        role="assistant", content=content, tool_calls=list(calls) or None
    )


def _tool(call_id: str, content: str) -> ChatMessage:
    return ChatMessage(role="tool", content=content, tool_call_id=call_id)


class _Tape:
    """Builds exchanges with a global seq, like the recorder would."""

    def __init__(self, question_id: str | None = "q1") -> None:
        self.question_id = question_id
        self.exchanges: list[Exchange] = []

    def add(
        self,
        request: list[ChatMessage],
        response: ChatMessage,
        *,
        tools: list[ToolSpec] | None = None,
        finish_reason: str | None = None,
    ) -> list[ChatMessage]:
        """Record a call; returns request + response (the next call's prefix)."""
        default_reason = "tool_calls" if response.tool_calls else "stop"
        self.exchanges.append(
            Exchange(
                question_id=self.question_id,
                seq=len(self.exchanges),
                request_messages=request,
                tools=tools or [],
                response=response,
                finish_reason=finish_reason or default_reason,
                model="gpt-oss-120b",
                prompt_tokens=100,
                completion_tokens=10,
                latency_s=0.5,
            )
        )
        return [*request, response]


def _pipeline_tape() -> _Tape:
    """manager -> two interleaved browsers (tool rounds) -> synthesizer."""
    tape = _Tape()
    tape.add(
        [_msg("system", MANAGER), _msg("user", "Who wrote X and when?")],
        _assistant("1. Who wrote X?\n2. When was X written?"),
    )
    b1 = [_msg("system", BROWSER), _msg("user", "Who wrote X?")]
    b2 = [_msg("system", BROWSER), _msg("user", "When was X written?")]
    # Interleaved, as asyncio.gather'ed browsers appear on the wire.
    b1 = tape.add(
        b1,
        _assistant(
            "Searching.",
            _call("a1", "wikipedia_search", query="X author"),
            _call("a2", "wikipedia_search", query="X book"),
        ),
        tools=SEARCH_TOOLS,
    )
    b2 = tape.add(
        b2,
        _assistant(None, _call("b1", "wikipedia_search", query="X date")),
        tools=SEARCH_TOOLS,
    )
    b1 = [*b1, _tool("a1", "[author hits]"), _tool("a2", "[book hits]")]
    b1 = tape.add(
        b1,
        _assistant(None, _call("a3", "fetch_page", url="https://e.org/x")),
        tools=SEARCH_TOOLS,
    )
    # MAF echoes content=None as a missing/empty field: must still chain.
    b2 = [*b2[:-1], _assistant("", *(b2[-1].tool_calls or [])), _tool("b1", "[dates]")]
    tape.add(b2, _assistant("1999. Source: https://e.org/d"), tools=SEARCH_TOOLS)
    b1 = [*b1, _tool("a3", "# X\nby Jane Doe")]
    tape.add(b1, _assistant("Jane Doe. Source: https://e.org/x"), tools=SEARCH_TOOLS)
    tape.add(
        [_msg("system", SYNTHESIZER), _msg("user", "Question + findings")],
        _assistant("Jane Doe wrote X in 1999.\nFINAL ANSWER: Jane Doe, 1999"),
    )
    return tape


def test_groups_interleaved_calls_into_role_conversations() -> None:
    tape = _pipeline_tape()
    conversations = group_conversations(reversed(tape.exchanges))  # order-independent
    assert [len(c.exchanges) for c in conversations] == [1, 3, 2, 1]
    assert not any(c.orphan for c in conversations)

    records, stats = assemble_question(
        tape.exchanges, question_id="q1", source="musique"
    )
    assert [r.record_id for r in records] == [
        "q1:manager:0",
        "q1:browser:0",
        "q1:browser:1",
        "q1:synthesizer:0",
    ]
    assert stats.kept == 4
    assert stats.kept_by_role == {"manager": 1, "browser": 2, "synthesizer": 1}
    assert stats.dropped == {}

    manager, browser0, browser1, synthesizer = records
    assert [m.role for m in manager.messages] == ["system", "user", "assistant"]
    assert manager.tools == []
    assert [m.role for m in browser0.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert browser0.messages[1].content == "Who wrote X?"
    assert browser0.messages[-1].content == "Jane Doe. Source: https://e.org/x"
    assert browser0.tools == SEARCH_TOOLS
    assert browser0.metadata["n_calls"] == 3
    assert browser0.metadata["n_tool_calls"] == 3
    assert browser0.metadata["completion_tokens"] == 30
    assert browser1.messages[1].content == "When was X written?"
    assert len(browser1.messages) == 5
    assert (synthesizer.messages[-1].content or "").endswith("Jane Doe, 1999")
    for record in records:
        assert record.question_id == "q1"
        assert record.source == "musique"
        assert record.origin == "regen"
        assert record.teacher_model == "gpt-oss-120b"
        assert record.metadata["role_matched_by"] == "hand_written"
        assert "reasoning" not in record.model_dump_json()


def test_identical_parallel_browser_starts_stay_separate() -> None:
    tape = _Tape()
    start = [_msg("system", BROWSER), _msg("user", "same sub-question")]
    first = tape.add(start, _assistant(None, _call("x1", "fetch_page", url="u1")))
    second = tape.add(start, _assistant(None, _call("y1", "fetch_page", url="u2")))
    tape.add([*second, _tool("y1", "page two")], _assistant("answer two"))
    tape.add([*first, _tool("x1", "page one")], _assistant("answer one"))

    records, _ = assemble_question(tape.exchanges, question_id="q", source="s")
    assert [r.messages[-1].content for r in records] == ["answer one", "answer two"]
    assert [r.messages[3].content for r in records] == ["page one", "page two"]


def test_drops_length_unfinished_and_empty_final() -> None:
    tape = _Tape()
    tape.add(
        [_msg("system", MANAGER), _msg("user", "q")],
        _assistant("1. truncated sub-ques"),
        finish_reason="length",
    )
    # Browser run that died after its first tool call.
    tape.add(
        [_msg("system", BROWSER), _msg("user", "sub")],
        _assistant(None, _call("c1", "fetch_page", url="u")),
        tools=SEARCH_TOOLS,
    )
    # Reasoning-only reply: content empty once reasoning is stripped.
    tape.add([_msg("system", SYNTHESIZER), _msg("user", "f")], _assistant(None))
    tape.add([_msg("system", COMPRESSOR), _msg("user", "pass")], _assistant("{}"))
    tape.add([_msg("system", "You are a pirate."), _msg("user", "x")], _assistant("y"))
    tape.add([_msg("user", "no system prompt")], _assistant("y"))

    records, stats = assemble_question(tape.exchanges, question_id="q", source="s")
    assert records == []
    assert stats.conversations == 6
    assert stats.dropped == {
        "length": 1,
        "unfinished": 1,
        "empty_final": 1,
        "role_filtered": 1,
        "unknown_role": 1,
        "malformed": 1,
    }

    with_compressor, _ = assemble_question(
        tape.exchanges,
        question_id="q",
        source="s",
        roles=("manager", "browser", "synthesizer", "compressor"),
    )
    assert [r.record_id for r in with_compressor] == ["q:compressor:0"]


def test_orphan_chain_is_kept_and_flagged() -> None:
    tape = _Tape()
    history = [
        _msg("system", BROWSER),
        _msg("user", "sub"),
        _assistant(None, _call("c1", "fetch_page", url="u")),
        _tool("c1", "page"),
    ]
    tape.add(history, _assistant("answer"), tools=SEARCH_TOOLS)
    records, _ = assemble_question(tape.exchanges, question_id="q", source="s")
    assert len(records) == 1
    assert records[0].metadata["orphan"] is True


def test_identify_role_variants_and_heuristics() -> None:
    assert identify_role(MANAGER) == ("manager", "hand_written")
    assert identify_role("  " + BROWSER.replace("\n", "\n  ")) == (
        "browser",
        "hand_written",
    )
    compiled = load_prompt("synthesizer", prefer_compiled=True)
    assert identify_role(compiled.instructions) == ("synthesizer", compiled.source)
    short_synth = load_prompt("synthesizer", answer_mode="short_form")
    long_synth = load_prompt("synthesizer", answer_mode="long_form")
    assert "FINAL ANSWER:" in short_synth.instructions
    assert "FINAL ANSWER:" not in long_synth.instructions
    assert identify_role(short_synth.instructions) == ("synthesizer", "hand_written")
    assert identify_role(long_synth.instructions) == ("synthesizer", "hand_written")
    assert identify_role(BROWSER + "\nExtra data-gen rule.") == (
        "browser",
        "hand_written",
    )
    assert identify_role("You are the Manager agent of a new prompt.") == (
        "manager",
        "heuristic",
    )
    assert identify_role("custom", ["run_python"]) == ("synthesizer", "heuristic")
    assert identify_role("custom", ["wikipedia_search"]) == ("browser", "heuristic")
    assert identify_role("custom") is None


def test_assemble_exchanges_groups_by_question_and_cli(tmp_path: Path) -> None:
    first = _pipeline_tape()
    second = _Tape("q2")
    second.add([_msg("system", MANAGER), _msg("user", "2+2?")], _assistant("DIRECT: 4"))
    untagged = _Tape(None)
    untagged.add([_msg("system", "judge"), _msg("user", "grade")], _assistant("ok"))
    mixed = [*second.exchanges, *first.exchanges, *untagged.exchanges]

    records, stats = assemble_exchanges(mixed, sources={"q1": "musique"})
    assert stats.exchanges == len(mixed)
    assert stats.untagged_exchanges == 1
    assert stats.kept == 5
    assert {r.record_id: r.source for r in records} == {
        "q2:manager:0": "unknown",
        "q1:manager:0": "musique",
        "q1:browser:0": "musique",
        "q1:browser:1": "musique",
        "q1:synthesizer:0": "musique",
    }

    exchanges_path = tmp_path / "exchanges.jsonl"
    out_path = tmp_path / "out" / "records.jsonl"
    assert write_jsonl(exchanges_path, mixed) == len(mixed)
    main(["--exchanges", str(exchanges_path), "--out", str(out_path)])
    assert len(list(read_jsonl(out_path, SFTRecord))) == 5


def test_old_guard_final_turn_keeps_tools_and_folds_nudge() -> None:
    """Old guard: last call with no tools + a user nudge (shape seen in 49/57
    browser records of the ctx-test run) -> nudge folded into the last tool
    result, the shape the current guard sends."""
    from mas_deepr.agents.tool_call_guard import (  # type: ignore[import-untyped, unused-ignore]
        NO_TOOLS_LEFT_INSTRUCTION,
    )

    tape = _Tape()
    chain = tape.add(
        [_msg("system", BROWSER), _msg("user", "Who wrote X?")],
        _assistant(None, _call("a1", "wikipedia_search", query="X")),
        tools=SEARCH_TOOLS,
    )
    chain = [*chain, _tool("a1", "[hits]"), _msg("user", NO_TOOLS_LEFT_INSTRUCTION)]
    tape.add(chain, _assistant("Jane Doe. Source: https://e.org/x"))  # no tools

    [record], stats = assemble_question(tape.exchanges, question_id="q", source="s")
    assert stats.dropped == {}
    assert record.tools == SEARCH_TOOLS
    assert [m.role for m in record.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert record.messages[3].content == f"[hits]\n\n{NO_TOOLS_LEFT_INSTRUCTION}"
    assert record.metadata["forced_final"] is True


def test_new_guard_final_turn_is_kept_as_is() -> None:
    """Current guard: tools kept, nudge already inside the last tool result."""
    from mas_deepr.agents.tool_call_guard import (  # type: ignore[import-untyped, unused-ignore]
        NO_TOOLS_LEFT_INSTRUCTION,
    )

    tape = _Tape()
    chain = tape.add(
        [_msg("system", BROWSER), _msg("user", "Who wrote X?")],
        _assistant(None, _call("a1", "wikipedia_search", query="X")),
        tools=SEARCH_TOOLS,
    )
    chain = [*chain, _tool("a1", f"[hits]\n\n{NO_TOOLS_LEFT_INSTRUCTION}")]
    tape.add(chain, _assistant("Jane Doe. Source: https://e.org/x"), tools=SEARCH_TOOLS)

    [record], stats = assemble_question(tape.exchanges, question_id="q", source="s")
    assert stats.dropped == {}
    assert [m.role for m in record.messages][-2:] == ["tool", "assistant"]
    assert (record.messages[-2].content or "").endswith(NO_TOOLS_LEFT_INSTRUCTION)
    assert record.metadata["forced_final"] is True


def test_orphan_without_tools_borrows_same_role_tools() -> None:
    tape = _Tape()
    tape.add(
        [_msg("system", BROWSER), _msg("user", "sub-q A")],
        _assistant(None, _call("a1", "fetch_page", url="u")),
        tools=SEARCH_TOOLS,
    )
    # A chain whose predecessor was trimmed away (context guard): orphan.
    tape.add(
        [
            _msg("system", BROWSER),
            _msg("user", "sub-q B"),
            _assistant(None, _call("b1", "fetch_page", url="v")),
            _tool("b1", "[trimmed]"),
        ],
        _assistant("answer B"),
    )
    records, _ = assemble_question(tape.exchanges, question_id="q", source="s")
    [orphan] = [r for r in records if r.metadata["orphan"]]
    assert orphan.tools == SEARCH_TOOLS


def test_invalid_tool_calls_removed_with_their_results() -> None:
    tape = _Tape()
    chain = tape.add(
        [_msg("system", BROWSER), _msg("user", "Who wrote X?")],
        _assistant(
            "Searching.",
            _call("w1", "web_search", query="X"),  # invented (gpt-oss habit)
            _call("ok", "wikipedia_search", query="X"),
        ),
        tools=SEARCH_TOOLS,
    )
    chain = [
        *chain,
        _tool("w1", 'Error: Requested function "web_search" not found.'),
        _tool("ok", "[hits]"),
    ]
    chain = tape.add(
        chain,
        _assistant(None, _call("f1", "find", pattern="Jane")),  # only invalid
        tools=SEARCH_TOOLS,
    )
    chain = [*chain, _tool("f1", 'Error: Requested function "find" not found.')]
    tape.add(chain, _assistant("Jane Doe."), tools=SEARCH_TOOLS)

    [record], _ = assemble_question(tape.exchanges, question_id="q", source="s")
    names = [c.function.name for m in record.messages for c in (m.tool_calls or [])]
    assert names == ["wikipedia_search"]
    assert [m.role for m in record.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert "not found" not in record.model_dump_json()
    assert record.metadata["removed_invalid_calls"] == 2
    assert record.metadata["n_tool_calls"] == 1


def test_cut_off_turn_inside_a_kept_chain_drops_the_conversation() -> None:
    """A Browser turn cut at max_tokens and then continued (e.g. a nudge or a
    forced final) must not reach training: the last turn alone looks fine."""
    tape = _Tape()
    prefix = tape.add(
        [_msg("system", BROWSER), _msg("user", "sub")],
        _assistant("I will search for the founding ye"),  # cut mid-thought
        tools=SEARCH_TOOLS,
        finish_reason="length",
    )
    tape.add(
        [*prefix, _msg("user", "Answer now.")],
        _assistant("Founded in 1990."),
        tools=SEARCH_TOOLS,
    )
    records, stats = assemble_question(tape.exchanges, question_id="q", source="s")
    assert records == []
    assert stats.conversations == 1
    assert stats.dropped == {"length": 1}
