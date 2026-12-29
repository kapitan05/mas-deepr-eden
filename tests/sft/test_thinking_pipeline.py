"""End-to-end tests for thinking mode across SFT schema, recorder, assemble,
filter, LLaMA-Factory export, eval probe, preflight, and observability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from agent_framework import Agent, tool
from agent_framework.openai import OpenAIChatCompletionClient
from mas_deepr.config import Settings  # type: ignore[import-untyped, unused-ignore]
from mas_deepr.llm import factory  # type: ignore[import-untyped, unused-ignore]
from mas_deepr.prompts.registry import (  # type: ignore[import-untyped, unused-ignore]
    load_prompt,
)
from openai import AsyncOpenAI

from mas_deepr_eden.obs.context_report import component_shares
from mas_deepr_eden.obs.traces import traces_from_exchanges
from mas_deepr_eden.sft.assemble import assemble_question
from mas_deepr_eden.sft.eval_ckpt import ProbeCase, ProbeReply, score_probe
from mas_deepr_eden.sft.export_llamafactory import (
    ChatTokenizer,
    ExportError,
    check_record,
    load_tokenizer,
    render_qwen3,
    render_segments,
    to_sharegpt,
)
from mas_deepr_eden.sft.export_llamafactory import (
    main as export_main,
)
from mas_deepr_eden.sft.filter import hf_token_counter, record_reject_reasons
from mas_deepr_eden.sft.generate import load_config as load_gen_config
from mas_deepr_eden.sft.grounding import citation_problems, unsupported_numbers
from mas_deepr_eden.sft.preflight import check_chat
from mas_deepr_eden.sft.recorder import ExchangeRecorder, ListSink
from mas_deepr_eden.sft.schema import (
    ChatMessage,
    Exchange,
    SFTRecord,
    ToolCall,
    ToolCallFunction,
    ToolSpec,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
QWEN8B = "Qwen/Qwen3-8B"
TOOLS = [
    ToolSpec(
        function={
            "name": "wikipedia_search",
            "description": "Search Wikipedia.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        }
    )
]


@pytest.fixture(scope="module")
def tok_8b() -> ChatTokenizer:
    try:
        return load_tokenizer(QWEN8B)
    except Exception as exc:
        pytest.skip(f"Qwen3-8B tokenizer unavailable: {type(exc).__name__}")


def _call(cid: str, name: str, args: dict[str, object]) -> ToolCall:
    return ToolCall(
        id=cid,
        function=ToolCallFunction(name=name, arguments=json.dumps(args)),
    )


def _thinking_browser_record(*, with_text: bool = False) -> SFTRecord:
    return SFTRecord(
        record_id="q1:browser:0",
        question_id="q1",
        source="musique",
        role="browser",
        origin="regen",
        messages=[
            ChatMessage(role="system", content="You are the Browser/Retrieval agent."),
            ChatMessage(role="user", content="Who founded Acme?"),
            ChatMessage(
                role="assistant",
                content="Checking Wikipedia." if with_text else None,
                reasoning_content="I need to verify who founded Acme via Wikipedia.",
                tool_calls=[_call("c1", "wikipedia_search", {"query": "Acme"})],
            ),
            ChatMessage(
                role="tool",
                content=(
                    '[{"title": "Acme", "url": "https://en.wikipedia.org/wiki/Acme", '
                    '"snippet": "Founded by Jane Doe in 1990."}]'
                ),
                tool_call_id="c1",
            ),
            ChatMessage(
                role="assistant",
                reasoning_content=(
                    "Wikipedia states Jane Doe founded Acme in 1990 (not 1888)."
                ),
                content="Jane Doe founded Acme in 1990.\nhttps://en.wikipedia.org/wiki/Acme",
            ),
        ],
        tools=TOOLS,
        teacher_model="QuantTrio/Qwen3-235B-A22B-Thinking-2507-AWQ",
    )


# -- schema -------------------------------------------------------------------


def test_chat_message_reasoning_serialization_backward_compatible() -> None:
    plain = ChatMessage(role="assistant", content="hello")
    assert "reasoning_content" not in plain.model_dump()
    assert "reasoning" not in plain.model_dump_json()

    thinking = ChatMessage(
        role="assistant", content="hello", reasoning_content="let me think"
    )
    dumped = thinking.model_dump()
    assert dumped["reasoning_content"] == "let me think"
    roundtrip = ChatMessage.model_validate_json(thinking.model_dump_json())
    assert roundtrip == thinking


# -- recorder + MAF round-trip ------------------------------------------------


async def test_recorder_thinking_roundtrips_reasoning_and_keeps_maf_clean() -> None:
    seen_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_requests.append(body)
        if len(seen_requests) == 1:
            return httpx.Response(
                200,
                json={
                    "id": "1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "qwen3-235b-think",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "First I should look up Acme.",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_abc",
                                        "type": "function",
                                        "function": {
                                            "name": "wikipedia_search",
                                            "arguments": '{"query": "Acme"}',
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 12},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "2",
                "object": "chat.completion",
                "created": 0,
                "model": "qwen3-235b-think",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Evidence says Jane Doe.",
                            "content": "Jane Doe founded Acme.",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 25, "completion_tokens": 10},
            },
        )

    @tool
    def wikipedia_search(query: str) -> str:
        """Search Wikipedia."""
        return "Jane Doe founded Acme."

    sink = ListSink()
    recorder = ExchangeRecorder(sink, force_first_search=True, keep_reasoning=True)
    with recorder.install(transport=httpx.MockTransport(handler)):
        oai = factory._build_async_client(
            api_key="k", base_url="http://teacher/v1", settings=Settings()
        )
    agent = Agent(
        OpenAIChatCompletionClient(model="qwen3-235b-think", async_client=oai),
        instructions=load_prompt("browser").instructions,
        name="browser",
        tools=[wikipedia_search],
    )
    result = await agent.run("Who founded Acme?")

    # 1. MAF sees ONLY clean visible answer (no <think> leak).
    assert result.text == "Jane Doe founded Acme."
    # 2. force_first_search recognized reasoning_content as reason -> zero retries!
    assert len(seen_requests) == 2
    assert recorder.browser_turns["plain"] == 1
    assert recorder.browser_turns["reminded"] == 0
    # 3. Turn 2 wire request had Turn 1's reasoning_content re-attached!
    turn1_echo = seen_requests[1]["messages"][2]
    assert turn1_echo["role"] == "assistant"
    assert turn1_echo["reasoning_content"] == "First I should look up Acme."
    # 4. Assembled SFTRecord retains reasoning on BOTH turns.
    records, stats = assemble_question(
        [e.model_copy(update={"question_id": "q1"}) for e in sink.exchanges],
        question_id="q1",
        source="musique",
    )
    assert stats.kept == 1
    msgs = records[0].messages
    assert msgs[2].reasoning_content == "First I should look up Acme."
    assert msgs[4].reasoning_content == "Evidence says Jane Doe."
    assert records[0].metadata["has_reasoning"] is True
    assert records[0].metadata["reasoning_chars"] > 20


async def test_recorder_splits_inline_think_before_maf_sees_it() -> None:
    """Server without --reasoning-parser returns raw <think> in content."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "1",
                "object": "chat.completion",
                "created": 0,
                "model": "qwen3-8b",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": (
                                "<think>\n1. Fake list item\n</think>\n\n"
                                "1. Real sub-question"
                            ),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 8},
            },
        )

    sink = ListSink()
    recorder = ExchangeRecorder(sink, keep_reasoning=True)
    client = AsyncOpenAI(
        api_key="k",
        base_url="http://teacher/v1",
        http_client=recorder.http_client(transport=httpx.MockTransport(handler)),
    )
    resp = await client.chat.completions.create(
        model="qwen3-8b", messages=[{"role": "user", "content": "q"}]
    )
    assert resp.choices[0].message.content == "1. Real sub-question"
    assert "<think>" not in (resp.choices[0].message.content or "")
    assert sink.exchanges[0].response.reasoning_content == "1. Fake list item"
    assert sink.exchanges[0].response.content == "1. Real sub-question"


async def test_recorder_injects_disable_thinking_for_hybrid_nothink() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "1",
                "object": "chat.completion",
                "created": 0,
                "model": "Qwen/Qwen3-8B",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "OK"},
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )

    sink = ListSink()
    recorder = ExchangeRecorder(sink, disable_thinking_in_request=True)
    client = AsyncOpenAI(
        api_key="k",
        base_url="http://vllm/v1",
        http_client=recorder.http_client(transport=httpx.MockTransport(handler)),
    )
    await client.chat.completions.create(
        model="Qwen/Qwen3-8B", messages=[{"role": "user", "content": "hi"}]
    )
    assert captured[0]["chat_template_kwargs"] == {"enable_thinking": False}


async def test_recorder_injects_profile_sampling_and_keeps_request_values() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "1",
                "object": "chat.completion",
                "created": 0,
                "model": "policy",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "OK"},
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )

    sampling = {"top_k": 20, "min_p": 0.0, "presence_penalty": 1.0}
    recorder = ExchangeRecorder(ListSink(), keep_reasoning=True, sampling=sampling)
    client = AsyncOpenAI(
        api_key="k",
        base_url="http://vllm/v1",
        http_client=recorder.http_client(transport=httpx.MockTransport(handler)),
    )
    msgs: Any = [{"role": "user", "content": "hi"}]
    await client.chat.completions.create(model="policy", messages=msgs, max_tokens=64)
    await client.chat.completions.create(
        model="policy", messages=msgs, presence_penalty=0.5
    )
    assert {k: captured[0][k] for k in sampling} == sampling
    assert captured[0]["max_tokens"] == 64
    assert captured[1]["presence_penalty"] == 0.5  # the request's own value wins
    assert captured[1]["top_k"] == 20


def test_profile_sampling_reaches_generate_config() -> None:
    from mas_deepr_eden.sft.generate import load_config, sampling_extras

    _IO = ["prompts=p.jsonl", "out_dir=o"]

    cfg = load_config(None, [*_IO, "profile=qwen3-8b-think"])
    assert (cfg.temperature, cfg.top_p, cfg.max_tokens) == (0.6, 0.95, 6144)
    assert sampling_extras(cfg) == {"top_k": 20, "min_p": 0.0, "presence_penalty": 1.0}
    teacher = load_config(
        None, [*_IO, "profile=qwen3-235b-think", "presence_penalty=0"]
    )
    assert teacher.max_tokens == 8192 and teacher.presence_penalty == 0.0
    plain = load_config(None, _IO)
    assert sampling_extras(plain) == {} and plain.max_tokens is None


def test_assemble_rehydrates_reasoning_when_client_did_not_echo_it() -> None:
    """Defense-in-depth: even if wire requests lacked reasoning_content,
    Conversation.messages() restores it from earlier exchange responses."""
    sys_msg = ChatMessage(role="system", content=load_prompt("browser").instructions)
    usr_msg = ChatMessage(role="user", content="Who founded Acme?")
    call = _call("c1", "wikipedia_search", {"query": "Acme"})
    ex1 = Exchange(
        question_id="q1",
        seq=0,
        request_messages=[sys_msg, usr_msg],
        tools=TOOLS,
        response=ChatMessage(
            role="assistant",
            content=None,
            reasoning_content="Turn 1 thought.",
            tool_calls=[call],
        ),
        finish_reason="tool_calls",
        model="qwen3-8b",
    )
    # Turn 2 request omits reasoning_content on turn 1 (unpatched MAF echo).
    ex2 = Exchange(
        question_id="q1",
        seq=1,
        request_messages=[
            sys_msg,
            usr_msg,
            ChatMessage(role="assistant", content=None, tool_calls=[call]),
            ChatMessage(role="tool", content="Jane Doe.", tool_call_id="c1"),
        ],
        tools=TOOLS,
        response=ChatMessage(
            role="assistant",
            content="Jane Doe.",
            reasoning_content="Turn 2 thought.",
        ),
        finish_reason="stop",
        model="qwen3-8b",
    )
    records, stats = assemble_question([ex1, ex2], question_id="q1", source="musique")
    assert stats.kept == 1
    assert records[0].messages[2].reasoning_content == "Turn 1 thought."
    assert records[0].messages[4].reasoning_content == "Turn 2 thought."


# -- filter + grounding -------------------------------------------------------


def test_filter_grounding_accepts_thinking_ignores_thought_numbers() -> None:
    record = _thinking_browser_record(with_text=False)
    # reasoning_content contains "(not 1888)" which is NOT in tool evidence,
    # while visible content only mentions 1990 (which IS in evidence).
    assert unsupported_numbers(record) == set()
    assert citation_problems(record) == []
    reasons = record_reject_reasons(
        record,
        require_shown_sources=True,
        require_call_reasons=True,
        require_grounded_numbers=True,
    )
    assert reasons == []


def test_hf_token_counter_includes_thinking_tokens(tok_8b: ChatTokenizer) -> None:
    _ = tok_8b  # ensures tokenizer is cached
    counter = hf_token_counter(QWEN8B, thinking=True)
    short_rec = _thinking_browser_record()
    long_rec = short_rec.model_copy(
        update={
            "messages": [
                m.model_copy(
                    update={
                        "reasoning_content": (m.reasoning_content or "") + " step" * 80
                    }
                )
                if m.reasoning_content
                else m
                for m in short_rec.messages
            ]
        }
    )
    assert counter(long_rec) > counter(short_rec) + 60


# -- export_llamafactory with real Qwen3-8B tokenizer -------------------------


@pytest.mark.parametrize("with_text", [False, True])
def test_export_qwen3_thinking_matches_8b_tokenizer_byte_for_byte(
    tok_8b: ChatTokenizer, with_text: bool
) -> None:
    record = _thinking_browser_record(with_text=with_text)
    check = check_record(record, tok_8b, template="qwen3")
    assert check.errors == [], check.errors
    assert check.n_tokens > 50

    row = to_sharegpt(record, thinking=True)
    rendered = render_qwen3(row)
    assert (
        "<think>\nI need to verify who founded Acme via Wikipedia.\n</think>\n\n"
        in rendered
    )
    assert (
        "<think>\nWikipedia states Jane Doe founded Acme in 1990 (not 1888)."
        "\n</think>\n\n" in rendered
    )

    # Every <think> span is trained; every <tool_response> is masked.
    segments = render_segments(row, template="qwen3")
    trained_text = "".join(t for t, is_tr in segments if is_tr)
    masked_text = "".join(t for t, is_tr in segments if not is_tr)
    assert "I need to verify who founded Acme" in trained_text
    assert "Wikipedia states Jane Doe founded Acme" in trained_text
    assert "<tool_response>" not in trained_text
    assert "<tool_response>" in masked_text


def test_export_qwen3_8b_nothink_with_custom_jinja_matches(
    tok_8b: ChatTokenizer,
) -> None:
    jinja = (REPO_ROOT / "sft" / "configs" / "qwen3_nothink.jinja").read_text(
        encoding="utf-8"
    )
    # Non-thinking record (no reasoning_content).
    record = _thinking_browser_record(with_text=True).model_copy(
        update={
            "messages": [
                m.model_copy(update={"reasoning_content": None})
                for m in _thinking_browser_record(with_text=True).messages
            ]
        }
    )
    check = check_record(record, tok_8b, template="qwen3_nothink", chat_template=jinja)
    assert check.errors == [], check.errors


def test_export_rejects_raw_think_in_visible_content() -> None:
    bad = _thinking_browser_record().model_copy(
        update={
            "messages": [
                *_thinking_browser_record().messages[:-1],
                ChatMessage(role="assistant", content="<think>raw</think> ans"),
            ]
        }
    )
    with pytest.raises(ExportError, match="<think>"):
        to_sharegpt(bad, thinking=True)


def test_export_cli_profile_sets_template_and_cutoff(
    tmp_path: Path, tok_8b: ChatTokenizer
) -> None:
    _ = tok_8b
    rec_path = tmp_path / "filtered.jsonl"
    rec_path.write_text(_thinking_browser_record().model_dump_json() + "\n")
    out_dir = tmp_path / "out"
    export_main(
        [
            "--records",
            str(rec_path),
            "--out-dir",
            str(out_dir),
            "--profile",
            "qwen3-8b-think",
        ]
    )
    stats = json.loads((out_dir / "dataset_stats.json").read_text())
    assert stats["template"] == "qwen3"
    assert stats["tokenizer"] == QWEN8B
    assert stats["max_tokens"] == 20480
    assert stats["mas_deepr_sft"]["export"]["kept"] == 1


# -- eval_ckpt, preflight, generate.load_config, obs --------------------------


def test_probe_scoring_accepts_reasoning_content() -> None:
    rec = _thinking_browser_record(with_text=False)
    case = ProbeCase(
        record_id=rec.record_id,
        role="browser",
        messages=rec.messages[:2],
        tools=[t.model_dump() for t in rec.tools],
        target=rec.messages[2],
    )
    reply = ProbeReply(
        content="",
        reasoning_content="Checking Wikipedia.",
        tool_calls=[("wikipedia_search", '{"query": "Acme"}')],
        finish_reason="tool_calls",
    )
    scores = score_probe(case, reply)
    assert scores["reason_written"] == 1.0
    assert scores["thinking_present"] == 1.0
    assert scores["action_match"] == 1.0


async def test_preflight_chat_thinking_and_disable_thinking() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "just say ok",
                            "content": "OK",
                        }
                    }
                ],
                "usage": {"total_tokens": 12},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        c1 = await check_chat(
            client, "http://x/v1", "policy", tools=True, thinking=True
        )
        c2 = await check_chat(
            client, "http://x/v1", "policy", tools=False, disable_thinking=True
        )
    assert c1.ok and "reasoning_chars=11" in c1.detail
    assert bodies[0]["max_tokens"] == 256
    assert c2.ok
    assert bodies[1]["chat_template_kwargs"] == {"enable_thinking": False}


def test_generate_load_config_profile_precedence() -> None:
    # eval_gen.yaml sets teacher_model: policy -> profile keeps it!
    cfg_eval = load_gen_config(
        REPO_ROOT / "sft" / "configs" / "eval_gen.yaml",
        ["profile=qwen3-8b-think"],
    )
    assert cfg_eval.teacher_model == "policy"
    assert cfg_eval.thinking is True
    assert cfg_eval.temperature == 0.6
    assert cfg_eval.top_p == 0.95
    assert cfg_eval.final_turn_keeps_tools is True

    # generate.yaml has no teacher_model -> profile fills teacher_model!
    cfg_gen = load_gen_config(
        REPO_ROOT / "sft" / "configs" / "generate.yaml",
        ["profile=qwen3-235b-think"],
    )
    assert cfg_gen.teacher_model == "QuantTrio/Qwen3-235B-A22B-Thinking-2507-AWQ"
    assert cfg_gen.thinking is True
    assert cfg_gen.temperature == 0.6
    assert cfg_gen.top_p == 0.95


def test_obs_traces_and_context_report_track_reasoning() -> None:
    rec = _thinking_browser_record(with_text=False)
    ex_row = {
        "question_id": "q1",
        "request_messages": [m.model_dump() for m in rec.messages[:2]],
        "tools": [t.model_dump() for t in rec.tools],
        "response": rec.messages[2].model_dump(),
        "finish_reason": "tool_calls",
        "prompt_tokens": 50,
        "completion_tokens": 30,
    }
    traces = traces_from_exchanges([ex_row])
    assert traces["q1"].call_turns == 1
    assert traces["q1"].call_turns_without_reason == 0
    assert traces["q1"].thinking_turns == 1
    assert traces["q1"].reasoning_chars > 10

    shares = component_shares([rec], lambda s: len(s.split()))
    assert shares["browser"]["reasoning"] > 0
