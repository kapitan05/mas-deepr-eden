"""Shared SFT data contracts.

Every SFT stage reads/writes these models as JSONL (one model per line):

    PromptItem      prompt pool (data/prompt_pool.py)        -> prompts.jsonl
    Exchange        one recorded chat/completions call        -> exchanges.jsonl
    SFTRecord       one role conversation = one SFT sample    -> records.jsonl
    (LLaMA-Factory sharegpt rows are produced from SFTRecord by export)

Messages use the OpenAI chat format exactly as sent on the wire to the
teacher, so what we train on is byte-for-byte what the model saw.
"""

from typing import Any, Literal, cast

from pydantic import BaseModel, Field, SerializerFunctionWrapHandler, model_serializer

Role = Literal["manager", "browser", "synthesizer", "compressor"]
Origin = Literal["regen", "rewrite"]
AnswerKind = Literal["short_form", "long_form"]


class ToolCallFunction(BaseModel):
    name: str
    arguments: str  # JSON-encoded, as in the OpenAI API


class ToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: ToolCallFunction


class ChatMessage(BaseModel):
    """One OpenAI-format chat message.

    ``reasoning_content`` holds the model's ``<think>...</think>`` chain of
    thought when training/evaluating a thinking profile; omitted from serialized
    output when ``None`` so non-thinking JSONL stays byte-identical.
    """

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        if data.get("reasoning_content") is None:
            data.pop("reasoning_content", None)
        return data


class ToolSpec(BaseModel):
    """OpenAI function-tool schema: {"type": "function", "function": {...}}."""

    type: Literal["function"] = "function"
    function: dict[str, Any]


class RubricItem(BaseModel):
    criterion: str
    weight: float


class PromptItem(BaseModel):
    """One question to generate trajectories for."""

    question_id: str
    source: str  # dr_tulu_sft | musique | hotpotqa | ...
    prompt: str
    kind: AnswerKind
    answer: str | None = None
    answer_aliases: list[str] = Field(default_factory=list)
    rubrics: list[RubricItem] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Exchange(BaseModel):
    """One recorded chat/completions request/response pair."""

    question_id: str | None
    seq: int  # monotonically increasing per process, preserves call order
    request_messages: list[ChatMessage]
    tools: list[ToolSpec] = Field(default_factory=list)
    response: ChatMessage
    finish_reason: str | None = None
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0


class SFTRecord(BaseModel):
    """One role conversation, ready for SFT.

    ``messages`` = system + user + (assistant/tool)* + final assistant.
    Loss is applied to assistant turns only; tool turns are masked.
    """

    record_id: str  # f"{question_id}:{role}:{index}"
    question_id: str
    source: str
    role: Role
    origin: Origin
    messages: list[ChatMessage]
    tools: list[ToolSpec] = Field(default_factory=list)
    teacher_model: str
    score: float | None = None  # filled by sft/filter.py
    n_tokens: int | None = None  # filled by export/filter (policy tokenizer)
    metadata: dict[str, Any] = Field(default_factory=dict)
