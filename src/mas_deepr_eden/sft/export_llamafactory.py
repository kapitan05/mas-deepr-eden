"""``SFTRecord`` -> LLaMA-Factory sharegpt dataset (+ chat-template check).

Conventions, read from upstream LLaMA-Factory ``main`` (data/README.md,
data/converter.py, data/formatter.py, data/tool_utils.py, data/template.py):

* Row: ``{"conversations": [{"from", "value"}...], "tools": "<json list>"}``.
  A leading ``from: system`` turn is taken as the system prompt.
* After the system turn, turns must alternate strictly
  ``human|observation`` -> ``gpt|function_call`` and end on the latter;
  only ``gpt``/``function_call`` turns get loss (observations are masked).
* ``function_call`` value is JSON ``{"name", "arguments": {..}}`` or a list
  of those for parallel calls. Text before the call is kept by wrapping the
  JSON as ``text\\n<tool_call>JSON</tool_call>`` (``FunctionFormatter``
  splits on the template's ``tool_call_words``).
* ``tools`` is a JSON list of function schemas; ``QwenToolUtils`` wraps
  each as ``{"type": "function", "function": ...}``.
* Strict alternation leaves room for one observation per round, so the
  results of parallel calls are merged into a single observation joined by
  ``_OBSERVATION_JOIN`` -- which makes template ``qwen3_nothink`` emit the
  same bytes as Qwen3's own chat template does for consecutive tool turns.

``render_qwen3_nothink`` re-implements that template in a few lines so
``chat_template_check`` can assert LLaMA-Factory's training text equals the
tokenizer's ``apply_chat_template`` output (what vLLM serves) without
installing LLaMA-Factory here.
"""

import argparse
import hashlib
import json
import logging
import os
import re
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, TypedDict, cast

from pydantic import BaseModel, Field

from mas_deepr_eden.sft.data_ready import file_sha256
from mas_deepr_eden.sft.schema import ChatMessage, Role, SFTRecord, ToolCall
from mas_deepr_eden.thinking import (
    THINK_CLOSE,
    THINK_OPEN,
    format_thinking,
    normalize_reasoning,
)

logger = logging.getLogger(__name__)

TemplateMode = Literal["qwen3_nothink", "qwen3"]
DEFAULT_TOKENIZER = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_DATASET_NAME = "mas_deepr_sft"
DEFAULT_MAX_TOKENS = 16384
DEFAULT_TEMPLATE: TemplateMode = "qwen3_nothink"
VAL_SUFFIX = "_val"

ShareGPTFrom = Literal["system", "human", "gpt", "function_call", "observation"]

_ASSISTANT_TAGS: tuple[ShareGPTFrom, ...] = ("gpt", "function_call")
_OBSERVATION_JOIN = "\n</tool_response>\n<tool_response>\n"
_TOOL_CALL_WORDS = ("<tool_call>", "</tool_call>")
# LLaMA-Factory tool_utils.QWEN_TOOL_PROMPT, with {tool_text} = "\n<json>" per tool.
_QWEN_TOOL_PROMPT = (
    "\n\n# Tools\n\nYou may call one or more functions to assist with the user "
    "query.\n\nYou are provided with function signatures within <tools></tools> "
    "XML tags:\n<tools>{tool_text}\n</tools>\n\nFor each function call, return a "
    "json object with function name and arguments within <tool_call></tool_call> "
    'XML tags:\n<tool_call>\n{{"name": <function-name>, "arguments": '
    "<args-json-object>}}\n</tool_call>"
)
_RENDERED_CALL_RE = re.compile(
    r'<tool_call>\n\{"name": "[^"\n]+", "arguments": \{.*?\}\}\n</tool_call>',
    re.DOTALL,
)


# "from" is a keyword, hence the functional form.
ShareGPTMessage = TypedDict("ShareGPTMessage", {"from": ShareGPTFrom, "value": str})


class ShareGPTRow(TypedDict):
    conversations: list[ShareGPTMessage]
    tools: str


class ExportError(ValueError):
    """The record cannot be expressed as a valid sharegpt row."""


class TemplateMismatchError(AssertionError):
    """Rendered text is not what the hermes tool parser / Qwen3 template expects."""


class TemplateCheck(BaseModel):
    record_id: str
    n_tokens: int
    over_limit: bool
    errors: list[str] = Field(default_factory=list)


class ChatTokenizer(Protocol):
    """The slice of a HF tokenizer we use."""

    def apply_chat_template(
        self,
        conversation: list[dict[str, object]],
        *,
        tools: list[dict[str, object]] | None = ...,
        tokenize: bool = ...,
        add_generation_prompt: bool = ...,
        chat_template: str | None = ...,
        **kwargs: Any,
    ) -> str: ...

    def encode(self, text: str, *, add_special_tokens: bool = ...) -> list[int]: ...


# -- SFTRecord -> sharegpt ----------------------------------------------


def _parsed_arguments(call: ToolCall) -> dict[str, object]:
    try:
        arguments = json.loads(call.function.arguments or "{}")
    except json.JSONDecodeError as exc:
        raise ExportError(f"tool call {call.function.name!r}: invalid JSON") from exc
    if not isinstance(arguments, dict):
        raise ExportError(f"tool call {call.function.name!r}: arguments not an object")
    return cast(dict[str, object], arguments)


def _function_call_value(message: ChatMessage, *, thinking: bool = False) -> str:
    calls = [
        {"name": call.function.name, "arguments": _parsed_arguments(call)}
        for call in message.tool_calls or []
    ]
    payload = json.dumps(calls[0] if len(calls) == 1 else calls, ensure_ascii=False)
    content = message.content or ""
    if any(word in content for word in _TOOL_CALL_WORDS):
        raise ExportError("assistant text contains raw <tool_call> markup")
    if thinking:
        if THINK_OPEN in content or THINK_CLOSE in content:
            raise ExportError("assistant text contains raw <think> markup")
        rc = normalize_reasoning(message.reasoning_content)
        if rc is not None:
            prefix = format_thinking(rc, content)
            sep = "\n" if content else ""
            return f"{prefix}{sep}{_TOOL_CALL_WORDS[0]}{payload}{_TOOL_CALL_WORDS[1]}"
    if not content:
        return payload
    return f"{content}\n{_TOOL_CALL_WORDS[0]}{payload}{_TOOL_CALL_WORDS[1]}"


def _gpt_value(message: ChatMessage, *, thinking: bool = False) -> str:
    content = message.content or ""
    if thinking:
        if THINK_OPEN in content or THINK_CLOSE in content:
            raise ExportError("assistant text contains raw <think> markup")
        rc = normalize_reasoning(message.reasoning_content)
        if rc is not None:
            return format_thinking(rc, content)
    return content


def to_sharegpt(record: SFTRecord, *, thinking: bool = False) -> ShareGPTRow:
    """Convert one record; raises ``ExportError`` if it can't train as-is.

    With ``thinking=True``, ``ChatMessage.reasoning_content`` is embedded as
    canonical Qwen3 ``<think>\\n...\\n</think>\\n\\n`` ahead of visible text
    and/or ``<tool_call>`` payloads for LLaMA-Factory's ``qwen3`` template.
    """
    turns: list[ShareGPTMessage] = []
    messages = list(record.messages)
    if messages and messages[0].role == "system":
        turns.append({"from": "system", "value": messages[0].content or ""})
        messages = messages[1:]

    body: list[ShareGPTMessage] = []
    for message in messages:
        if message.role == "user":
            body.append({"from": "human", "value": message.content or ""})
        elif message.role == "assistant":
            if message.tool_calls:
                value = _function_call_value(message, thinking=thinking)
                body.append({"from": "function_call", "value": value})
            else:
                gpt_val = _gpt_value(message, thinking=thinking)
                body.append({"from": "gpt", "value": gpt_val})
        elif message.role == "tool":
            content = message.content or ""
            if body and body[-1]["from"] == "observation":
                body[-1]["value"] += _OBSERVATION_JOIN + content
            else:
                body.append({"from": "observation", "value": content})
        else:
            raise ExportError(f"unexpected {message.role!r} turn after the first")

    if not body or len(body) % 2 != 0:
        raise ExportError("conversation must be non-empty and end on an assistant turn")
    for index, turn in enumerate(body):
        tag = turn["from"]
        previous = body[index - 1]["from"] if index > 0 else None
        if index % 2 == 1:
            if tag not in _ASSISTANT_TAGS:
                raise ExportError(f"turn {index} is {tag!r}, breaks alternation")
            continue
        # A tool round must be answered by its results, and only by them.
        expected = "observation" if previous == "function_call" else "human"
        if tag != expected:
            raise ExportError(f"turn {index} is {tag!r}, expected {expected!r}")
    if not body[-1]["value"].strip():
        raise ExportError("final assistant turn is empty")

    tools = [tool.function for tool in record.tools]
    return {
        "conversations": turns + body,
        "tools": json.dumps(tools, ensure_ascii=False),
    }


def dataset_info_entry(file_name: str) -> dict[str, object]:
    """The ``dataset_info.json`` value for a file written by this module."""
    return {
        "file_name": file_name,
        "formatting": "sharegpt",
        "columns": {"messages": "conversations", "tools": "tools"},
        "tags": {
            "role_tag": "from",
            "content_tag": "value",
            "user_tag": "human",
            "assistant_tag": "gpt",
            "observation_tag": "observation",
            "function_tag": "function_call",
            "system_tag": "system",
        },
    }


# -- LLaMA-Factory `qwen3_nothink` emulation ------------------------------


def _format_function(value: str) -> str:
    """``FunctionFormatter.apply`` + ``QwenToolUtils.function_formatter``."""
    match = re.search(
        rf"{re.escape(_TOOL_CALL_WORDS[0])}(.*?){re.escape(_TOOL_CALL_WORDS[1])}",
        value,
        re.DOTALL,
    )
    prefix, payload = "", value
    if match is not None:
        prefix, payload = value.replace(match.group(0), ""), match.group(1)
    calls = json.loads(payload)
    if not isinstance(calls, list):
        calls = [calls]
    rendered = [
        json.dumps(
            {"name": call["name"], "arguments": call["arguments"]}, ensure_ascii=False
        )
        for call in calls
    ]
    return prefix + "\n".join(f"<tool_call>\n{text}\n</tool_call>" for text in rendered)


_EMPTY_THINK = f"{THINK_OPEN}\n\n{THINK_CLOSE}\n\n"


def render_segments(
    row: ShareGPTRow, *, template: TemplateMode = DEFAULT_TEMPLATE
) -> list[tuple[str, bool]]:
    """LLaMA-Factory ``qwen3_nothink`` / ``qwen3`` emulation as ``(text, trained)``.

    ``trained`` marks the assistant turns (``gpt`` / ``function_call``) up to
    and including ``<|im_end|>``; LLaMA-Factory 885a4ca also trains the
    ``\\n`` after it (ledger P1), kept here in the untrained piece that
    follows. Everything else (system, user, tool results) gets no loss.

    With ``template="qwen3"`` (``ReasoningTemplate``, ``enable_thinking=True``),
    assistant turns keep their ``<think>...</think>`` spans trained, and any
    assistant turn without ``<think>`` receives an empty trained
    ``<think>\\n\\n</think>\\n\\n`` prefix (exact LF 885a4ca behavior).
    """
    turns = list(row["conversations"])
    system = ""
    if turns and turns[0]["from"] == "system":
        system = turns[0]["value"]
        turns = turns[1:]
    tools = json.loads(row["tools"]) if row["tools"] else []
    tool_text = ""
    if tools:
        listed = "".join(
            "\n"
            + json.dumps(
                tool
                if tool.get("type") == "function"
                else {"type": "function", "function": tool},
                ensure_ascii=False,
            )
            for tool in tools
        )
        tool_text = _QWEN_TOOL_PROMPT.format(tool_text=listed)
        if not system:
            tool_text = tool_text.lstrip("\n")

    out: list[tuple[str, bool]] = []
    if system or tool_text:
        out.append((f"<|im_start|>system\n{system}{tool_text}<|im_end|>\n", False))
    for turn in turns:
        value = turn["value"]
        if turn["from"] == "human":
            out.append(
                (f"<|im_start|>user\n{value}<|im_end|>\n<|im_start|>assistant\n", False)
            )
        elif turn["from"] == "observation":
            out.append(
                (
                    f"<|im_start|>user\n<tool_response>\n{value}\n</tool_response>"
                    "<|im_end|>\n<|im_start|>assistant\n",
                    False,
                )
            )
        elif turn["from"] == "function_call":
            rendered = _format_function(value)
            if (
                template == "qwen3"
                and THINK_OPEN not in value
                and THINK_CLOSE not in value
            ):
                rendered = _EMPTY_THINK + rendered
            out.append((f"{rendered}<|im_end|>", True))
            out.append(("\n", False))
        else:
            rendered = value
            if (
                template == "qwen3"
                and THINK_OPEN not in value
                and THINK_CLOSE not in value
            ):
                rendered = _EMPTY_THINK + rendered
            out.append((f"{rendered}<|im_end|>", True))
            out.append(("\n", False))
    return out


def render_qwen3_nothink(row: ShareGPTRow) -> str:
    """Text LLaMA-Factory trains on for ``row`` with template ``qwen3_nothink``."""
    return "".join(text for text, _ in render_segments(row, template="qwen3_nothink"))


def render_qwen3(row: ShareGPTRow) -> str:
    """Text LLaMA-Factory trains on for ``row`` with template ``qwen3``."""
    return "".join(text for text, _ in render_segments(row, template="qwen3"))


# -- chat-template check ------------------------------------------------


def _hf_messages(
    record: SFTRecord, *, thinking: bool = False
) -> list[dict[str, object]]:
    """OpenAI messages for ``apply_chat_template`` (arguments as objects)."""
    messages: list[dict[str, object]] = []
    for message in record.messages:
        item: dict[str, object] = {
            "role": message.role,
            "content": message.content or "",
        }
        if thinking and message.reasoning_content:
            item["reasoning_content"] = message.reasoning_content
        if message.tool_calls:
            item["tool_calls"] = [
                {
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": _parsed_arguments(call),
                    },
                }
                for call in message.tool_calls
            ]
        messages.append(item)
    return messages


def load_tokenizer(tokenizer_name: str = DEFAULT_TOKENIZER) -> ChatTokenizer:
    """Tokenizer only -- no torch needed."""
    from transformers import AutoTokenizer

    return cast(ChatTokenizer, AutoTokenizer.from_pretrained(tokenizer_name))


def check_record(
    record: SFTRecord,
    tokenizer: ChatTokenizer,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    template: TemplateMode = DEFAULT_TEMPLATE,
    chat_template: str | None = None,
) -> TemplateCheck:
    """Render one record both ways and collect any format problems."""
    errors: list[str] = []
    thinking = template == "qwen3"
    try:
        row = to_sharegpt(record, thinking=thinking)
        trained = render_qwen3(row) if thinking else render_qwen3_nothink(row)
        tpl_kwargs: dict[str, Any] = {}
        if chat_template is not None:
            tpl_kwargs["chat_template"] = chat_template
        if thinking:
            tpl_kwargs["enable_thinking"] = True
        served = tokenizer.apply_chat_template(
            _hf_messages(record, thinking=thinking),
            tools=[tool.model_dump() for tool in record.tools] or None,
            tokenize=False,
            add_generation_prompt=False,
            **tpl_kwargs,
        )
    except ExportError as exc:
        return TemplateCheck(
            record_id=record.record_id, n_tokens=0, over_limit=False, errors=[str(exc)]
        )

    if trained != served:
        errors.append(f"LLaMA-Factory {template} text != tokenizer chat template")
    n_calls = sum(len(m.tool_calls or []) for m in record.messages)
    n_results = sum(1 for m in record.messages if m.role == "tool")
    # Count in the conversation part only: the system block's tool
    # instructions contain a literal <tool_call> example.
    conversation = (
        served.split("<|im_end|>\n", 1)[1] if "<|im_end|>\n" in served else ""
    )
    if len(_RENDERED_CALL_RE.findall(conversation)) != n_calls:
        errors.append(
            f"expected {n_calls} hermes <tool_call> blocks "
            f"(found {len(_RENDERED_CALL_RE.findall(conversation))})"
        )
    if conversation.count("<tool_call>") != n_calls:
        errors.append("stray <tool_call> markup outside rendered tool calls")
    if thinking and conversation.count(THINK_OPEN) != conversation.count(THINK_CLOSE):
        errors.append("unbalanced <think>/<\\/think> tags in rendered conversation")
    n_rendered_results = conversation.count("\n<tool_response>\n")
    if n_rendered_results < n_results or (
        conversation.count("</tool_response>") < n_results
    ):
        errors.append(f"expected {n_results} <tool_response> blocks")
    for message in record.messages:
        if message.role == "tool" and (
            f"<tool_response>\n{message.content or ''}\n</tool_response>"
            not in conversation
        ):
            errors.append("a tool result is not wrapped in <tool_response>")
            break

    n_tokens = len(tokenizer.encode(served, add_special_tokens=False))
    return TemplateCheck(
        record_id=record.record_id,
        n_tokens=n_tokens,
        over_limit=n_tokens > max_tokens,
        errors=errors,
    )


def chat_template_check(
    records: Iterable[SFTRecord],
    tokenizer_name: str = DEFAULT_TOKENIZER,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    strict: bool = True,
    tokenizer: ChatTokenizer | None = None,
    template: TemplateMode = DEFAULT_TEMPLATE,
    chat_template: str | None = None,
) -> list[TemplateCheck]:
    """Render records with the policy tokenizer's chat template and verify.

    Asserts per record that assistant tool calls render as
    ``<tool_call>\\n{"name": ..., "arguments": ...}\\n</tool_call>``, tool
    results sit inside ``<tool_response>``, and the text LLaMA-Factory
    would train on is identical. Fills ``n_tokens`` and flags records over
    ``max_tokens``. With ``strict`` any error raises
    ``TemplateMismatchError`` (ids only, no contents); otherwise errors are
    returned on the ``TemplateCheck``s.
    """
    tok = tokenizer or load_tokenizer(tokenizer_name)
    checks = [
        check_record(
            record,
            tok,
            max_tokens=max_tokens,
            template=template,
            chat_template=chat_template,
        )
        for record in records
    ]
    failed = [check for check in checks if check.errors]
    if strict and failed:
        first = failed[0]
        raise TemplateMismatchError(
            f"{len(failed)}/{len(checks)} records fail the template check; "
            f"first: {first.record_id}: {first.errors}"
        )
    return checks


# -- CLI ----------------------------------------------------------------


def is_validation(question_id: str, fraction: float, *, seed: int = 0) -> bool:
    """Stable split by question, so no question has rows on both sides and a
    re-export after more generation moves nothing."""
    digest = hashlib.sha256(f"{seed}:{question_id}".encode()).digest()
    return int.from_bytes(digest[:8]) / 2**64 < fraction


def export_records(
    records: Sequence[SFTRecord],
    out_dir: Path,
    *,
    dataset_name: str = DEFAULT_DATASET_NAME,
    tokenizer_name: str = DEFAULT_TOKENIZER,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    template_check: bool = True,
    tokenizer: ChatTokenizer | None = None,
    template: TemplateMode = DEFAULT_TEMPLATE,
    chat_template: str | None = None,
) -> dict[str, int]:
    """Write ``<dataset_name>.jsonl`` + ``dataset_info.json`` into ``out_dir``.

    Records that fail conversion / the template check, or exceed
    ``max_tokens``, are left out. Also writes the kept records (with
    ``n_tokens`` filled) to ``<dataset_name>.records.jsonl``. Returns counts.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"total": len(records), "kept": 0, "invalid": 0, "over_max_tokens": 0}
    thinking = template == "qwen3"
    tok = tokenizer
    if template_check and tok is None:
        tok = load_tokenizer(tokenizer_name)

    data_file = f"{dataset_name}.jsonl"
    rows_path = out_dir / data_file
    records_path = out_dir / f"{dataset_name}.records.jsonl"
    with (
        rows_path.open("w", encoding="utf-8") as rows_out,
        records_path.open("w", encoding="utf-8") as records_out,
    ):
        for record in records:
            kept = record
            if tok is not None:
                check = check_record(
                    record,
                    tok,
                    max_tokens=max_tokens,
                    template=template,
                    chat_template=chat_template,
                )
                if check.errors:
                    counts["invalid"] += 1
                    logger.warning(
                        "skip %s: %s", record.record_id, "; ".join(check.errors)
                    )
                    continue
                if check.over_limit:
                    counts["over_max_tokens"] += 1
                    continue
                kept = record.model_copy(update={"n_tokens": check.n_tokens})
            try:
                row = to_sharegpt(kept, thinking=thinking)
            except ExportError as exc:
                counts["invalid"] += 1
                logger.warning("skip %s: %s", record.record_id, exc)
                continue
            rows_out.write(json.dumps(row, ensure_ascii=False) + "\n")
            records_out.write(kept.model_dump_json() + "\n")
            counts["kept"] += 1

    info_path = out_dir / "dataset_info.json"
    info: dict[str, object] = {}
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
    info[dataset_name] = dataset_info_entry(data_file)
    info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return counts


# -- splits + stats ---------------------------------------------------------

ROLES: tuple[Role, ...] = ("manager", "browser", "synthesizer")


def read_question_ids(path: Path) -> set[str]:
    """``question_id`` of every JSONL line (PromptItem / Question files)."""
    with path.open(encoding="utf-8") as handle:
        return {str(json.loads(line)["question_id"]) for line in handle if line.strip()}


def _stable_key(text: str, seed: int = 0) -> str:
    return hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()


def split_parts(
    records: Sequence[SFTRecord],
    *,
    dataset_name: str = DEFAULT_DATASET_NAME,
    val_fraction: float = 0.0,
    val_per_role_max: int | None = None,
    exclude_questions: frozenset[str] = frozenset(),
) -> dict[str, list[SFTRecord]]:
    """Dataset name -> records.

    ``exclude_questions`` (held-out eval questions) appear in no part. With
    ``val_fraction`` the validation questions go to ``<name>_val`` and, per
    role, to ``<name>_val_<role>`` (at most ``val_per_role_max`` records each,
    a stable sample) -- one eval loss per role in LLaMA-Factory
    (``eval_on_each_dataset``).

    The training part is in stable hash order of question (records of one
    question together): generation writes source by source, and
    LLaMA-Factory's ``max_samples`` takes the first N rows unshuffled, so a
    pilot on a prefix would otherwise see one source only. Hash order makes
    any prefix a random sample of whole questions; full training shuffles
    every epoch anyway.
    """
    kept = [r for r in records if r.question_id not in exclude_questions]
    held_out = {
        r.question_id
        for r in kept
        if val_fraction > 0 and is_validation(r.question_id, val_fraction)
    }
    train = sorted(
        (r for r in kept if r.question_id not in held_out),
        key=lambda r: (_stable_key(r.question_id, seed=1), r.record_id),
    )
    if val_fraction <= 0:
        return {dataset_name: train}
    val = [r for r in kept if r.question_id in held_out]
    parts = {dataset_name: train, dataset_name + VAL_SUFFIX: val}
    for role in ROLES:
        role_rows = sorted(
            (r for r in val if r.role == role), key=lambda r: _stable_key(r.record_id)
        )
        if val_per_role_max is not None:
            role_rows = role_rows[:val_per_role_max]
        if role_rows:
            parts[f"{dataset_name}{VAL_SUFFIX}_{role}"] = role_rows
    return parts


def _quantiles(values: Sequence[int]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)

    def q(fraction: float) -> float:
        return float(ordered[min(len(ordered) - 1, int(fraction * len(ordered)))])

    return {
        "mean": round(sum(ordered) / len(ordered), 1),
        "p50": q(0.5),
        "p90": q(0.9),
        "p99": q(0.99),
        "max": float(ordered[-1]),
    }


def _trained_chars(
    row: ShareGPTRow, *, template: TemplateMode = DEFAULT_TEMPLATE
) -> tuple[int, int]:
    """(assistant chars, all chars) of the rendered row: share of the text
    that gets loss (observations, prompts and the system block don't)."""
    segments = render_segments(row, template=template)
    trained = sum(len(text) for text, is_trained in segments if is_trained)
    return trained, sum(len(text) for text, _ in segments)


def dataset_stats(
    records: Sequence[SFTRecord],
    data_file: Path,
    *,
    template: TemplateMode = DEFAULT_TEMPLATE,
) -> dict[str, object]:
    """Composition and size of one exported part (numbers only, no text)."""
    thinking = template == "qwen3"
    by_role: Counter[str] = Counter(r.role for r in records)
    by_source: Counter[str] = Counter(r.source for r in records)
    by_kind: Counter[str] = Counter(
        str(r.metadata.get("kind", "unknown")) for r in records
    )
    tokens = [r.n_tokens for r in records if r.n_tokens is not None]
    tokens_by_role = {
        role: _quantiles([r.n_tokens for r in records if r.role == role and r.n_tokens])
        for role in ROLES
    }
    browser_calls = [
        sum(len(m.tool_calls or []) for m in r.messages)
        for r in records
        if r.role == "browser"
    ]
    trained = total = 0
    for record in records:
        try:
            got, size = _trained_chars(
                to_sharegpt(record, thinking=thinking), template=template
            )
        except ExportError:
            continue
        trained, total = trained + got, total + size
    digest = hashlib.sha256()
    if data_file.exists():
        with data_file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    return {
        "records": len(records),
        "questions": len({r.question_id for r in records}),
        "by_role": dict(by_role),
        "by_source": dict(by_source),
        "by_kind": dict(by_kind),
        "tokens": _quantiles(tokens),
        "tokens_total": sum(tokens),
        "tokens_by_role": tokens_by_role,
        "browser_tool_calls": _quantiles(browser_calls),
        "trained_char_share": round(trained / total, 4) if total else None,
        "sha256": digest.hexdigest(),
    }


EXCLUDE_ENV = "SFT_EXPORT_EXCLUDE_QUESTIONS"


def _env_paths(name: str) -> list[Path]:
    """Paths from a space-separated env var (a job override sets it)."""
    return [Path(p) for p in os.environ.get(name, "").split()]


def _file_entry(path: Path) -> dict[str, object]:
    return {
        "name": path.name,
        "bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument(
        "--template",
        choices=("qwen3_nothink", "qwen3"),
        default=None,
        help="LLaMA-Factory template (default: qwen3_nothink, or profile.lf_template)",
    )
    parser.add_argument(
        "--chat-template",
        type=Path,
        default=None,
        help="optional .jinja chat template file to pass to apply_chat_template",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="optional ModelProfile name/path filling tokenizer, template, max_tokens",
    )
    parser.add_argument(
        "--skip-template-check",
        action="store_true",
        help="no tokenizer: skips the render check AND the --max-tokens filter",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.0,
        help="share of questions written to <dataset-name>_val instead",
    )
    parser.add_argument(
        "--val-per-role-max",
        type=int,
        default=300,
        help="cap of each <dataset-name>_val_<role> set (per-role eval loss)",
    )
    parser.add_argument(
        "--exclude-questions",
        type=Path,
        nargs="*",
        default=_env_paths(EXCLUDE_ENV),
        help="JSONL files whose question_ids (eval sets) are left out entirely "
        f"(default: the paths in ${EXCLUDE_ENV}, space-separated)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    tokenizer_name = args.tokenizer
    template: TemplateMode | None = args.template
    max_tokens = args.max_tokens
    chat_template_path = args.chat_template
    if args.profile:
        from mas_deepr_eden.profiles import PROFILES_DIR, load_profile

        prof = load_profile(args.profile)
        tokenizer_name = tokenizer_name or prof.effective_tokenizer
        template = template or prof.lf_template
        max_tokens = max_tokens if max_tokens is not None else prof.cutoff_len
        if chat_template_path is None and prof.chat_template:
            candidate = PROFILES_DIR.parents[1] / prof.chat_template
            if candidate.is_file():
                chat_template_path = candidate
    tokenizer_name = tokenizer_name or DEFAULT_TOKENIZER
    template = template or DEFAULT_TEMPLATE
    max_tokens = max_tokens if max_tokens is not None else DEFAULT_MAX_TOKENS
    chat_template_str = (
        chat_template_path.read_text(encoding="utf-8")
        if chat_template_path is not None
        else None
    )
    if args.exclude_questions:
        logger.info(
            "excluding questions of %s",
            " ".join(str(p) for p in args.exclude_questions),
        )
    # Written last: its presence means this export finished (data_ready.py).
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "dataset_stats.json").unlink(missing_ok=True)

    records: list[SFTRecord] = []
    for path in args.records:
        with path.open(encoding="utf-8") as handle:
            records.extend(
                SFTRecord.model_validate_json(line) for line in handle if line.strip()
            )
    excluded: set[str] = set()
    for path in args.exclude_questions:
        excluded |= read_question_ids(path)
    parts = split_parts(
        records,
        dataset_name=args.dataset_name,
        val_fraction=args.val_fraction,
        val_per_role_max=args.val_per_role_max,
        exclude_questions=frozenset(excluded),
    )
    stats: dict[str, object] = {
        "dataset_name": args.dataset_name,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "template": template,
        "tokenizer": tokenizer_name,
        # Provenance (data_ready.py: was this export made from these records,
        # with the eval questions left out?)
        "inputs": [_file_entry(p) for p in args.records],
        "exclude_files": [
            {**_file_entry(p), "questions": len(read_question_ids(p))}
            for p in args.exclude_questions
        ],
        "excluded_questions": len(excluded),
        "excluded_records": sum(1 for r in records if r.question_id in excluded),
        "max_tokens": max_tokens,
        "val_fraction": args.val_fraction,
        "val_per_role_max": args.val_per_role_max,
    }
    for name, part in parts.items():
        counts = export_records(
            part,
            args.out_dir,
            dataset_name=name,
            tokenizer_name=tokenizer_name,
            max_tokens=max_tokens,
            template_check=not args.skip_template_check,
            template=template,
            chat_template=chat_template_str,
        )
        logger.info("exported %s %s -> %s", name, json.dumps(counts), args.out_dir)
        kept_path = args.out_dir / f"{name}.records.jsonl"
        with kept_path.open(encoding="utf-8") as handle:
            kept = [
                SFTRecord.model_validate_json(line) for line in handle if line.strip()
            ]
        stats[name] = {
            "export": counts,
            **dataset_stats(kept, args.out_dir / f"{name}.jsonl", template=template),
        }
    (args.out_dir / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
