"""Recorded ``Exchange``s -> one ``SFTRecord`` per role conversation.

A role call (``agent.run``) shows up on the wire as a chain of requests,
each one's messages = previous request + previous response + tool results.
We rebuild those chains by prefix matching, so interleaved parallel Browser
calls of one question separate cleanly without any id from mas-deepr.

The SFT sample is the chain's last request plus its final response -- the
messages are exactly what was sent on the wire (MAF echoes assistant turns
verbatim and never echoes ``reasoning_content``; ``schema.ChatMessage``
drops reasoning from responses too, so records are non-thinking).

Dropped conversations (counted in ``AssembleStats.dropped``):
    length        any turn's finish_reason == "length" (a cut-off turn, e.g.
                  unfinished <think>, would otherwise be trained on if a later
                  request continued after it)
    unfinished    last response is still a tool call (run died mid-way)
    empty_final   final assistant content is empty (reasoning-only reply)
    malformed     chain does not start with system + user
    unknown_role  system prompt matches no mas-deepr role
    role_filtered role not in the requested ``roles``
"""

import argparse
import json
import logging
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import get_args

from mas_deepr.agents.tool_call_guard import (  # type: ignore[import-untyped, unused-ignore]
    NO_TOOLS_LEFT_INSTRUCTION,
)
from mas_deepr.prompts.registry import (  # type: ignore[import-untyped, unused-ignore]
    load_prompt,
)
from pydantic import BaseModel, Field

from mas_deepr_eden.sft.schema import (
    AnswerKind,
    ChatMessage,
    Exchange,
    Origin,
    PromptItem,
    Role,
    SFTRecord,
    ToolCall,
    ToolSpec,
)

logger = logging.getLogger(__name__)

DEFAULT_ROLES: tuple[Role, ...] = ("manager", "browser", "synthesizer")
_ALL_ROLES: tuple[Role, ...] = get_args(Role)

# Fallbacks when the system prompt was edited (e.g. a data-gen variant).
_ROLE_MARKERS: tuple[tuple[Role, str], ...] = (
    ("manager", "manager agent"),
    ("browser", "browser/retrieval agent"),
    ("synthesizer", "synthesizer/reasoner agent"),
    ("compressor", "you compress one research pass"),
)
_SYNTHESIZER_TOOLS = frozenset({"run_python"})


class AssembleStats(BaseModel):
    """Counts only -- safe to log."""

    exchanges: int = 0
    untagged_exchanges: int = 0  # question_id is None (judge calls etc.)
    conversations: int = 0
    kept: int = 0
    kept_by_role: dict[str, int] = Field(default_factory=dict)
    dropped: dict[str, int] = Field(default_factory=dict)

    def merge(self, other: "AssembleStats") -> None:
        self.exchanges += other.exchanges
        self.untagged_exchanges += other.untagged_exchanges
        self.conversations += other.conversations
        self.kept += other.kept
        for mine, theirs in (
            (self.kept_by_role, other.kept_by_role),
            (self.dropped, other.dropped),
        ):
            for key, count in theirs.items():
                mine[key] = mine.get(key, 0) + count


@dataclass
class Conversation:
    """One reconstructed request chain (a single ``agent.run``)."""

    exchanges: list[Exchange] = field(default_factory=list)
    orphan: bool = False  # starts mid-chain: its predecessor was not recorded

    @property
    def last(self) -> Exchange:
        return self.exchanges[-1]

    def messages(self) -> list[ChatMessage]:
        """Full message list, re-hydrating ``reasoning_content`` from earlier
        exchanges in the chain if the client did not echo it back on the wire."""
        msgs = [*self.last.request_messages, self.last.response]
        for exchange in self.exchanges[:-1]:
            rc = exchange.response.reasoning_content
            if not rc:
                continue
            idx = len(exchange.request_messages)
            if (
                idx < len(msgs)
                and msgs[idx].reasoning_content is None
                and _message_key(msgs[idx]) == _message_key(exchange.response)
            ):
                msgs[idx] = msgs[idx].model_copy(update={"reasoning_content": rc})
        return msgs


# -- chaining -----------------------------------------------------------


def _args_key(arguments: str) -> str:
    try:
        return json.dumps(json.loads(arguments), sort_keys=True)
    except json.JSONDecodeError:
        return arguments


def _message_key(message: ChatMessage) -> tuple[str, str, tuple[tuple[str, str], ...]]:
    """Comparison key tolerant of ``None`` vs ``""`` and JSON re-serialization."""
    calls = tuple(
        (call.function.name, _args_key(call.function.arguments))
        for call in message.tool_calls or []
    )
    return (message.role, message.content or "", calls)


def _extends(conversation: Conversation, exchange: Exchange) -> bool:
    previous = conversation.messages()
    request = exchange.request_messages
    if len(request) <= len(previous):
        return False
    return all(
        _message_key(a) == _message_key(b)
        for a, b in zip(previous, request, strict=False)
    )


def group_conversations(exchanges: Iterable[Exchange]) -> list[Conversation]:
    """Chain one question's exchanges into conversations, in first-call order.

    A request without any assistant turn is a fresh start. Anything else
    extends the first conversation whose (last request + response) is a
    prefix of it; if none is, it starts an ``orphan`` conversation.
    """
    conversations: list[Conversation] = []
    for exchange in sorted(exchanges, key=lambda e: e.seq):
        has_history = any(m.role == "assistant" for m in exchange.request_messages)
        target: Conversation | None = None
        if has_history:
            target = next(
                (c for c in conversations if _extends(c, exchange)),
                None,
            )
        if target is None:
            conversations.append(Conversation([exchange], orphan=has_history))
        else:
            target.exchanges.append(exchange)
    return conversations


# -- role identification ------------------------------------------------


def _squash(text: str) -> str:
    return " ".join(text.split())


@lru_cache(maxsize=1)
def _registry_prompts() -> tuple[tuple[Role, str, str], ...]:
    """(role, variant, whitespace-squashed instructions), longest first."""
    entries: dict[tuple[Role, str, str], None] = {}
    for role in _ALL_ROLES:
        modes: tuple[AnswerKind, ...] = (
            ("short_form", "long_form") if role == "synthesizer" else ("short_form",)
        )
        for prefer_compiled in (False, True):
            for answer_mode in modes:
                try:
                    template = load_prompt(
                        role,
                        prefer_compiled=prefer_compiled,
                        answer_mode=answer_mode,
                    )
                except FileNotFoundError:
                    continue
                entries[(role, template.source, _squash(template.instructions))] = None
    return tuple(sorted(entries, key=lambda item: len(item[2]), reverse=True))


def identify_role(
    system: str, tool_names: Sequence[str] = ()
) -> tuple[Role, str] | None:
    """Return ``(role, how)`` for a system prompt, or ``None`` if unknown.

    ``how`` is the registry variant (``hand_written`` / ``dspy_compiled``)
    on an exact or substring match, else ``heuristic``.
    """
    squashed = _squash(system)
    prompts = _registry_prompts()
    for role, variant, text in prompts:
        if squashed == text:
            return role, variant
    for role, variant, text in prompts:  # longest first
        if text and text in squashed:
            return role, variant
    lowered = squashed.lower()
    for role, marker in _ROLE_MARKERS:
        if marker in lowered:
            return role, "heuristic"
    names = set(tool_names)
    if names & _SYNTHESIZER_TOOLS:
        return "synthesizer", "heuristic"
    if names:
        return "browser", "heuristic"  # only the Browser carries search tools
    return None


# -- assembly -----------------------------------------------------------


def _tool_names(tools: Iterable[ToolSpec]) -> set[str]:
    return {str(t.function.get("name", "")) for t in tools}


def _union_tools(exchanges: Iterable[Exchange]) -> list[ToolSpec]:
    """Tools offered anywhere in ``exchanges``, first occurrence wins."""
    seen: dict[str, ToolSpec] = {}
    for exchange in exchanges:
        for tool in exchange.tools:
            seen.setdefault(str(tool.function.get("name", "")), tool)
    return list(seen.values())


def conversation_tools(
    conversation: Conversation, question_exchanges: Sequence[Exchange]
) -> list[ToolSpec]:
    """The tools the role was given during this conversation.

    mas-deepr's tool-call guard sends the budget-exhausted final call with
    no tools, so the last exchange alone would say "no tools". Use the
    union over the chain; for an orphan chain with none, fall back to the
    question's other calls with the same system prompt (same role).
    """
    tools = _union_tools(conversation.exchanges)
    if tools:
        return tools
    system = conversation.exchanges[0].request_messages[0].content
    same_role = [
        e
        for e in question_exchanges
        if e.request_messages and e.request_messages[0].content == system
    ]
    return _union_tools(same_role)


def fold_forced_final(messages: list[ChatMessage]) -> tuple[list[ChatMessage], bool]:
    """Put the guard's "no tool calls left" nudge where the runtime puts it.

    Current mas-deepr (guard keeps tools on the budget-exhausted final call)
    appends the nudge to the last tool result: already the training shape,
    only flagged. Older runs (and the guard's leak fallback) sent it as a
    separate user turn after the tool results; that turn is folded into the
    last tool result, so records keep observation -> assistant alternation
    and match what the student sees at inference. Flag: ``forced_final``.
    """
    nudge = NO_TOOLS_LEFT_INSTRUCTION.strip()
    if (
        len(messages) >= 3
        and messages[-2].role == "user"
        and messages[-3].role == "tool"
        and (messages[-2].content or "").strip() == nudge
    ):
        tool = messages[-3]
        folded = tool.model_copy(
            update={"content": f"{tool.content or ''}\n\n{NO_TOOLS_LEFT_INSTRUCTION}"}
        )
        return [*messages[:-3], folded, messages[-1]], True
    if (
        len(messages) >= 2
        and messages[-2].role == "tool"
        and (messages[-2].content or "").rstrip().endswith(nudge)
    ):
        return messages, True
    return messages, False


def _valid_call(call: ToolCall, offered: set[str]) -> bool:
    if call.function.name not in offered:
        return False
    try:
        arguments = json.loads(call.function.arguments or "{}")
    except json.JSONDecodeError:
        return False
    return isinstance(arguments, dict)


def drop_invalid_tool_calls(
    messages: list[ChatMessage], offered: set[str]
) -> tuple[list[ChatMessage], int]:
    """Remove calls to tools that were not offered (or with non-object JSON
    arguments) together with their tool results.

    The teacher (gpt-oss) invents names from its built-in browser tool
    (``web_search``, ``find``, ``search``); MAF answers each with a
    "Requested function ... not found" result, which carries no evidence.
    An assistant turn left without calls is dropped whole (its text was the
    preamble to the removed calls). Returns (messages, removed call count).
    With no offered tools known, nothing is removed (cannot judge).
    """
    if not offered:
        return messages, 0
    removed_ids: set[str] = set()
    out: list[ChatMessage] = []
    for message in messages:
        if message.role == "assistant" and message.tool_calls:
            keep = [c for c in message.tool_calls if _valid_call(c, offered)]
            removed_ids.update(c.id for c in message.tool_calls if c not in keep)
            if not keep:
                continue
            if len(keep) != len(message.tool_calls):
                message = message.model_copy(update={"tool_calls": keep})
        elif message.role == "tool" and message.tool_call_id in removed_ids:
            continue
        out.append(message)
    return out, len(removed_ids)


def _drop_reason(conversation: Conversation) -> str | None:
    messages = conversation.last.request_messages
    if len(messages) < 2 or messages[0].role != "system" or messages[1].role != "user":
        return "malformed"
    last = conversation.last
    if any(e.finish_reason == "length" for e in conversation.exchanges):
        return "length"
    if last.response.tool_calls:
        return "unfinished"
    if not (last.response.content or "").strip():
        return "empty_final"
    return None


def assemble_question(
    exchanges: Sequence[Exchange],
    *,
    question_id: str,
    source: str,
    origin: Origin = "regen",
    roles: Sequence[Role] = DEFAULT_ROLES,
) -> tuple[list[SFTRecord], AssembleStats]:
    """Build the SFT records for one question's exchanges.

    ``record_id`` is ``{question_id}:{role}:{i}`` with ``i`` counting that
    role's kept conversations in call order.
    """
    conversations = group_conversations(exchanges)
    stats = AssembleStats(exchanges=len(exchanges), conversations=len(conversations))
    dropped: Counter[str] = Counter()
    per_role: Counter[str] = Counter()
    records: list[SFTRecord] = []
    for conversation in conversations:
        reason = _drop_reason(conversation)
        if reason is not None:
            dropped[reason] += 1
            continue
        last = conversation.last
        tools = conversation_tools(conversation, exchanges)
        offered = _tool_names(tools)
        identified = identify_role(
            last.request_messages[0].content or "", sorted(offered)
        )
        if identified is None:
            dropped["unknown_role"] += 1
            continue
        role, matched_by = identified
        if role not in roles:
            dropped["role_filtered"] += 1
            continue
        messages, forced_final = fold_forced_final(conversation.messages())
        messages, removed_calls = drop_invalid_tool_calls(messages, offered)
        meta: dict[str, object] = {
            "n_calls": len(conversation.exchanges),
            "n_tool_calls": sum(len(m.tool_calls or []) for m in messages),
            "first_seq": conversation.exchanges[0].seq,
            "finish_reason": last.finish_reason,
            "prompt_tokens": last.prompt_tokens,
            "completion_tokens": sum(
                e.completion_tokens for e in conversation.exchanges
            ),
            "latency_s": round(sum(e.latency_s for e in conversation.exchanges), 3),
            "role_matched_by": matched_by,
            "orphan": conversation.orphan,
            "forced_final": forced_final,
            "removed_invalid_calls": removed_calls,
        }
        reasoning_chars = sum(
            len(m.reasoning_content) for m in messages if m.reasoning_content
        )
        if reasoning_chars:
            meta["has_reasoning"] = True
            meta["reasoning_chars"] = reasoning_chars
        records.append(
            SFTRecord(
                record_id=f"{question_id}:{role}:{per_role[role]}",
                question_id=question_id,
                source=source,
                role=role,
                origin=origin,
                messages=messages,
                tools=tools,
                teacher_model=last.model,
                metadata=meta,
            )
        )
        per_role[role] += 1
    stats.kept = len(records)
    stats.kept_by_role = dict(per_role)
    stats.dropped = dict(dropped)
    return records, stats


def assemble_exchanges(
    exchanges: Iterable[Exchange],
    *,
    sources: Mapping[str, str] | None = None,
    default_source: str = "unknown",
    origin: Origin = "regen",
    roles: Sequence[Role] = DEFAULT_ROLES,
) -> tuple[list[SFTRecord], AssembleStats]:
    """Assemble a mixed stream of exchanges, grouped by ``question_id``.

    ``sources`` maps question_id -> ``SFTRecord.source``. Exchanges without
    a question_id (calls made outside ``run_pipeline``) are skipped.
    """
    by_question: defaultdict[str, list[Exchange]] = defaultdict(list)
    total = AssembleStats()
    for exchange in exchanges:
        if exchange.question_id is None:
            total.exchanges += 1
            total.untagged_exchanges += 1
            continue
        by_question[exchange.question_id].append(exchange)
    records: list[SFTRecord] = []
    for question_id, group in by_question.items():
        question_records, stats = assemble_question(
            group,
            question_id=question_id,
            source=(sources or {}).get(question_id, default_source),
            origin=origin,
            roles=roles,
        )
        records.extend(question_records)
        total.merge(stats)
    return records, total


# -- JSONL io + CLI -----------------------------------------------------


def read_jsonl[T: BaseModel](path: Path | str, model: type[T]) -> Iterator[T]:
    """Yield one validated ``model`` per non-empty line."""
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield model.model_validate_json(line)


def write_jsonl(path: Path | str, items: Iterable[BaseModel]) -> int:
    """Write models one per line; returns the count."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(item.model_dump_json() + "\n")
            count += 1
    return count


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--exchanges", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True, help="records JSONL")
    parser.add_argument(
        "--prompts", type=Path, help="PromptItem JSONL (question_id -> source)"
    )
    parser.add_argument("--default-source", default="unknown")
    parser.add_argument("--include-compressor", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    sources: dict[str, str] = {}
    if args.prompts is not None:
        sources = {
            p.question_id: p.source for p in read_jsonl(args.prompts, PromptItem)
        }
    roles: tuple[Role, ...] = (
        (*DEFAULT_ROLES, "compressor") if args.include_compressor else DEFAULT_ROLES
    )
    exchanges = [e for path in args.exchanges for e in read_jsonl(path, Exchange)]
    records, stats = assemble_exchanges(
        exchanges, sources=sources, default_source=args.default_source, roles=roles
    )
    write_jsonl(args.out, records)
    logger.info("assembled %s", stats.model_dump_json())


if __name__ == "__main__":
    main()
