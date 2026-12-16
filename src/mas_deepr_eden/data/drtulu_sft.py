"""DR-Tulu SFT traces: loader, question/kind extraction, trace parser.

``rl-research/dr-tulu-sft-data`` (13,062 rows, one ``train.jsonl``), measured
on the real data, not assumed:

- Columns: ``id, source_id, question, source, type, num_tool_calls,
  tokenized_length, conversations``. ``conversations`` is always exactly
  three ``{"role", "content"}`` turns: system, user, assistant (the
  sharegpt ``from``/``value`` spelling is accepted too, but never occurs).
- The whole trajectory is ONE assistant string: ``<think>`` /
  ``<call_tool name=... k="v">query</call_tool>`` / ``<tool_output>`` (with
  ``<snippet id=...>`` children) / ``<answer>``. Tool outputs live inline in
  that same assistant turn -- there are no separate tool turns.
- The user turn is ``question + "\\n\\nFor the given question, ..."`` (a
  per-type instruction suffix); ``question`` is also its own column.
- ``type``: long_form 6,525 (openscholar 5,704 + searcharena 821),
  exact_answer 3,811 (webwalkerqa/popqa/browsecomp-style/taskcraft),
  short_form 2,726 (searcharena).
- Tool calls: 47,154 parsed, mean 3.61 / median 3 / max 63 per row
  (snippet_search 22,058, google_search 21,034, browse_webpage 4,040,
  search_papers_by_relevance 14, unnamed 8). browsecomp_32b rows (276) nest
  calls+outputs inside one big ``<think>`` -- the parser handles that.
- Malformed cases the parser tolerates: 972 calls with no
  ``<tool_output>``, 1,720 calls with no snippet (empty or ``Search
  Failure``), 61 rows with two ``<answer>`` blocks (last wins), 13 unclosed
  ``<call_tool>``, 7 rows with a bare ``\\boxed{}`` outside ``<answer>``,
  unquoted snippet ids (``<snippet id=2cdb2363-0>``), ``<cite ids=...>``.

Kind rule (``classify_kind``): ``type == "exact_answer"`` -> ``short_form``,
everything else -> ``long_form``. DR-Tulu's own ``short_form`` (SearchArena)
is a cited paragraph (median 3.5k chars, 0.8% boxed) with no verifiable
string answer, so it is graded like long-form here. Without a ``type``
column the rule falls back to the user-turn hint (``\\boxed{exact answer}``)
and then to ``\\boxed`` presence + answer length. Measured distribution:
short_form 3,811 (29.2%), long_form 9,251 (70.8%); 99.2% of short_form
rows carry a ``\\boxed{}`` answer.
"""

import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from typing import Annotated, Literal, cast

from pydantic import BaseModel, Field

from mas_deepr_eden.sft.schema import AnswerKind

DRTULU_SFT_REPO_ID = "rl-research/dr-tulu-sft-data"
DRTULU_SOURCE = "dr_tulu_sft"

Row = Mapping[str, object]

_USER_SUFFIX_MARKER = "For the given question,"
_SHORT_ANSWER_MAX_CHARS = 600
_TOOL_ALIASES = {"search": "google_search", "browse": "browse_webpage"}

_OPEN_RE = re.compile(r"<(call_tool|tool_output|answer)\b([^>]*)>")
_THINK_TAG_RE = re.compile(r"</?think>")
_ATTR_RE = re.compile(r"""([\w-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""")
_SNIPPET_RE = re.compile(
    r"<snippet\b([^>]*)>(.*?)(?:</snippet>|(?=<snippet\b)|\Z)", re.DOTALL
)
_SNIPPET_ID_RE = re.compile(r"""\bid\s*=\s*["']?([^"'\s>]+)""")
_CITE_RE = re.compile(
    r"""<cite\s+ids?\s*=\s*["']?([^"'>]*)["']?\s*>(.*?)</cite>""", re.DOTALL
)
_CITE_TAG_RE = re.compile(r"</?cite\b[^>]*>")
_TEXT_LABEL_RE = re.compile(r"^(?:Text|Snippet):\s*")


class Snippet(BaseModel):
    """One ``<snippet>`` of a tool output."""

    id: str
    title: str = ""
    url: str = ""
    text: str = ""


class ThinkStep(BaseModel):
    kind: Literal["think"] = "think"
    text: str


class ToolStep(BaseModel):
    """One ``<call_tool>`` plus the ``<tool_output>`` that follows it.

    ``raw_output`` is ``None`` when the trace has no output for the call,
    and the non-snippet text (e.g. ``Search Failure``) when it has one.
    """

    kind: Literal["tool"] = "tool"
    tool: str
    params: dict[str, str] = Field(default_factory=dict)
    query: str
    output_snippets: list[Snippet] = Field(default_factory=list)
    raw_output: str | None = None


Step = Annotated[ThinkStep | ToolStep, Field(discriminator="kind")]


class Citation(BaseModel):
    """One ``<cite id="a,b">claim</cite>`` span of the answer."""

    snippet_ids: list[str]
    text: str


class DrTuluTrace(BaseModel):
    """A parsed DR-Tulu trajectory."""

    question: str
    steps: list[Step] = Field(default_factory=list)
    answer_text: str = ""
    citations: list[Citation] = Field(default_factory=list)
    boxed_answer: str | None = None
    kind: AnswerKind = "long_form"
    question_id: str = ""
    row_index: int | None = None
    drtulu_source: str = ""
    drtulu_type: str = ""

    @property
    def tool_steps(self) -> list[ToolStep]:
        return [s for s in self.steps if isinstance(s, ToolStep)]

    @property
    def answer_plain(self) -> str:
        """Answer with ``<cite>`` tags removed (their text kept)."""
        return _CITE_TAG_RE.sub("", self.answer_text).strip()


def _field(row: Row, key: str) -> str:
    value = row.get(key)
    return value if isinstance(value, str) else ""


def _turns(row: Row) -> list[tuple[str, str]]:
    """``(role, content)`` pairs; accepts role/content and from/value."""
    raw = row.get("conversations") or row.get("messages") or []
    turns: list[tuple[str, str]] = []
    if not isinstance(raw, Sequence) or isinstance(raw, str):
        return turns
    for turn in raw:
        if not isinstance(turn, Mapping):
            continue
        role = turn.get("role") or turn.get("from") or ""
        content = turn.get("content") or turn.get("value") or ""
        if isinstance(role, str) and isinstance(content, str):
            role = {"human": "user", "gpt": "assistant"}.get(role, role)
            turns.append((role, content))
    return turns


def _turn(row: Row, role: str) -> str:
    return next((c for r, c in _turns(row) if r == role), "")


def assistant_text(row: Row) -> str:
    """The single assistant turn holding the whole trajectory."""
    return _turn(row, "assistant")


def extract_question(row: Row) -> str:
    """The bare user question, without DR-Tulu's instruction suffix."""
    question = _field(row, "question").strip()
    if question:
        return question
    user = _turn(row, "user")
    cut = user.rfind(_USER_SUFFIX_MARKER)
    return (user[:cut] if cut > 0 else user).strip()


def extract_boxed(text: str) -> str | None:
    """Content of the last ``\\boxed{...}`` (brace-balanced), if any."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth = 0
    begin = start + len("\\boxed{")
    for i in range(begin, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return text[begin:i].strip() or None
            depth -= 1
    return None


def clean_gold(answer: str) -> str:
    r"""A boxed answer without ``<cite>`` tags and LaTeX escapes.

    ``<cite ..>ITV</cite>`` -> ``ITV``, ``17\ March\ 1861`` ->
    ``17 March 1861``. Cited spans after an uncited answer are evidence quotes
    (``Hugh Stewart <cite ..>IMDb lists ..</cite>``), so they are dropped.
    """
    # a few rows open the tag with a backslash: ``\cite id="..">``
    text = re.sub(r"\\cite\b", "<cite", answer)
    head = text.partition("<cite")[0].strip()
    text = head or _CITE_TAG_RE.sub("", text)
    text = re.sub(r"\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}", r"\1", text)
    text = text.replace("{,}", ",")
    text = re.sub(r"\\[ ,;:!]", " ", text)
    text = re.sub(r"\\([%$&#_])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def classify_kind(row: Row) -> AnswerKind:
    """short_form vs long_form -- see the module docstring for the rule."""
    row_type = _field(row, "type")
    if row_type:
        return "short_form" if row_type == "exact_answer" else "long_form"
    user = _turn(row, "user")
    cut = user.rfind(_USER_SUFFIX_MARKER)
    if cut >= 0:
        return "short_form" if "\\boxed{" in user[cut:] else "long_form"
    trace = parse_trace(row)
    is_short = (
        trace.boxed_answer is not None
        and len(trace.answer_plain) <= _SHORT_ANSWER_MAX_CHARS
    )
    return "short_form" if is_short else "long_form"


def drtulu_question_id(row: Row, row_index: int | None = None) -> str:
    """Stable id shared by the prompt pool and the rewrite records."""
    row_id = _field(row, "id")
    if row_id:
        return f"{DRTULU_SOURCE}-{row_id[:16]}"
    return f"{DRTULU_SOURCE}-row{row_index if row_index is not None else 0}"


def _parse_attrs(raw: str) -> dict[str, str]:
    return {
        m.group(1): next(g for g in m.groups()[1:] if g is not None)
        for m in _ATTR_RE.finditer(raw)
    }


def parse_snippets(output: str) -> list[Snippet]:
    """Parse ``<snippet id=..>Title: ..\\nURL: ..\\nText: ..</snippet>`` blocks.

    ``URL:`` is absent for snippet_search results; the text label is
    ``Text:``, ``Snippet:`` or missing entirely.
    """
    snippets: list[Snippet] = []
    for i, m in enumerate(_SNIPPET_RE.finditer(output)):
        id_match = _SNIPPET_ID_RE.search(m.group(1))
        lines = m.group(2).strip().split("\n")
        title = url = ""
        if lines and lines[0].startswith("Title:"):
            title = lines.pop(0)[len("Title:") :].strip()
        if lines and lines[0].startswith("URL:"):
            url = lines.pop(0)[len("URL:") :].strip()
        text = _TEXT_LABEL_RE.sub("", "\n".join(lines).strip(), count=1).strip()
        snippets.append(
            Snippet(
                id=id_match.group(1) if id_match else f"snippet-{i}",
                title=title,
                url=url,
                text=text,
            )
        )
    return snippets


def _block_end(text: str, tag: str, start: int) -> tuple[int, int]:
    """``(content_end, resume_at)`` for a block opened just before ``start``.

    Trusts ``</tag>`` unless the same tag re-opens first (an unclosed
    block); an unclosed block ends at the next opening tag, or at EOF.
    """
    close = text.find(f"</{tag}>", start)
    reopen = re.compile(rf"<{tag}\b").search(text, start)
    if close >= 0 and (reopen is None or close < reopen.start()):
        return close, close + len(tag) + 3
    nxt = _OPEN_RE.search(text, start)
    end = nxt.start() if nxt else len(text)
    return end, end


def parse_citations(answer: str) -> list[Citation]:
    return [
        Citation(
            snippet_ids=[s.strip() for s in m.group(1).split(",") if s.strip()],
            text=m.group(2).strip(),
        )
        for m in _CITE_RE.finditer(answer)
    ]


def parse_trace(row: Row, *, row_index: int | None = None) -> DrTuluTrace:
    """Parse one row's assistant string into steps + answer; never raises.

    Only ``call_tool`` / ``tool_output`` / ``answer`` are structural; all
    text between them is reasoning (``<think>`` tags stripped), which also
    covers the ``browsecomp_32b`` rows whose calls and outputs sit inside
    one big ``<think>``. A ``<tool_output>`` attaches to the call right
    before it (thinking in between is allowed); calls without one keep
    ``raw_output=None``, orphan outputs are dropped. With several
    ``<answer>`` blocks the last wins; a bare ``\\boxed{}`` in the trailing
    text is used when no ``<answer>`` exists.
    """
    text = assistant_text(row)
    steps: list[ThinkStep | ToolStep] = []
    answer: str | None = None
    pending: ToolStep | None = None  # last call still waiting for its output

    def add_think(raw: str) -> None:
        cleaned = _THINK_TAG_RE.sub("", raw).strip()
        if cleaned:
            steps.append(ThinkStep(text=cleaned))

    pos = 0
    while True:
        m = _OPEN_RE.search(text, pos)
        if m is None:
            add_think(text[pos:])
            break
        add_think(text[pos : m.start()])
        tag = m.group(1)
        end, pos = _block_end(text, tag, m.end())
        body = text[m.end() : end]
        if tag == "call_tool":
            attrs = _parse_attrs(m.group(2))
            name = attrs.pop("name", "")
            pending = ToolStep(
                tool=_TOOL_ALIASES.get(name, name), params=attrs, query=body.strip()
            )
            steps.append(pending)
        elif tag == "tool_output":
            if pending is not None:
                pending.output_snippets = parse_snippets(body)
                pending.raw_output = _SNIPPET_RE.sub("", body).strip()
                pending = None
        else:
            answer = body.strip()

    if answer is None:
        last = steps[-1] if steps else None
        boxed_tail = isinstance(last, ThinkStep) and "\\boxed{" in last.text
        answer = last.text if isinstance(last, ThinkStep) and boxed_tail else ""
    return DrTuluTrace(
        question=extract_question(row),
        steps=steps,
        answer_text=answer,
        citations=parse_citations(answer),
        boxed_answer=extract_boxed(answer),
        kind="short_form" if _field(row, "type") == "exact_answer" else "long_form",
        question_id=drtulu_question_id(row, row_index),
        row_index=row_index,
        drtulu_source=_field(row, "source"),
        drtulu_type=_field(row, "type"),
    )


def iter_drtulu_rows(*, limit: int | None = None) -> Iterator[Row]:
    """Yield raw rows of ``rl-research/dr-tulu-sft-data`` (HF cache)."""
    from datasets import load_dataset

    dataset = load_dataset(DRTULU_SFT_REPO_ID, split="train")
    for i, row in enumerate(dataset):
        if limit is not None and i >= limit:
            return
        yield cast(Row, row)


def load_drtulu_rows(*, limit: int | None = None) -> list[Row]:
    return list(iter_drtulu_rows(limit=limit))


class DatasetStats(BaseModel):
    """Measured facts about a set of rows (see ``__main__``)."""

    n_rows: int = 0
    kinds: dict[str, int] = Field(default_factory=dict)
    types: dict[str, int] = Field(default_factory=dict)
    sources: dict[str, int] = Field(default_factory=dict)
    tools: dict[str, int] = Field(default_factory=dict)
    n_tool_calls: int = 0
    n_calls_without_output: int = 0
    n_calls_without_snippets: int = 0
    n_without_answer: int = 0
    n_short_form_boxed: int = 0

    @property
    def avg_tool_calls(self) -> float:
        return self.n_tool_calls / self.n_rows if self.n_rows else 0.0


def dataset_stats(rows: Sequence[Row]) -> DatasetStats:
    """Run the parser over ``rows`` and count what it found."""
    kinds: Counter[str] = Counter()
    types: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    tools: Counter[str] = Counter()
    stats = DatasetStats(n_rows=len(rows))
    for i, row in enumerate(rows):
        trace = parse_trace(row, row_index=i)
        kind = classify_kind(row)
        kinds[kind] += 1
        types[trace.drtulu_type] += 1
        sources[trace.drtulu_source] += 1
        for step in trace.tool_steps:
            tools[step.tool] += 1
            stats.n_tool_calls += 1
            stats.n_calls_without_output += step.raw_output is None
            stats.n_calls_without_snippets += not step.output_snippets
        stats.n_without_answer += not trace.answer_text
        stats.n_short_form_boxed += (
            kind == "short_form" and trace.boxed_answer is not None
        )
    stats.kinds, stats.types = dict(kinds), dict(types)
    stats.sources, stats.tools = dict(sources), dict(tools)
    return stats


if __name__ == "__main__":
    _stats = dataset_stats(load_drtulu_rows())
    print(_stats.model_dump_json(indent=2))
    print(f"avg_tool_calls={_stats.avg_tool_calls:.2f}")
