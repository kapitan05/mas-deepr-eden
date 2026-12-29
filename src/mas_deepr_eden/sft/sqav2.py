"""SQAv2 (AstaBench ScholarQA-CS2, test split) for the final benchmarks.

Set: allenai/asta-bench ``tasks/sqa/rubrics_v2_recomputed.json`` at revision
``a600dc7`` (gated; 100 questions with rubrics; all of them, in file order, as
DR-Tulu ``load_sqav2_data``). The rubric file is never copied into git (dataset
terms: no redistribution, no training on the test set).

Prompt: the question + DR-Tulu's SQAv2 instruction sentence (its loader's
``additional_instructions``). DR-Tulu's model-side ``long_form`` instruction
asks for its own ``<cite id=...>`` format; our agent keeps its URL citations.

Scoring: AstaBench's own scorer (``astabench==0.3.1``, DR-Tulu's pin; scorer
code identical to the current release) via ``tools/eval/sqav2_score.py`` with
DR-Tulu's settings (simplified_eval, assess_jointly, all_at_once citations,
temperature 0.5, top_p 0.95); judge = our self-hosted gpt-oss-120b instead of
gemini-2.5-flash. ``global_avg`` = mean of ingredient_recall, answer_precision,
citation_precision, citation_recall (DR-Tulu reports it x100).

Our answers -> AstaBench format (this module): the Synthesizer's visible
answer without its ``FINAL ANSWER:`` line and without bare source lists, cut
into sections the way DR-Tulu's ``convert_to_asta_format.parse_answer`` does
(blank-line blocks, a markdown heading starts a section). Every cited URL
becomes an inline id ``[n]``; its ``snippets`` are the texts the agent actually
saw for that URL in its tool results (search snippets; for a fetched page the
passages closest to the citing text). A URL the agent never saw keeps only a
title (AstaBench: half credit at most).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mas_deepr_eden.sft.schema import PromptItem, SFTRecord

Row = dict[str, Any]

SQAV2_REPO = "allenai/asta-bench"
SQAV2_REVISION = "a600dc767f850385f4664772e3ba7a7f8be17d5e"
SQAV2_FILE = "tasks/sqa/rubrics_v2_recomputed.json"
SQAV2_RUBRICS_SHA256 = (
    "5cc5394e414195dc50bfcb468e679463cb1a0943103d3624ed7dd8bb5f39bba4"
)
SQAV2_N = 100
# DR-Tulu agent/dr_agent/dataset_utils/load_dataset.py, load_sqav2_data.
SQAV2_INSTRUCTION = (
    "Please write a well structured, data-driven report on the given research "
    "question, and add citations when needed."
)
METRICS = (
    "ingredient_recall",
    "answer_precision",
    "citation_precision",
    "citation_recall",
)
# Limits on what one citation shows the judge (search snippets are short).
MAX_SEARCH_SNIPPETS = 3
MAX_PAGE_PASSAGES = 2
PASSAGE_CHARS = 700
MAX_SNIPPET_CHARS = 1500


# -- set ------------------------------------------------------------------------


def read_rubrics(path: Path) -> list[Row]:
    """The rubric file: a JSON list (or JSON lines) of AstaBench rows."""
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of rubric rows")
    return [dict(r) for r in data]


def sqav2_items(rows: Sequence[Mapping[str, Any]]) -> list[PromptItem]:
    """AstaBench rubric rows -> items (rubric kept whole in metadata)."""
    items = []
    for row in rows:
        case_id = str(row["case_id"])
        items.append(
            PromptItem(
                question_id=f"sqav2-{case_id}",
                source="sqav2",
                prompt=f"{row['question']}\n\n{SQAV2_INSTRUCTION}",
                kind="long_form",
                metadata={
                    "case_id": case_id,
                    "question": row["question"],
                    "rubric": dict(row),
                },
            )
        )
    return items


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# -- evidence the agent saw -----------------------------------------------------

_TRAILING = ".,;:!?)]}>\"'*_`"


def norm_url(url: str) -> str:
    """Comparable form of a URL: no scheme, www., fragment, trailing slash."""
    u = url.strip().rstrip(_TRAILING).strip()
    u = re.sub(r"^https?://", "", u, flags=re.IGNORECASE)
    u = re.sub(r"^www\.", "", u, flags=re.IGNORECASE)
    u = u.split("#", 1)[0].rstrip("/")
    host, sep, rest = u.partition("/")
    return host.lower() + sep + rest


@dataclass
class Evidence:
    """What the agent's tools returned for one URL."""

    url: str
    title: str | None = None
    snippets: list[str] = field(default_factory=list)
    page: str | None = None


def _tool_names(record: SFTRecord) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for message in record.messages:
        for call in message.tool_calls or []:
            out[call.id] = (call.function.name, call.function.arguments)
    return out


def evidence_index(records: Iterable[SFTRecord]) -> dict[str, Evidence]:
    """norm URL (and ``id:<snippet_id>`` for DR-Tulu traces) -> Evidence."""
    index: dict[str, Evidence] = {}

    def entry(key: str, url: str) -> Evidence:
        if key not in index:
            index[key] = Evidence(url=url.strip())
        return index[key]

    for record in records:
        calls = _tool_names(record)
        for message in record.messages:
            if message.role != "tool" or not message.content:
                continue
            name, arguments = calls.get(message.tool_call_id or "", ("", "{}"))
            content = message.content
            if name == "fetch_page":
                try:
                    url = str(json.loads(arguments).get("url") or "")
                except (json.JSONDecodeError, AttributeError):
                    url = ""
                if url and not content.startswith("[fetch_failed"):
                    ev = entry(norm_url(url), url)
                    if ev.page is None or len(content) > len(ev.page):
                        ev.page = content
                continue
            try:
                hits = json.loads(content)
            except json.JSONDecodeError:
                continue
            if not isinstance(hits, list):
                continue
            for hit in hits:
                if not isinstance(hit, dict):
                    continue
                raw_url = str(hit.get("url") or "").strip()
                raw_id = str(hit.get("id") or "").strip()
                keys: list[str] = []
                if raw_url:
                    keys.append(norm_url(raw_url))
                if raw_id:
                    keys.append(f"id:{raw_id}")
                if not keys:
                    continue
                title = str(hit.get("title") or "").strip()
                snippet = " ".join(str(hit.get("snippet") or "").split())
                page_text = str(hit.get("text") or "").strip()
                for key in keys:
                    ev = entry(key, raw_url)
                    if title and not ev.title:
                        ev.title = title
                    if snippet and snippet not in ev.snippets:
                        ev.snippets.append(snippet)
                    if page_text and (ev.page is None or len(page_text) > len(ev.page)):
                        ev.page = page_text
    return index


_WORD = re.compile(r"[a-z0-9]{4,}")


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def best_passages(page: str, claim: str, k: int = MAX_PAGE_PASSAGES) -> list[str]:
    """The k page passages (~PASSAGE_CHARS) sharing most words with ``claim``."""
    blocks = [" ".join(b.split()) for b in re.split(r"\n\s*\n|\n", page)]
    passages: list[str] = []
    current = ""
    for block in blocks:
        if not block:
            continue
        if current and len(current) + len(block) + 1 > PASSAGE_CHARS:
            passages.append(current)
            current = ""
        current = f"{current} {block}".strip()
        while len(current) > PASSAGE_CHARS:
            passages.append(current[:PASSAGE_CHARS])
            current = current[PASSAGE_CHARS:]
    if current:
        passages.append(current)
    target = _words(claim)
    scored = sorted(
        ((len(_words(p) & target), -i, p) for i, p in enumerate(passages)),
        reverse=True,
    )
    return [p for overlap, _, p in scored[:k] if overlap > 0]


def citation_snippets(ev: Evidence | None, claim: str) -> list[str]:
    """Snippets shown to the judge for one citation ([] = title only)."""
    if ev is None:
        return []
    out = [s[:MAX_SNIPPET_CHARS] for s in ev.snippets[:MAX_SEARCH_SNIPPETS]]
    if ev.page:
        out.extend(best_passages(ev.page, claim))
    return out


# -- answer -> AstaBench sections -------------------------------------------------

_MD_LINK = re.compile(r"\[([^\]\n]*)\]\(\s*<?(https?://[^)\s>]+)>?\s*\)")
_URL = re.compile(
    r"https?://[^\s<>\"'`\[\]()]+(?:\([^\s<>\"'`()]*\)[^\s<>\"'`\[\]()]*)*"
)
_FINAL = re.compile(
    r"^\s*\**\s*FINAL ANSWER\s*\**\s*:.*$", re.IGNORECASE | re.MULTILINE
)
_SOURCES_HEAD = re.compile(
    r"^\s*[#*_ ]*(sources?|references?|citations?|links?)\s*[*_]*\s*:?\s*[*_]*\s*$",
    re.IGNORECASE,
)
_MARKER = re.compile(r"\[(\d+)\]")
_CITE_INNER = re.compile(
    r"<cite\s+id=[\"']([^\"']+)[\"']\s*>((?:(?!</?cite\b).)*?)</cite>",
    re.DOTALL | re.IGNORECASE,
)
_CITE_OPEN_TAG = re.compile(r"</?cite\b[^>]*>", re.IGNORECASE)


def split_url_tail(match: str) -> tuple[str, str]:
    """(URL, trailing punctuation that belongs to the sentence)."""
    url = match
    while url:
        last = url[-1]
        if last in ".,;:!?'\"*_`]}>" or (
            last == ")" and url.count(")") > url.count("(")
        ):
            url = url[:-1]
            continue
        break
    return url, match[len(url) :]


def strip_final_line(text: str) -> str:
    return _FINAL.sub("", text).strip()


def _is_source_line(line: str) -> bool:
    """A line that only lists sources (URLs/markers, bullets, punctuation)."""
    rest = _MARKER.sub("", line)
    rest = re.sub(r"[-*•\d.):\s|]+", "", rest)
    return not rest


@dataclass
class Converted:
    """One answer in AstaBench form + what the conversion did."""

    sections: list[Row]
    n_urls: int = 0  # distinct cited URLs
    n_urls_seen: int = 0  # ... the agent saw in a tool result
    n_citations: int = 0  # (section, citation) pairs
    n_source_lines_dropped: int = 0

    def stats(self) -> Row:
        return {
            "n_sections": len(self.sections),
            "n_cited_urls": self.n_urls,
            "n_cited_urls_seen": self.n_urls_seen,
            "n_citations": self.n_citations,
            "n_source_lines_dropped": self.n_source_lines_dropped,
        }


def _blocks_to_sections(text: str) -> list[tuple[str | None, str]]:
    """DR-Tulu ``parse_answer``: blank-line blocks, a heading starts a section,
    heading-only sections dropped."""
    raw: list[str] = []
    current: str | None = None
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        if block.lstrip().startswith("#"):
            if current is not None:
                raw.append(current)
            current = block.strip()
        elif current is not None:
            current += "\n\n" + block
        else:
            raw.append(block)
    if current is not None:
        raw.append(current)
    out: list[tuple[str | None, str]] = []
    for sec in raw:
        sec = sec.strip()
        if sec.startswith("#") and len(sec.split("\n")) == 1:
            continue
        match = re.match(r"#+\s*([^\n]*)", sec)
        if match:
            out.append((f"# {match.group(1).strip()}", sec[match.end() :].strip()))
        else:
            out.append((None, sec))
    return out


def _convert_drtulu_cite_answer(
    text: str, evidence: Mapping[str, Evidence]
) -> Converted:
    """DR-Tulu ``<cite id="a, b">claim</cite>`` answer -> AstaBench sections.

    Resolves each snippet id against ``evidence["id:<sid>"]`` populated from
    DR-Tulu's ``full_traces`` tool calls / ``<snippet id=...>`` blocks.
    """
    ids: dict[str, int] = {}  # snippet_id -> sequential n
    sids: dict[int, str] = {}

    def marker(sid: str) -> str:
        if sid not in ids:
            ids[sid] = len(ids) + 1
            sids[ids[sid]] = sid
        return f"[{ids[sid]}]"

    def _replace(match: re.Match[str]) -> str:
        raw_ids = [s.strip() for s in match.group(1).split(",") if s.strip()]
        inner = match.group(2).strip()
        if not raw_ids:
            return inner
        marks = "".join(marker(sid) for sid in raw_ids)
        return f"{inner} {marks}".strip()

    # Unwrap innermost <cite> tags first so occasional nested <cite> tags work cleanly.
    prev = None
    while prev != text:
        prev = text
        text = _CITE_INNER.sub(_replace, text)
    text = _CITE_OPEN_TAG.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    out = Converted(sections=[])
    for title, body in _blocks_to_sections(text):
        body = re.sub(r"[ \t]{2,}", " ", body).strip()
        if not body:
            continue
        cited = sorted({int(n) for n in _MARKER.findall(body) if int(n) in sids})
        citations = []
        for n in cited:
            sid = sids[n]
            ev = evidence.get(f"id:{sid}")
            claim = " ".join(
                s for s in re.split(r"(?<=[.!?])\s+", body) if f"[{n}]" in s
            )
            # Each DR-Tulu <snippet id=...> is a single ~1.5-3k char excerpt
            # (within our 3x1500 char per-citation budget); keep it whole.
            if ev is None:
                snippets: list[str] = []
            else:
                snippets = [
                    s[: MAX_SEARCH_SNIPPETS * MAX_SNIPPET_CHARS]
                    for s in ev.snippets[:MAX_SEARCH_SNIPPETS]
                ]
                if ev.page:
                    snippets.extend(best_passages(ev.page, claim or body))
            meta: Row = {"snippet_id": sid}
            if ev and ev.url:
                meta["url"] = ev.url
            citations.append(
                {
                    "id": f"[{n}]",
                    "title": (ev.title if ev and ev.title else sid),
                    "snippets": snippets,
                    "metadata": meta,
                }
            )
        out.sections.append({"title": title, "text": body, "citations": citations})
        out.n_citations += len(citations)
    out.n_urls = len(sids)
    out.n_urls_seen = sum(1 for sid in sids.values() if f"id:{sid}" in evidence)
    return out


def convert_answer(answer: str, evidence: Mapping[str, Evidence]) -> Converted:
    """Visible answer -> AstaBench ``sections`` (ids ``[n]``).

    Supports both our Synthesizer's URL citations and DR-Tulu's published
    ``<cite id="...">...</cite>`` citation format.
    """
    text = strip_final_line(answer)
    if re.search(r"<cite\s+id=", text, re.IGNORECASE):
        return _convert_drtulu_cite_answer(text, evidence)
    ids: dict[str, int] = {}  # norm URL -> n
    urls: dict[int, str] = {}

    def marker(url: str) -> str:
        url = url.rstrip(_TRAILING)
        key = norm_url(url)
        if key not in ids:
            ids[key] = len(ids) + 1
            urls[ids[key]] = url
        return f"[{ids[key]}]"

    text = _MD_LINK.sub(
        lambda m: f"{m.group(1).strip()} {marker(m.group(2))}".strip(), text
    )

    def bare(match: re.Match[str]) -> str:
        url, tail = split_url_tail(match.group(0))
        return marker(url) + tail

    text = _URL.sub(bare, text)
    # (url) -> ([n]) -> [n]
    text = re.sub(r"\(\s*((?:\[\d+\][,;\s]*)+)\)", lambda m: m.group(1).strip(), text)

    dropped = 0
    kept: list[str] = []
    for line in text.split("\n"):
        if _SOURCES_HEAD.match(line) or (
            _MARKER.search(line) and _is_source_line(line)
        ):
            dropped += 1
            continue
        kept.append(line)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()

    out = Converted(sections=[], n_source_lines_dropped=dropped)
    for title, body in _blocks_to_sections(text):
        body = re.sub(r"[ \t]{2,}", " ", body).strip()
        if not body:
            continue
        cited = sorted({int(n) for n in _MARKER.findall(body) if int(n) in urls})
        citations = []
        for n in cited:
            ev = evidence.get(norm_url(urls[n]))
            claim = " ".join(
                s for s in re.split(r"(?<=[.!?])\s+", body) if f"[{n}]" in s
            )
            snippets = citation_snippets(ev, claim or body)
            citations.append(
                {
                    "id": f"[{n}]",
                    "title": (ev.title if ev and ev.title else urls[n]),
                    "snippets": snippets,
                    "metadata": {"url": urls[n]},
                }
            )
        out.sections.append({"title": title, "text": body, "citations": citations})
        out.n_citations += len(citations)
    out.n_urls = len(urls)
    out.n_urls_seen = sum(1 for u in urls.values() if norm_url(u) in evidence)
    return out


# -- scores -> per-question rows --------------------------------------------------


def zero_scores() -> Row:
    return {m: 0.0 for m in METRICS} | {"global_avg": 0.0, "f1": 0.0}


def read_scores(path: Path) -> dict[str, Row]:
    """Scorer output lines by question_id (last successful line wins)."""
    out: dict[str, Row] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # torn last line
            if row.get("error") is None and isinstance(row.get("scores"), dict):
                out[str(row["question_id"])] = row
            elif str(row.get("question_id")) not in out:
                out[str(row.get("question_id"))] = row
    return out


def score_row(scored: Row | None) -> tuple[str, Row]:
    """(status, scores) for an answered question from its scorer line."""
    if scored is None or scored.get("error") is not None:
        return "grading_error", zero_scores()
    values = scored["scores"]
    out = zero_scores()
    for key in (*METRICS, "global_avg", "f1"):
        if key in values and values[key] is not None:
            out[key] = float(values[key])
    return "answered", out
