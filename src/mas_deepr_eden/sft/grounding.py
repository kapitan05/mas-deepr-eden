"""Are the URLs and facts an agent states ones it was actually shown?"""

import html
import json
import re
import unicodedata
from typing import Literal
from urllib.parse import unquote

from mas_deepr_eden.sft.schema import SFTRecord

_URL_RE = re.compile(r"https?://[^\s<>\"'`\]|]+")
_TRAILING = ".,;:!?*_/"
_PAIRS = {")": "(", "}": "{"}
_UNICODE_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")


def _trim(url: str) -> str:
    """Drop sentence punctuation and brackets that were opened before the URL;
    ``.../Ed_Hunt_(director)`` keeps its own."""
    while url:
        last = url[-1]
        unbalanced = last in _PAIRS and url.count(last) > url.count(_PAIRS[last])
        if last not in _TRAILING and not unbalanced:
            break
        url = url[:-1]
    return url


def canonical_url(url: str) -> str:
    """Form for comparison: no scheme, ``www.``, fragment or %-escapes."""
    bare = unquote(_trim(url)).split("#", 1)[0]
    bare = bare.split("://", 1)[-1].removeprefix("www.")
    return _trim(bare).replace(" ", "_").casefold()


def urls_in(text: str) -> set[str]:
    """Canonical URLs in ``text`` (tool results are JSON: ``\\u2013``, ``\\n``)."""
    plain = _UNICODE_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), text)
    plain = plain.replace("\\n", "\n").replace('\\"', '"').replace("\\/", "/")
    return {canonical_url(u) for u in _URL_RE.findall(plain)} - {""}


def shown_urls(record: SFTRecord) -> set[str]:
    """URLs in the record's input: user turns, tool results, fetched pages."""
    shown: set[str] = set()
    for message in record.messages:
        if message.role in ("user", "tool"):
            shown |= urls_in(message.content or "")
        for call in message.tool_calls or []:
            if call.function.name != "fetch_page":
                continue
            try:
                arguments = json.loads(call.function.arguments)
            except json.JSONDecodeError:
                continue
            if isinstance(arguments, dict):
                shown.add(canonical_url(str(arguments.get("url", ""))))
    return shown


def unseen_urls(record: SFTRecord) -> set[str]:
    """URLs a Browser or Synthesizer answer cites that its input never showed."""
    if record.role not in ("browser", "synthesizer") or not record.messages:
        return set()
    return urls_in(record.messages[-1].content or "") - shown_urls(record)


def citation_problems(record: SFTRecord) -> list[str]:
    """``uncited_finding``: a Browser answer naming no source it was shown.
    ``unseen_url``: a Browser or Synthesizer citing a URL it was never shown.
    """
    if record.role not in ("browser", "synthesizer") or not record.messages:
        return []
    cited = urls_in(record.messages[-1].content or "")
    shown = shown_urls(record)
    problems = []
    if record.role == "browser" and not cited & shown:
        problems.append("uncited_finding")
    if cited - shown:
        problems.append("unseen_url")
    return problems


# -- facts the evidence must contain -----------------------------------------

_NUMBER_RE = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?!\w)")
_ARTICLES = re.compile(r"\b(?:a|an|the)\b")
_DIGIT_COMMA = re.compile(r"(?<=\d),(?=\d{3}\b)")


def plain_text(text: str) -> str:
    """Tool results are JSON (``\\u2013``, ``\\n``) and snippets HTML (``&#039;``)."""
    text = _UNICODE_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), text)
    text = text.replace("\\n", "\n").replace('\\"', '"').replace("\\/", "/")
    return html.unescape(text)


def numbers_in(text: str, *, in_urls: bool = False) -> set[str]:
    """Numbers of 2+ digits (years, counts, dates), commas dropped:
    ``8,491,079`` == ``8491079``. ``in_urls``: also those inside URLs, where
    evidence shows DOIs, arXiv ids and PMIDs (``doi.org/10.1177/...``)."""
    text = plain_text(text)
    if not in_urls:
        text = _URL_RE.sub(" ", text)
    found = {n.replace(",", "").rstrip(",") for n in _NUMBER_RE.findall(text)}
    return {n for n in found if sum(c.isdigit() for c in n) >= 2}


_DIGIT_RUN = re.compile(r"\d{2,}")
_YEAR = re.compile(r"(?:1[6-9]|20)\d{2}")
_DOI_RE = re.compile(r"\b10\.\d{4,9}/[^\s\"'<>()\[\],;]+")


def evidence_numbers(text: str) -> set[str]:
    """Numbers the evidence shows: ``numbers_in(in_urls=True)``, plus digit runs
    glued to letters by page-text cleanup or inside ids (``aged55``,
    ``2018GL079548``), plus the year opening a longer run of an id
    (``beq201222220`` -> 2012, ``jbee20141113`` -> 2014)."""
    found = numbers_in(text, in_urls=True)
    for run in _DIGIT_RUN.findall(plain_text(text)):
        found.add(run)
        if len(run) > 4 and _YEAR.fullmatch(run[:4]):
            found.add(run[:4])
    return found


def normalize(text: str) -> str:
    """Lower-case ASCII words: accents folded, punctuation and articles dropped."""
    text = unicodedata.normalize("NFKD", plain_text(text))
    text = text.encode("ascii", "ignore").decode().lower()
    text = _DIGIT_COMMA.sub("", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(_ARTICLES.sub(" ", text).split())


def evidence_text(record: SFTRecord) -> str:
    """What the record was shown: user turns and tool results."""
    return "\n".join(
        m.content or "" for m in record.messages if m.role in ("user", "tool")
    )


def _drop_shown_dois(text: str, evidence: str) -> str:
    """A DOI the evidence shows is a citation, not a fact: its digits are fine."""
    seen = plain_text(evidence).casefold()
    return _DOI_RE.sub(
        lambda m: " " if m.group(0).rstrip(".").casefold() in seen else m.group(0),
        text,
    )


def unsupported_numbers(record: SFTRecord) -> set[str]:
    """Numbers in a Browser finding that its evidence never showed: a year or
    count from the model's memory (Newfield "born 1889"; the page said 1899)."""
    if record.role != "browser" or not record.messages:
        return set()
    evidence = evidence_text(record)
    finding = _drop_shown_dois(record.messages[-1].content or "", evidence)
    return numbers_in(finding) - evidence_numbers(evidence)


# [3], [1, 2], [4-6], [Source 11]
_CITATION_MARK = re.compile(r"(?i)\[(?:sources?\s*)?\d+(?:\s*[,;\u2013-]\s*\d+)*\]")
_LIST_NUMBER = re.compile(r"(?m)^[\s#>*]*\d+[.)]\s")
_EXCERPT_CHARS = 160  # each side of the number


def unsupported_answer_numbers(answer: str, evidence: str) -> dict[str, str]:
    """Numbers of a final answer that ``evidence`` never shows -> the text around
    their first use. Citation marks, list numbers and URLs don't count."""
    text = _URL_RE.sub(" ", plain_text(_drop_shown_dois(answer, evidence)))
    text = _LIST_NUMBER.sub(" ", _CITATION_MARK.sub(" ", text))
    shown = evidence_numbers(evidence)
    found: dict[str, str] = {}
    for match in _NUMBER_RE.finditer(text):
        number = match.group(0).replace(",", "")
        if sum(c.isdigit() for c in number) < 2 or number in shown | found.keys():
            continue
        start = max(0, match.start() - _EXCERPT_CHARS)
        excerpt = text[start : match.end() + _EXCERPT_CHARS]
        found[number] = " ".join(excerpt.split())
    return found


Match = Literal["exact", "words"]


def find_in_evidence(answer: str, evidence: str) -> Match | None:
    """``exact``: the normalized answer is a phrase of the evidence; ``words``:
    every word of it occurs there, in any order; ``None``: not found."""
    wanted = normalize(answer)
    if not wanted or wanted in ("yes", "no"):
        return None  # yes/no can't be found as text
    have = normalize(evidence)
    if f" {wanted} " in f" {have} ":
        return "exact"
    words = set(have.split())
    return "words" if all(w in words for w in wanted.split()) else None
