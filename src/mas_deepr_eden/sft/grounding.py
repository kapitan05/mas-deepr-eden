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


def unsupported_numbers(record: SFTRecord) -> set[str]:
    """Numbers in a Browser finding that its evidence never showed: a year or
    count from the model's memory (Newfield "born 1889"; the page said 1899)."""
    if record.role != "browser" or not record.messages:
        return set()
    shown = numbers_in(evidence_text(record), in_urls=True)
    return numbers_in(record.messages[-1].content or "") - shown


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
