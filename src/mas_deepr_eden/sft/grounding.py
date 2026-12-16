"""Are the URLs an agent cites ones it was actually shown?"""

import json
import re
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
