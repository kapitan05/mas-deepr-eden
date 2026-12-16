"""OpenAI tool schemas exactly as mas-deepr's MAF Browser tools expose them.

Built from the real MAF ``FunctionTool`` objects (``to_json_schema_spec()``),
so names/descriptions/parameter docs can't drift from what the policy sees at
runtime. Building a tool connects nothing: ``MCPToolClient`` connects lazily
and the tracker is only touched on call. Falls back to hand-written copies
(same text, verified equal at time of writing) if MAF can't be imported.
"""

import json
import tempfile
from collections.abc import Callable, Iterable, Sequence
from functools import cache
from pathlib import Path

from mas_deepr.config import get_tool_scope  # type: ignore[import-untyped, unused-ignore]

from mas_deepr_eden.sft.schema import ToolSpec

BROWSER_TOOL_ORDER = (
    "web_search",
    "fetch_page",
    "wikipedia_search",
    "semantic_scholar_search",
    "pubmed_search",
    "tavily_search",
)

_QUERY = "The search query, in natural language."
_FALLBACK: dict[str, tuple[str, str, str]] = {
    # name -> (description, param name, param description)
    "web_search": (
        "Search the web and return titles, URLs, and snippets.",
        "query",
        _QUERY,
    ),
    "fetch_page": (
        "Fetch a web page by URL and return its cleaned main text content, "
        "with boilerplate (nav, ads, footers) stripped.",
        "url",
        "The absolute URL to fetch.",
    ),
    "wikipedia_search": (
        "Search Wikipedia directly and return titles, URLs, and excerpts. "
        "Prefer this over web_search when the answer is likely to be on "
        "Wikipedia.",
        "query",
        "Encyclopedic search query.",
    ),
    "semantic_scholar_search": (
        "Search inside academic papers and return the passages that best match "
        "the query, with paper titles and URLs.",
        "query",
        "Academic search query.",
    ),
    "pubmed_search": (
        "Search biomedical literature via PubMed and return titles, URLs, "
        "authors/year, and abstracts.",
        "query",
        "Biomedical search query.",
    ),
    "tavily_search": (
        "Search the web (paid, Tavily) and return titles, URLs, and snippets.",
        "query",
        _QUERY,
    ),
}


def _fallback_spec(name: str) -> dict[str, object]:
    description, param, param_doc = _FALLBACK[name]
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "properties": {
                    param: {
                        "description": param_doc,
                        "title": param.capitalize(),
                        "type": "string",
                    }
                },
                "required": [param],
                "title": f"{name}_input",
                "type": "object",
            },
        },
    }


@cache
def _maf_specs() -> dict[str, dict[str, object]]:
    """``name -> spec`` from real MAF tool objects ({} if unavailable)."""
    try:
        from mas_deepr.telemetry import TelemetryTracker  # type: ignore[import-untyped, unused-ignore]
        from mas_deepr.tools import (  # type: ignore[import-untyped, unused-ignore]
            make_fetch_page_tool,
            make_pubmed_tool,
            make_semantic_scholar_tool,
            make_tavily_tool,
            make_web_search_tool,
            make_wikipedia_tool,
        )
        from mas_deepr.tools.mcp_client import MCPToolClient  # type: ignore[import-untyped, unused-ignore]
    except ImportError:
        return {}
    client = MCPToolClient(url="http://127.0.0.1:0/mcp")
    with tempfile.TemporaryDirectory() as tmp:
        tracker = TelemetryTracker(Path(tmp) / "t.jsonl", run_id="schema", phase="")
        kw = {"mcp_client": client, "tracker": tracker}
        search_factories: Sequence[Callable[..., object]] = (
            make_web_search_tool,
            make_wikipedia_tool,
            make_semantic_scholar_tool,
            make_pubmed_tool,
            make_tavily_tool,
        )
        tools = [f(**kw, max_results=5) for f in search_factories]
        tools.append(make_fetch_page_tool(**kw, timeout_s=1.0, max_chars=1))
    specs: dict[str, dict[str, object]] = {}
    for t in tools:
        spec = json.loads(json.dumps(t.to_json_schema_spec()))  # type: ignore[attr-defined, unused-ignore]
        specs[spec["function"]["name"]] = spec
    return specs


def tool_spec(name: str) -> ToolSpec:
    """Schema for one Browser tool (MAF-derived, else hand-written)."""
    spec = _maf_specs().get(name) or _fallback_spec(name)
    return ToolSpec.model_validate(spec)


def browser_tool_specs(names: Iterable[str]) -> list[ToolSpec]:
    """Schemas for ``names``, in mas-deepr's Browser tool order."""
    wanted = set(names)
    unknown = wanted - set(BROWSER_TOOL_ORDER)
    if unknown:
        raise KeyError(f"unknown browser tools: {sorted(unknown)}")
    return [tool_spec(n) for n in BROWSER_TOOL_ORDER if n in wanted]


def scope_tool_names(scope: str) -> list[str]:
    """Tool names of a mas-deepr tool scope (``general`` / ``wiki_paper``)."""
    return [t.strip() for t in get_tool_scope(scope).split(",") if t.strip()]
