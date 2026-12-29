"""Job preflight: fail within minutes, before hours of GPU time are spent.

Each check returns a ``Check`` (name, ok, seconds, detail); the CLI prints one
line per check, appends them as JSON to ``--out`` (the job's audit trail) and
exits 1 when a required check failed::

    python -m mas_deepr_eden.sft.preflight mcp --url http://127.0.0.1:P/mcp
    python -m mas_deepr_eden.sft.preflight chat --url http://localhost:P/v1 \
        --model policy --tools
    python -m mas_deepr_eden.sft.preflight files runs/data/eval/frames.jsonl ...

``mcp`` calls the tools an eval run depends on (Wikipedia search and a page
fetch through Chromium are required; Semantic Scholar / PubMed only warn:
they rate-limit). ``chat`` sends one real request to an OpenAI-compatible
server (with a tool when ``--tools``: the policy must accept tool schemas).
"""

import argparse
import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

import httpx
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


class Check(BaseModel):
    name: str
    ok: bool
    required: bool = True
    seconds: float = 0.0
    detail: str = ""


async def timed(
    name: str, run: Callable[[], Awaitable[str]], *, required: bool = True
) -> Check:
    """Run one probe; any exception = failed check (message kept, short)."""
    start = time.monotonic()
    try:
        detail = await run()
        ok = True
    except Exception as e:  # a probe reports failures, never raises
        detail, ok = f"{type(e).__name__}: {e}"[:300], False
    return Check(
        name=name,
        ok=ok,
        required=required,
        seconds=round(time.monotonic() - start, 2),
        detail=detail,
    )


# -- MCP tool server ----------------------------------------------------------

MCP_PROBES: tuple[tuple[str, dict[str, object], bool], ...] = (
    ("wikipedia_search", {"query": "Marie Curie", "max_results": 1}, True),
    ("fetch_page", {"url": "https://en.wikipedia.org/wiki/Marie_Curie"}, True),
    ("semantic_scholar_search", {"query": "protein folding", "max_results": 1}, False),
    ("pubmed_search", {"query": "insulin", "max_results": 1}, False),
)

ToolCaller = Callable[[str, dict[str, object]], Awaitable[object]]


def _non_empty(name: str, result: object) -> str:
    text = result if isinstance(result, str) else json.dumps(result, default=str)
    if not text or text in ("[]", "{}", "null", '""'):
        raise ValueError(f"{name} returned nothing")
    if text.startswith("[mcp_call_failed") or text.startswith("[fetch_failed"):
        raise RuntimeError(text[:200])
    return f"{len(text)} chars"


async def check_mcp(
    call: ToolCaller, *, retries: int = 1, retry_wait_s: float = 5.0
) -> list[Check]:
    def probe(name: str, args: dict[str, object]) -> Callable[[], Awaitable[str]]:
        async def run() -> str:
            for attempt in range(retries + 1):  # one blip must not abort a job
                try:
                    result = await asyncio.wait_for(call(name, args), 120)
                    return _non_empty(name, result)
                except Exception:
                    if attempt == retries:
                        raise
                    await asyncio.sleep(retry_wait_s)
            raise AssertionError("unreachable")

        return run

    return [
        await timed(f"mcp:{name}", probe(name, args), required=req)
        for name, args, req in MCP_PROBES
    ]


def fastmcp_caller(url: str) -> ToolCaller:
    from fastmcp import Client

    async def call(name: str, args: dict[str, object]) -> object:
        async with Client(url) as client:  # one connection per call (mcp_patch)
            result = await client.call_tool(name, args)
            return result.data

    return call


# -- OpenAI-compatible chat server --------------------------------------------

_TOOL = {
    "type": "function",
    "function": {
        "name": "wikipedia_search",
        "description": "Search Wikipedia.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}


async def check_chat(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    *,
    tools: bool,
    thinking: bool = False,
    disable_thinking: bool = False,
) -> Check:
    body: dict[str, object] = {
        "model": model,
        "messages": [{"role": "user", "content": "Say OK."}],
        "max_tokens": 256 if thinking else 32,
        "temperature": 0.0,
    }
    if tools:
        body["tools"] = [_TOOL]
    if disable_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=20))
    async def post() -> str:
        response = await client.post(f"{url}/chat/completions", json=body)
        response.raise_for_status()
        payload = response.json()
        choice = payload["choices"][0]["message"]
        rc = choice.get("reasoning_content") or choice.get("reasoning") or ""
        if not (choice.get("content") or choice.get("tool_calls")):
            if thinking and rc:
                raise ValueError("thinking exhausted max_tokens without visible reply")
            raise ValueError("empty reply")
        usage = payload.get("usage", {})
        detail = f"tokens={usage.get('total_tokens')}"
        if thinking:
            detail += f" reasoning_chars={len(str(rc))}"
        return detail

    suffix = ("+tools" if tools else "") + ("+think" if thinking else "")
    return await timed(f"chat:{model}{suffix}", post)


# -- files --------------------------------------------------------------------


def check_files(paths: Sequence[Path]) -> list[Check]:
    """Every path exists and is non-empty; JSONL first line parses."""
    checks: list[Check] = []
    for path in paths:
        try:
            if not path.exists() or path.stat().st_size == 0:
                raise FileNotFoundError(f"missing or empty: {path}")
            detail = f"{path.stat().st_size} bytes"
            if path.suffix == ".jsonl":
                with path.open(encoding="utf-8") as handle:
                    json.loads(handle.readline())
                detail += ", jsonl ok"
            checks.append(Check(name=f"file:{path.name}", ok=True, detail=detail))
        except (OSError, ValueError) as e:
            checks.append(Check(name=f"file:{path.name}", ok=False, detail=str(e)))
    return checks


# -- CLI ----------------------------------------------------------------------


def report(checks: Sequence[Check], out: Path | None) -> int:
    for c in checks:
        flag = "ok  " if c.ok else ("FAIL" if c.required else "warn")
        print(f"preflight {flag} {c.name} {c.seconds:.1f}s {c.detail}", flush=True)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8") as handle:
            stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
            for c in checks:
                handle.write(json.dumps({"time": stamp, **c.model_dump()}) + "\n")
    return 1 if any(c.required and not c.ok for c in checks) else 0


async def _run(args: argparse.Namespace) -> list[Check]:
    if args.command == "mcp":
        return await check_mcp(fastmcp_caller(args.url))
    if args.command == "chat":
        async with httpx.AsyncClient(timeout=300) as client:
            return [
                await check_chat(
                    client,
                    args.url,
                    args.model,
                    tools=args.tools,
                    thinking=args.thinking,
                    disable_thinking=args.disable_thinking,
                )
            ]
    return check_files(args.paths)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=None, help="append JSONL")
    sub = parser.add_subparsers(dest="command", required=True)
    mcp = sub.add_parser("mcp")
    mcp.add_argument("--url", required=True)
    chat = sub.add_parser("chat")
    chat.add_argument("--url", required=True)
    chat.add_argument("--model", required=True)
    chat.add_argument("--tools", action="store_true")
    chat.add_argument("--thinking", action="store_true")
    chat.add_argument("--disable-thinking", action="store_true")
    files = sub.add_parser("files")
    files.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    return report(asyncio.run(_run(args)), args.out)


if __name__ == "__main__":
    raise SystemExit(main())
