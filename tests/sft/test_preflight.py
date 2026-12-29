"""preflight: required checks fail the job; optional ones only warn."""

import json
from pathlib import Path

import httpx
import pytest

from mas_deepr_eden.sft.preflight import (
    Check,
    check_chat,
    check_files,
    check_mcp,
    report,
)


async def test_mcp_required_tools_fail_optional_warn() -> None:
    async def call(name: str, args: dict[str, object]) -> object:
        if name == "wikipedia_search":
            return [{"title": "Marie Curie", "url": "u"}]
        if name == "fetch_page":
            return "[fetch_failed: chromium missing libnss3]"
        if name == "pubmed_search":
            raise ConnectionError("down")
        return []

    checks = {c.name: c for c in await check_mcp(call, retry_wait_s=0)}
    assert checks["mcp:wikipedia_search"].ok
    assert not checks["mcp:fetch_page"].ok and checks["mcp:fetch_page"].required
    assert "libnss3" in checks["mcp:fetch_page"].detail
    assert not checks["mcp:semantic_scholar_search"].ok  # empty result
    assert not checks["mcp:pubmed_search"].required
    assert report(list(checks.values()), None) == 1


def _client(handler: httpx.MockTransport) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=handler)


async def test_chat_sends_tools_and_reads_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, object]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        reply = {"role": "assistant", "content": "OK"}
        return httpx.Response(
            200, json={"choices": [{"message": reply}], "usage": {"total_tokens": 9}}
        )

    async with _client(httpx.MockTransport(handle)) as client:
        check = await check_chat(client, "http://p/v1", "policy", tools=True)
    assert check.ok and check.detail == "tokens=9" and check.name == "chat:policy+tools"
    assert seen[0]["tools"] and seen[0]["model"] == "policy"


async def test_chat_server_error_fails_after_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("asyncio.sleep", _no_sleep)
    calls = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500, text="engine dead")

    async with _client(httpx.MockTransport(handle)) as client:
        check = await check_chat(client, "http://p/v1", "judge", tools=False)
    assert not check.ok and calls == 3


async def _no_sleep(_: float) -> None:
    return None


def test_files_and_report_audit_trail(tmp_path: Path) -> None:
    good = tmp_path / "frames.jsonl"
    good.write_text('{"question_id": "f1"}\n')
    torn = tmp_path / "torn.jsonl"
    torn.write_text('{"question_id": \n')
    checks = check_files([good, torn, tmp_path / "missing.jsonl"])
    assert [c.ok for c in checks] == [True, False, False]
    out = tmp_path / "preflight.jsonl"
    assert report(checks[:1], out) == 0
    assert report([Check(name="x", ok=False, required=False)], out) == 0
    assert report(checks, out) == 1
    assert len(out.read_text().splitlines()) == 5


async def test_mcp_retries_one_blip() -> None:
    attempts: dict[str, int] = {}

    async def call(name: str, args: dict[str, object]) -> object:
        attempts[name] = attempts.get(name, 0) + 1
        if attempts[name] == 1:
            raise TimeoutError("blip")
        return "page text"

    checks = await check_mcp(call, retry_wait_s=0)
    assert all(c.ok for c in checks) and set(attempts.values()) == {2}
