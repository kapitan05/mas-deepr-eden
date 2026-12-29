"""One MCP connection per tool call during generation.

mas-deepr's ``MCPToolClient`` shares one ``fastmcp.Client`` across every
concurrent question. If that session drops once ("Connection closed"),
fastmcp can't restart it while other questions still hold it
(``RuntimeError: nesting counter should be 0``), so every later call fails
and the run aborts (jobs 2068687/2068688). A fresh client per call isolates
a drop to that call; on localhost the extra handshake costs milliseconds.
"""

import logging
from collections.abc import Mapping

from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)


def apply() -> None:
    """Patch ``MCPToolClient`` in place (idempotent)."""
    from fastmcp import Client  # type: ignore[import-untyped, unused-ignore]
    from mas_deepr.tools import (  # type: ignore[import-untyped, unused-ignore]
        mcp_client as mod,
    )

    cls = mod.MCPToolClient
    if getattr(cls, "_per_call_patched", False):
        return

    async def _aenter(self: object) -> object:
        return self

    async def _aexit(self: object, *exc_info: object) -> None:
        return None

    @retry(
        retry=retry_if_exception_type((*mod._TRANSPORT_ERRORS, RuntimeError)),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    async def _execute(
        self: "mod.MCPToolClient", tool_name: str, params: Mapping[str, object]
    ) -> object:
        async with self._semaphore_for(tool_name), Client(self._target()) as client:
            result = await client.call_tool(tool_name, dict(params))
            return result.data

    cls.__aenter__ = _aenter
    cls.__aexit__ = _aexit
    cls._execute = _execute
    cls._per_call_patched = True
