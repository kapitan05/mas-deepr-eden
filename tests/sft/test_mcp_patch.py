import asyncio

from fastmcp import FastMCP

from mas_deepr_eden.sft import mcp_patch


def test_per_call_client_concurrent_and_reentrant() -> None:
    from mas_deepr.tools.mcp_client import MCPToolClient

    mcp_patch.apply()
    mcp_patch.apply()  # idempotent
    server = FastMCP("t")

    @server.tool
    def echo(x: int) -> int:
        return x

    client = MCPToolClient(url="http://unused")
    client._url = server  # in-memory transport

    async def run() -> list[object]:
        async with client:  # outer hold is now a no-op
            return list(
                await asyncio.gather(*(client.call("echo", x=i) for i in range(20)))
            )

    assert asyncio.run(run()) == list(range(20))
