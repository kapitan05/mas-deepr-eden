"""Budget-exhausted final turn through the real MAF loop + mas-deepr guard +
token bridge: does the Browser's final request extend the previous prompt
(one TRL training row) or fork a new one (drift)?"""

import itertools
from typing import Any

from agent_framework import Agent, tool
from agent_framework.openai import OpenAIChatCompletionClient
from mas_deepr.agents.tool_call_guard import ToolCallGuardMiddleware

from mas_deepr_eden.grpo.bridge import collect_turns
from tests.grpo.test_bridge import _client, tokenizer  # noqa: F401  (fixture)


@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia."""
    return f"Result for {query}: Jane Doe founded Acme in 1990."


def rows(turns: list[Any]) -> tuple[int, int]:
    """TRL's split rule: a turn continues the row when its prompt starts with
    the previous prompt + output. Returns (rows, max re-sent tokens)."""
    n, drift = 1, 0
    for prev, cur in itertools.pairwise(turns):
        expected = list(prev.prompt_ids) + list(prev.output_ids)
        if list(cur.prompt_ids[: len(expected)]) != expected:
            n += 1
            drift = max(drift, len(cur.prompt_ids))
    return n, drift


def _call(query: str) -> str:
    return (
        '<tool_call>\n{"name": "wikipedia_search", "arguments": {"query": "'
        + query
        + '"}}\n</tool_call><|im_end|>'
    )


async def run_browser(tok: Any, max_calls: int, *, keep: bool) -> list[Any]:
    replies = [_call(f"q{i}") for i in range(max_calls)] + ["Jane Doe.<|im_end|>"]
    client = OpenAIChatCompletionClient(
        model="policy", async_client=_client(tok, replies)
    )
    client.function_invocation_configuration["max_function_calls"] = max_calls
    agent = Agent(
        client,
        instructions="You are the Browser.",
        name="browser",
        tools=[wikipedia_search],
        middleware=[ToolCallGuardMiddleware(final_turn_keeps_tools=keep)],
    )
    with collect_turns() as turns:
        await agent.run("Who founded Acme?")
    return turns


async def test_keep_tools_final_turn_is_one_row(tokenizer: Any) -> None:  # noqa: F811
    """Student setting (``final_turn_keeps_tools=True``, GRPO)."""
    n_rows, drift = rows(await run_browser(tokenizer, 2, keep=True))
    print(f"keep tools: rows={n_rows} drift_tokens={drift}")
    assert (n_rows, drift) == (1, 0)


async def test_default_final_turn_forks_a_row(tokenizer: Any) -> None:  # noqa: F811
    """Default (tools removed + user nudge): the drift the flag removes."""
    n_rows, drift = rows(await run_browser(tokenizer, 2, keep=False))
    print(f"default: rows={n_rows} drift_tokens={drift}")
    assert n_rows == 2 and drift > 0
