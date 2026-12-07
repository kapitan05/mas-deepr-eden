"""Send one tool-enabled chat request to local vLLM; check native tool_calls."""

import json
import os
import urllib.request

req = {
    "model": os.environ.get("MODEL", "Qwen/Qwen3-4B-Instruct-2507"),
    "messages": [
        {
            "role": "user",
            "content": "Who founded Warsaw University of Technology? Search first.",
        }
    ],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "wikipedia_search",
                "description": "Search Wikipedia; returns title/url/snippet list.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ],
    "tool_choice": "auto",
    "max_tokens": 256,
}
r = urllib.request.Request(
    f"http://localhost:{os.environ['PORT']}/v1/chat/completions",
    data=json.dumps(req).encode(),
    headers={"Content-Type": "application/json"},
)
msg = json.load(urllib.request.urlopen(r, timeout=120))["choices"][0]["message"]
calls = msg.get("tool_calls") or []
print(
    "tool_calls:", [(c["function"]["name"], c["function"]["arguments"]) for c in calls]
)
print("content leak:", "<tool_call>" in (msg.get("content") or ""))
print("TOOL_CALL_OK" if calls else "TOOL_CALL_FAIL")
