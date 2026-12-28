"""Fake OpenAI-compatible judge for the SQAv2 scorer tests (stdlib only).

Answers AstaBench's three SQAv2 judge prompts by their shape:
  rubric (joint)   criterion i -> score 2 if i is odd else 1
  citation group   every listed citation supports one claim, fully
  precision        no irrelevant paragraphs
and the scorer's schema probe. Every request is logged (model, prompt kind,
whether a response_format was sent) to ``--log``.

    python tests/sft/fake_openai_judge.py --port-file P --log L [--refuse-schema]
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


def reply_for(messages: list[dict[str, Any]]) -> tuple[str, str]:
    text = "\n".join(str(m.get("content") or "") for m in messages)
    if "Reply with the JSON object" in text:
        return "probe", json.dumps({"ok": True})
    if "You will be given a question someone asked" in text:
        # The system prompt's own examples hold criteria tags too: count only
        # the user prompt's criteria.
        user = next(
            (str(m.get("content")) for m in messages if m.get("role") == "user"), ""
        )
        n = user.count("<criterion>")
        scores = [
            {
                "criteria_idx": i,
                "reasoning": "r",
                "score": 2 if i % 2 else 1,
                "evidence": "e",
            }
            for i in range(1, n + 1)
        ]
        return "rubric", json.dumps({"scores": scores})
    if "You are a claim validator" in text:
        refs = text.split("References:", 1)[1]
        ids = re.findall(r"^(\[\d+\]):", refs, flags=re.MULTILINE)
        claims = [
            {
                "text": f"claim {cid}",
                "supporting": [cid],
                "non_supporting": [],
                "is_fully_supported": True,
            }
            for cid in ids
        ]
        return "citation", json.dumps({"claims": claims})
    if "find irrelevant paragraphs" in text:
        return "precision", json.dumps({"irrelevant_paragraphs": []})
    return "other", "{}"


def make_handler(log: Path, refuse_schema: bool) -> type[BaseHTTPRequestHandler]:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # quiet
            pass

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            kind, content = reply_for(body.get("messages", []))
            has_schema = body.get("response_format") is not None
            with lock, log.open("a") as handle:
                handle.write(
                    json.dumps(
                        {"model": body.get("model"), "kind": kind, "schema": has_schema}
                    )
                    + "\n"
                )
            if refuse_schema and has_schema:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error": {"message": "no json_schema here"}}')
                return
            out = {
                "id": "x",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def start(log: Path, refuse_schema: bool = False) -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(log, refuse_schema))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/v1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port-file", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--refuse-schema", action="store_true")
    args = ap.parse_args()
    server, url = start(Path(args.log), args.refuse_schema)
    Path(args.port_file).write_text(url + "\n")
    try:
        while True:
            time.sleep(3600)
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
