# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["astabench==0.3.1", "openai>=1.78,<1.110"]
# [tool.uv]
# exclude-newer = "2025-10-09T00:00:00Z"
# ///
# exclude-newer: every dependency as of the astabench 0.3.1 release (2025-10-08);
# later openai SDKs break inspect_ai 0.3.114 (httpx Timeout -> anyio TypeError).
"""SQAv2 scoring with AstaBench's own scorer (astabench 0.3.1 = DR-Tulu's pin).

    uv run --script tools/eval/sqav2_score.py --answers A.jsonl --out S.jsonl \
        --base-url http://127.0.0.1:8001/v1 --model openai/gpt-oss-120b

Runs ``astabench.evals.sqa.task.score_all`` (ingredient recall + answer
precision + citation precision/recall, equal weights -> ``global_avg``) once
per answer, with DR-Tulu's settings: simplified_eval, assess_jointly,
all_at_once citation groups, no sentence-wise citation eval, temperature 0.5,
top_p 0.95. The judge is any OpenAI-compatible server (inspect ``openai-api``
provider); the answers come pre-converted (``mas_deepr_eden.sft.sqav2``):

    {"question_id", "case_id", "question", "rubric", "answer_sha",
     "response": {"sections": [...]}}

Output: one line per answer, appended as soon as it is scored (resume: lines
with the same answer_sha + judge model are kept; errors are retried)::

    {"question_id", "case_id", "answer_sha", "judge_model", "scores", "error",
     "elapsed_s"}

plus ``<out>.meta.json`` (versions, settings) and, with ``--logs``, the judge
prompt logs per answer. Exit 0 = every answer has a line, 3 = stopped
(SIGTERM/SIGUSR1: no new answers, running ones finish), 2 = bad input.
Own environment (PEP 723): nothing in the project lock changes.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import signal
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

SETTINGS = {
    "simplified_eval": True,
    "assess_jointly": True,
    "sentence_wise_cit_eval": False,
    "all_at_once": True,
    "is_retrieverless": False,
    "temperature": 0.5,
    "top_p": 0.95,
}
SERVICE = "masjudge"  # inspect openai-api service name -> MASJUDGE_* env


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    return str(obj)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                # a torn last line of an interrupted run is skipped
                with contextlib.suppress(json.JSONDecodeError):
                    rows.append(json.loads(line))
    return rows


def done_keys(out: Path, judge_model: str) -> set[tuple[str, str]]:
    return {
        (str(r["question_id"]), str(r.get("answer_sha")))
        for r in read_jsonl(out)
        if r.get("error") is None
        and isinstance(r.get("scores"), dict)
        and r.get("judge_model") == judge_model
    }


async def schema_supported(model: Any) -> bool:
    """Does the server accept a JSON-schema response format?"""
    from inspect_ai.model import GenerateConfig, ResponseSchema
    from inspect_ai.util import json_schema
    from pydantic import BaseModel

    class Ok(BaseModel):
        ok: bool

    try:
        out = await model.generate(
            'Reply with the JSON object {"ok": true}.',
            config=GenerateConfig(
                response_schema=ResponseSchema(name="ok", json_schema=json_schema(Ok)),
                max_tokens=2048,
            ),
        )
        return '"ok"' in (out.completion or "")
    except Exception as exc:
        print(
            f"sqav2_score: response_schema refused ({type(exc).__name__})", flush=True
        )
        return False


def drop_schema(model: Any) -> None:
    """Make every scorer call plain text (JSON is still parsed from the text)."""
    original = model.generate

    async def generate(*args: Any, **kwargs: Any) -> Any:
        config = kwargs.get("config")
        if config is not None and config.response_schema is not None:
            kwargs["config"] = config.model_copy(update={"response_schema": None})
        return await original(*args, **kwargs)

    model.generate = generate


async def run(args: argparse.Namespace) -> int:
    from astabench.evals.sqa.task import score_all
    from inspect_ai.model import GenerateConfig, ModelOutput, get_model
    from inspect_ai.model._model import ModelName
    from inspect_ai.scorer import Target
    from inspect_ai.solver import TaskState

    answers = read_jsonl(Path(args.answers))
    for row in answers:
        for key in ("question_id", "case_id", "question", "rubric", "response"):
            if key not in row:
                print(f"sqav2_score: answer line without {key!r}", flush=True)
                return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(out, args.model)
    todo = [
        a for a in answers if (a["question_id"], str(a.get("answer_sha"))) not in done
    ]
    print(
        f"sqav2_score: {len(answers)} answers, {len(answers) - len(todo)} already "
        f"scored, {len(todo)} to score; judge {args.model}",
        flush=True,
    )

    os.environ[f"{SERVICE.upper()}_BASE_URL"] = args.base_url
    os.environ.setdefault(f"{SERVICE.upper()}_API_KEY", "local")
    os.environ.setdefault("OPENAI_API_KEY", "local")  # silences a provider warning
    config = GenerateConfig(
        max_connections=args.max_connections,
        timeout=args.timeout,
        max_retries=args.max_retries,
        **(
            {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else {}
        ),
    )
    model = get_model(f"openai-api/{SERVICE}/{args.model}", config=config)
    schema = args.schema == "on" or (
        args.schema == "auto" and todo and await schema_supported(model)
    )
    if not schema:
        drop_schema(model)
    meta = {
        "astabench": version("astabench"),
        "inspect_ai": version("inspect_ai"),
        "python": sys.version.split()[0],
        "judge_model": args.model,
        "response_schema": bool(schema),
        "reasoning_effort": args.reasoning_effort,
        "settings": SETTINGS,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    Path(f"{out}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    scorer = score_all(scorer_model=model, **SETTINGS)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(sig, stop.set)
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    finished = 0

    async def one(row: dict[str, Any]) -> None:
        nonlocal finished
        async with sem:
            if stop.is_set():
                return
            t0 = time.monotonic()
            line: dict[str, Any] = {
                "question_id": row["question_id"],
                "case_id": row["case_id"],
                "answer_sha": row.get("answer_sha"),
                "judge_model": args.model,
                "scores": None,
                "error": None,
            }
            log: Any = None
            try:
                completion = json.dumps({"sections": row["response"]["sections"]})
                state = TaskState(
                    model=ModelName("mas/answers"),
                    sample_id=str(row["case_id"]),
                    epoch=1,
                    input=row["question"],
                    messages=[],
                    output=ModelOutput.from_content("mas/answers", completion),
                    metadata={
                        "initial_prompt": row["question"],
                        "case_id": row["case_id"],
                    },
                )
                score = await scorer(
                    state, Target([json.dumps(row["rubric"], indent=2)])
                )
                line["scores"] = {k: float(v) for k, v in dict(score.value).items()}
                log = score.metadata
            except Exception as exc:
                line["error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
            line["elapsed_s"] = round(time.monotonic() - t0, 1)
            async with lock:
                with out.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(line) + "\n")
                if args.logs and log is not None:
                    with open(args.logs, "a", encoding="utf-8") as handle:
                        entry = {"question_id": row["question_id"], "meta": log}
                        handle.write(json.dumps(entry, default=_json_default) + "\n")
                finished += 1
                ok = "ok" if line["error"] is None else line["error"][:80]
                print(
                    f"sqav2_score: {finished}/{len(todo)} {row['question_id']} {ok}",
                    flush=True,
                )

    await asyncio.gather(*(one(r) for r in todo))
    left = len(todo) - finished
    if left:
        print(f"sqav2_score: stopped with {left} answers unscored", flush=True)
        return 3
    return 0


def main() -> int:
    os.umask(0o077)  # scores + judge logs quote the gated rubrics: private
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--logs")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, default=16, help="answers at once")
    ap.add_argument("--max-connections", type=int, default=64)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--reasoning-effort")
    ap.add_argument("--schema", choices=("auto", "on", "off"), default="auto")
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
