"""Real-call probe of the stage-2 judge: evolving-rubric writing (+ cost).

User decision 2026-12-28 #7: stage-2 judge gemini-3.1-flash-lite via the
OpenAI-compatible Gemini endpoint; test rubric writing with a real call
before any GPU time. Prints counts, rubric titles, tokens and cost only (the
key stays in the env: GEMINI_API_KEY).

    uv run python tools/grpo/judge_probe.py [--model M] [--base-url U]
Exit 0: rubrics written and parsed through the engine path; 1 otherwise.
"""

import argparse
import asyncio
import json
import sys

from mas_deepr_eden.grpo.rewards import (
    INSTANCE_WISE_RUBRIC_GENERATION_PROMPT,
    JudgeConfig,
    OpenAIJudgeClient,
    PhasedRewardEngine,
    RewardConfig,
    extract_json_object,
)
from mas_deepr_eden.sft.schema import PromptItem

QUESTION = (
    "What are the main mechanisms by which retrieval-augmented generation "
    "reduces hallucination in large language models, and what are its limits?"
)
RESPONSES = [
    "RAG grounds answers in retrieved passages, so the model copies facts "
    "instead of recalling them [1]. Limits: bad retrieval passes wrong "
    "context, and models still ignore context sometimes [2].",
    "Retrieval adds external evidence at inference time. It lowers "
    "hallucination on knowledge-heavy QA but not on reasoning errors.",
    "It reduces hallucination by citing sources. Limits include latency.",
]


async def main_async(model: str, base_url: str) -> int:
    judge = OpenAIJudgeClient(
        JudgeConfig(model=model, base_url=base_url, api_key_env="GEMINI_API_KEY")
    )
    item = PromptItem(
        question_id="probe-1", source="probe", prompt=QUESTION, kind="long_form"
    )
    user = f"## Question\n{QUESTION}\n\n## Existing Rubrics\n(none)\n\n" + "\n\n".join(
        f"### Response {i + 1}\n{r}" for i, r in enumerate(RESPONSES)
    )
    raw = await judge.complete(
        system_prompt=INSTANCE_WISE_RUBRIC_GENERATION_PROMPT, user_prompt=user
    )
    obj = extract_json_object(raw)
    direct_ok = isinstance(obj, dict) and bool(obj.get("positive_rubrics"))
    engine = PhasedRewardEngine(RewardConfig(stage="stage2"), judge=judge)
    pos, neg = await engine._generate_evolving_rubrics(item, RESPONSES)
    report = {
        "model": model,
        "direct_call_parsed": direct_ok,
        "engine_positive": len(pos),
        "engine_negative": len(neg),
        "titles": [
            str(r.get("title") or r.get("description", ""))[:80] for r in pos + neg
        ],
        "telemetry": judge.telemetry.snapshot(),
    }
    print(json.dumps(report, indent=1))
    return 0 if direct_ok and pos else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--model", default="gemini-3.1-flash-lite")
    ap.add_argument(
        "--base-url",
        default="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    a = ap.parse_args()
    return asyncio.run(main_async(a.model, a.base_url))


if __name__ == "__main__":
    sys.exit(main())
