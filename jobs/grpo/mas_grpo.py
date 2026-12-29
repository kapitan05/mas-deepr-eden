"""GRPO on the real mas-deepr system (Manager -> Browser* -> Synthesizer).

TRL AsyncGRPO with a custom rollout loop: each rollout runs mas-deepr's
``run_pipeline`` with real MCP tools; every LLM request of every role goes
through ``mas_deepr_eden.grpo.bridge`` to TRL's versioned sampler, so all
roles' tokens are trained with one reward per rollout.

Reward (no judge needed): token F1 of the extracted ``FINAL ANSWER`` vs the
gold answer (+aliases) of MuSiQue/HotpotQA prompts. PROMPTS must be the RL
pool (``rl_prompts.jsonl``, built with ``--exclude prompts.jsonl``), not the
SFT pool. Memory = MEMORY (default ``folding``, as in SFT generation), so the
policy is trained on the same system it was distilled on and evaluated with.

No KL term: TRL 1.18.2 AsyncGRPO has no ``beta`` / reference model. The
objective is clipped-ratio GRPO only (epsilon 0.2), as in DAPO / Dr. GRPO;
it also saves a reference-model copy on a learner already at ~81 GiB.
Drift is bounded by the clip, lr 1e-6 and max_staleness.
Env: MODEL, VLLM_URL, PROMPTS, OUT, STATE, STEPS, N_LEARN, LR, MEMORY,
     MAS_MCP_SERVER_URL (+ mas-deepr MAS_* settings). Stdout: numbers only.
"""

import json
import os
import time
import uuid
from itertools import islice
from pathlib import Path
from typing import Any

import httpx
from accelerate.utils import ParallelismConfig
from datasets import Dataset
from mas_deepr.agents.topology import build_pipeline, run_pipeline
from mas_deepr.config import Settings
from mas_deepr.config.models import ModelSpec
from mas_deepr.evals.graders import best_f1, exact_match, extract_final_answer
from mas_deepr.llm import factory
from mas_deepr.memory import get_memory_strategy
from mas_deepr.telemetry import TelemetryTracker
from mas_deepr.telemetry.tracing import init_tracing, sample_rate_from_env
from openai import AsyncOpenAI
from transformers import TrainerCallback
from trl import AsyncGRPOConfig, AsyncGRPOTrainer
from trl.trainer.async_grpo_trainer import AsyncRolloutLoop, Rollout

from mas_deepr_eden.grpo.bridge import TokenBridgeTransport, collect_turns
from mas_deepr_eden.obs.live import enabled as live_enabled
from mas_deepr_eden.obs.live import project_name
from mas_deepr_eden.sft import mcp_patch

SHOWN = ("perf/", "tools/", "completions/", "rollout/", "reward", "sample/stal")


def load_items(path: str, n: int) -> Dataset:
    """Short-form prompts with gold answers (musique / hotpotqa)."""
    rows = []
    with Path(path).open() as handle:
        for line in handle:
            item = json.loads(line)
            if item.get("answer") and item["source"] in (
                "musique",
                "hotpotqa",
                "2wiki",
                "bioasq",
            ):
                rows.append(item)
    return Dataset.from_list(
        [
            {
                "prompt": [{"role": "user", "content": r["prompt"]}],
                "answer": r["answer"],
                "aliases": r.get("answer_aliases") or [],
            }
            for r in islice(rows, n)
        ]
    )


def f1_reward(
    completions: list[Any], answer: list[str], aliases: list[list[str]], **_: Any
) -> list[float]:
    f1s, ems = [], []
    for completion, gold, alts in zip(completions, answer, aliases, strict=True):
        pred = extract_final_answer(
            (completion[-1]["content"] if completion else "") or ""
        )
        f1s.append(best_f1(pred, gold, alts))
        ems.append(float(exact_match(pred, gold, alts)))
    n = len(f1s)
    print(f"GRPO_REWARD n={n} f1={sum(f1s) / n:.3f} em={sum(ems) / n:.3f}", flush=True)
    return f1s


class MasRolloutLoop(AsyncRolloutLoop):
    """One rollout = one full mas-deepr pipeline run on the policy."""

    async def setup(self) -> None:
        await super().setup()
        state = Path(os.environ["STATE"])
        state.mkdir(parents=True, exist_ok=True)
        self.requests = (state / "requests.jsonl").open("a")

        def log_request(row: dict[str, Any]) -> None:
            self.requests.write(json.dumps(row) + "\n")

        mcp_patch.apply()
        enable_thinking = os.environ.get("THINKING", "0").lower() in (
            "1",
            "true",
            "yes",
        )
        chat_template_path = os.environ.get("CHAT_TEMPLATE") or None
        chat_template = (
            Path(chat_template_path).read_text(encoding="utf-8")
            if chat_template_path
            else None
        )
        transport = TokenBridgeTransport(
            self.tokenizer,
            self.generate_one_turn,
            log_request,
            enable_thinking=enable_thinking,
            chat_template=chat_template,
        )
        # Weave traces (sampled questions) from this rollout process.
        init_tracing(f"{project_name()}-traces", sample_rate=sample_rate_from_env(0.02))

        def bridged(*, api_key: str, base_url: str | None, settings: Any) -> Any:
            return AsyncOpenAI(
                api_key="bridge",
                base_url="http://bridge/v1",
                max_retries=0,
                http_client=httpx.AsyncClient(
                    transport=transport, timeout=httpx.Timeout(180.0)
                ),
            )

        factory._build_async_client = bridged  # spawned process: ours alone
        settings = Settings()
        spec = ModelSpec(
            key="policy",
            model_id=self.model_name,
            family="qwen3",
            self_hosted=True,
            supports_code_exec=False,  # run_python is not sandboxed (ledger R3)
            final_turn_keeps_tools=True,  # one training row per Browser run
        )
        tracker = TelemetryTracker(state / "telemetry.jsonl", run_id="grpo", phase="rl")
        self.pipeline = build_pipeline(spec=spec, settings=settings, tracker=tracker)
        self.max_tool_calls = settings.max_tool_calls_per_query
        self.memory = os.environ.get("MEMORY", "folding")
        get_memory_strategy(self.memory)  # fail fast on an unknown key
        self.trace = (state / "rollouts.jsonl").open("a")

    async def close(self) -> None:
        self.trace.close()
        self.requests.close()
        await super().close()

    async def generate_one(
        self, prompt: list[dict[str, Any]], tools: list[Any], group_id: int = 0
    ) -> Rollout:
        question = prompt[-1]["content"]
        start = time.monotonic()
        question_id = f"g{group_id}-{uuid.uuid4().hex[:8]}"
        with collect_turns() as turns:
            result = await run_pipeline(
                self.pipeline,
                question,
                question_id=question_id,
                max_tool_calls_per_query=self.max_tool_calls,
                # fresh per rollout: strategies keep per-question state
                memory=get_memory_strategy(self.memory),
            )
        completion = [{"role": "assistant", "content": result.final_answer}]
        ids = [t for turn in turns for t in turn.output_ids]
        self.trace.write(
            json.dumps(
                {
                    "group": group_id,
                    "turns": len(turns),
                    "sampled_tokens": len(ids),
                    "max_prompt_tokens": max(
                        (len(t.prompt_ids) for t in turns), default=0
                    ),
                    "sub_questions": len(result.sub_questions),
                    "memory": result.memory_strategy,
                    "seconds": round(time.monotonic() - start, 1),
                    "answer": extract_final_answer(result.final_answer or ""),
                }
            )
            + "\n"
        )
        self.trace.flush()
        return Rollout(completion, ids, list(turns))


class MasGRPOTrainer(AsyncGRPOTrainer):
    loop_cls = MasRolloutLoop


class StepTime(TrainerCallback):
    def __init__(self) -> None:
        self.last = time.time()

    def on_step_end(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        import torch

        now = time.time()
        print(
            f"GRPO_STEP step={state.global_step} wall_s={now - self.last:.0f} "
            f"alloc_peak_gib={torch.cuda.max_memory_allocated() / 2**30:.1f}",
            flush=True,
        )
        self.last = now


def main() -> None:
    n_learn, steps = int(os.environ["N_LEARN"]), int(os.environ["STEPS"])
    parallel = ParallelismConfig(dp_replicate_size=1, dp_shard_size=n_learn)
    config = AsyncGRPOConfig(
        output_dir=os.environ["OUT"],
        max_steps=steps,
        per_device_train_batch_size=8,
        num_generations=4,
        max_completion_length=int(
            os.environ.get("MAX_COMPLETION_LEN", "4096")
        ),  # per LLM request
        vllm_server_base_url=os.environ["VLLM_URL"],
        weight_sync_steps=1,
        max_staleness=4,
        epsilon=0.2,  # explicit: the only regulariser (no KL, see docstring)
        max_concurrent_rollouts=16,
        learning_rate=float(os.environ.get("LR", "1e-6")),
        gradient_checkpointing=True,
        bf16=True,
        logging_steps=1,
        save_strategy="no",
        report_to="wandb" if live_enabled() else "none",
        run_name=f"grpo-{os.environ.get('SLURM_JOB_ID', 'local')}",
        parallelism_config=parallel,
    )
    trainer = MasGRPOTrainer(
        model=os.environ["MODEL"],
        reward_funcs=f1_reward,
        args=config,
        train_dataset=load_items(os.environ["PROMPTS"], 512),
        callbacks=[StepTime()],
    )
    trainer.train()
    if int(os.environ.get("RANK", "0")) != 0:
        return
    state = Path(os.environ["STATE"])
    (state / "metrics.json").write_text(json.dumps(trainer.state.log_history))
    for entry in trainer.state.log_history:
        shown = {
            k: round(v, 3)
            for k, v in entry.items()
            if k.startswith(SHOWN) and isinstance(v, int | float)
        }
        print("GRPO_LOG", json.dumps(shown), flush=True)
    print("GRPO_OK" if trainer.state.global_step >= steps else "GRPO_FAIL", flush=True)


if __name__ == "__main__":
    main()
