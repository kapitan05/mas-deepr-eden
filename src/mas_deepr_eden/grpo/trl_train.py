"""Production GRPO on TRL ``AsyncGRPOTrainer`` (Milestone 3.4).

One rollout = one full mas-deepr multi-agent run (Manager, Browsers,
Synthesizer) on the policy served by vLLM; every sampled token of every role
is trained on, with the rollout's group-normalized advantage (TRL: one global
token-mean loss, so long Browser turns are not outweighed by short Manager
turns). Rewards: ``PhasedRewardEngine`` (Stage 1 verifiable short-form;
Stage 2 rubric judge + evolving rubrics).

Launched by ``jobs/grpo/train_grpo.sh`` (learner node) as
``accelerate launch -m mas_deepr_eden.grpo.trl_train``; all settings come
from ``GRPO_*`` env vars (``runner_core.RunnerConfig``), read again in the
spawned rollout process.

Exit codes: 0 = ``max_steps`` reached (``TRAIN_DONE`` written), 75 = stopped
early on request (the wrapper's STOP file, i.e. the job is ending): resume
from the newest checkpoint next time. Anything else raises.

Resume: the newest checkpoint with ``trainer_state.json`` AND
``rollout_state.json`` (TRL's prompt position + policy version). At train
start TRL syncs the loaded weights to vLLM before the first rollout, so a
fresh vLLM server (started from the base/SFT weights) never serves stale
weights.
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from transformers import TrainerCallback
from trl import AsyncGRPOConfig, AsyncGRPOTrainer
from trl.trainer.async_grpo_trainer import AsyncRolloutLoop, Rollout

from mas_deepr_eden.grpo.rewards import RolloutInfo
from mas_deepr_eden.grpo.rollout_adapter import MasRolloutAdapter
from mas_deepr_eden.grpo.runner_core import (
    EXIT_STOPPED,
    GrpoUnhealthy,
    MasReward,
    RolloutHealth,
    RunnerConfig,
    async_grpo_kwargs,
    completion_message,
    judge_rollout,
    load_rows,
    masked_turn,
    resumable_checkpoints,
    row_item,
    trained_steps,
    write_json_atomic,
)
from mas_deepr_eden.profiles import load_profile

REPO_ROOT = Path(os.environ.get("CODE") or Path(__file__).resolve().parents[3])


class MasRolloutLoop(AsyncRolloutLoop):
    """Runs in TRL's spawned rollout process; settings from ``GRPO_*`` env."""

    async def setup(self) -> None:
        await super().setup()
        self.cfg = RunnerConfig.from_env()
        profile = load_profile(self.cfg.profile)
        self.stop_ids = set(self.eos_token_ids)
        self.health = RolloutHealth(
            window=self.cfg.health_window,
            min_rollouts=self.cfg.health_min_rollouts,
            max_error_frac=self.cfg.max_error_frac,
            max_cut_frac=self.cfg.max_cut_frac,
        )
        reward = self.reward_funcs[0]
        if not isinstance(reward, MasReward):
            raise TypeError("MasRolloutLoop needs MasReward as its reward function")
        self.adapter = MasRolloutAdapter(
            profile=profile,
            tokenizer=self.tokenizer,
            sampler=self.generate_one_turn,
            reward_engine=reward.engine(),
            state_dir=self.cfg.out_dir,
            repo_root=REPO_ROOT,
            max_concurrent_rollouts=self.cfg.max_concurrent_rollouts,
            memory=self.cfg.memory,
            rollout_timeout_s=self.cfg.rollout_timeout_s,
            http_timeout_s=self.cfg.http_timeout_s,
        )
        self.health_log = self.cfg.out_dir / "health.jsonl"

    async def generate_one(
        self,
        prompt: list[dict[str, Any]],
        tools: list[Callable[..., Any]],
        group_id: int = 0,
    ) -> Rollout:
        # Never raise for one bad rollout: TRL ends the whole run on any
        # exception from generate_one. Only RolloutHealth may stop the run.
        item = row_item(prompt)
        try:
            res = await self.adapter.run_one(item, group_id=group_id)
            turns: list[Any] = list(res.turns)
            info, error = res.rollout_info, res.error
        except Exception as exc:  # run_one already catches pipeline errors
            turns, error = [], f"{type(exc).__name__}: {exc}"
            info = RolloutInfo(final_answer="", error=error)
        verdict = judge_rollout(
            error=error,
            turn_outputs=[t.output_ids for t in turns],
            stop_ids=self.stop_ids,
            cut_policy=self.cfg.cut_policy,
        )
        if not verdict.trainable:
            turns = [masked_turn(t) for t in turns]
        for key, hit in (
            ("mas/error_frac", verdict.reason == "error"),
            ("mas/cut_frac", verdict.cut_turns > 0),
            ("mas/untrained_frac", not verdict.trainable),
        ):
            self._rates[key][0] += float(hit)
            self._rates[key][1] += 1
        self._rates["mas/turns_mean"][0] += verdict.turns
        self._rates["mas/turns_mean"][1] += 1
        reason = self.health.add(verdict)
        if reason:
            with self.health_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"t": time.time(), "fatal": reason}) + "\n")
            raise GrpoUnhealthy(reason)
        return Rollout(
            completion=[completion_message(info, verdict)],
            completion_ids=[tok for t in turns for tok in t.output_ids],
            turns=turns,
            tool_call_count=info.browser_tool_calls,
            tool_failure_count=info.invalid_tool_calls,
        )


class MasGRPOTrainer(AsyncGRPOTrainer):
    loop_cls = MasRolloutLoop


class StopFileCallback(TrainerCallback):
    """Stop (and save) at the next step end once the wrapper's STOP file
    exists; all ranks agree via an all-reduce, or a save would deadlock."""

    def __init__(
        self, trainer_ref: list[Any], stop_file: Path | None, save: bool
    ) -> None:
        self.trainer_ref = trainer_ref
        self.stop_file = stop_file
        self.save = save
        self.stopped = False

    def on_step_end(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        if self.stop_file is None:
            return
        acc = self.trainer_ref[0].accelerator
        flag = torch.tensor(int(self.stop_file.exists()), device=acc.device)
        if int(acc.reduce(flag, reduction="sum").item()) > 0:
            self.stopped = True
            control.should_training_stop = True
            if self.save:
                control.should_save = True


class JsonlLogCallback(TrainerCallback):
    """Every TRL log row -> out_dir/step_metrics.jsonl; status.json each step."""

    def __init__(self, out_dir: Path, max_steps: int) -> None:
        self.out_dir = out_dir
        self.max_steps = max_steps
        self.t_last = time.time()

    def on_log(
        self, args: Any, state: Any, control: Any, logs: Any = None, **_: Any
    ) -> None:
        if not state.is_world_process_zero or not logs:
            return
        row: dict[str, Any] = {"step": state.global_step, "t": round(time.time(), 1)}
        row.update({k: v for k, v in logs.items() if isinstance(v, (int, float, str))})
        if torch.cuda.is_available():
            row["gpu/peak_alloc_gib"] = round(
                torch.cuda.max_memory_allocated() / 2**30, 2
            )
        with (self.out_dir / "step_metrics.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def on_step_end(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        if not state.is_world_process_zero:
            return
        now = time.time()
        write_json_atomic(
            self.out_dir / "status.json",
            {
                "step": state.global_step,
                "max_steps": self.max_steps,
                "step_s": round(now - self.t_last, 1),
                "updated": round(now, 1),
            },
        )
        self.t_last = now


def _parallelism(cfg: RunnerConfig) -> Any:
    # fsdp2_offload: FSDP2 comes from the accelerate config file instead
    if cfg.memory_mode == "fsdp2_offload" or cfg.n_learners <= 1:
        return None
    from accelerate.utils import ParallelismConfig

    return ParallelismConfig(
        dp_replicate_size=1, dp_shard_size=cfg.n_learners, tp_size=1, cp_size=1
    )


def _peft(cfg: RunnerConfig) -> Any:
    if cfg.memory_mode != "lora":
        return None
    from peft import LoraConfig

    return LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.0,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )


def main() -> int:
    cfg = RunnerConfig.from_env()
    profile = load_profile(cfg.profile)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    is_main = int(os.environ.get("RANK", "0")) == 0
    done_file = cfg.out_dir / "TRAIN_DONE"

    if trained_steps(cfg.out_dir) >= cfg.max_steps:
        if is_main:
            write_json_atomic(done_file, {"step": trained_steps(cfg.out_dir)})
        print(f"GRPO already at max_steps={cfg.max_steps}", flush=True)
        return 0

    rows = load_rows(cfg.prompts, limit=cfg.prompt_limit)
    kwargs = async_grpo_kwargs(
        cfg, profile, {f.name for f in dataclasses.fields(AsyncGRPOConfig)}
    )
    parallel = _parallelism(cfg)
    if parallel is not None:
        kwargs["parallelism_config"] = parallel
    args = AsyncGRPOConfig(**kwargs)

    reward = MasReward(
        stage=cfg.stage,
        state_dir=cfg.out_dir,
        cut_policy=cfg.cut_policy,
        judge_model=cfg.judge_model,
        judge_base_url=cfg.judge_base_url,
        judge_api_key_env=cfg.judge_api_key_env,
    )
    trainer_ref: list[Any] = []
    stop_cb = StopFileCallback(trainer_ref, cfg.stop_file, cfg.save_on_stop)
    t_kwargs: dict[str, Any] = {
        "model": cfg.model,
        "reward_funcs": [reward],
        "args": args,
        "train_dataset": Dataset.from_list(rows),
        "callbacks": [stop_cb, JsonlLogCallback(cfg.out_dir, cfg.max_steps)],
    }
    peft_cfg = _peft(cfg)
    if peft_cfg is not None:
        t_kwargs["peft_config"] = peft_cfg
    trainer = MasGRPOTrainer(**t_kwargs)
    trainer_ref.append(trainer)

    ckpts = resumable_checkpoints(cfg.out_dir)
    resume = str(ckpts[0]) if ckpts else None
    if is_main:
        print(
            "GRPO start "
            + json.dumps(
                {
                    "run": cfg.run,
                    "model": cfg.model,
                    "resume": resume,
                    "prompts": len(rows),
                    "max_steps": cfg.max_steps,
                    "memory_mode": cfg.memory_mode,
                    "sampling": cfg.sampling(profile),
                }
            ),
            flush=True,
        )
        write_json_atomic(
            cfg.out_dir / "run_config.json",
            {
                "config": json.loads(cfg.model_dump_json()),
                "trl_args": {
                    k: v for k, v in kwargs.items() if k != "parallelism_config"
                },
                "resume": resume,
            },
        )
    trainer.train(resume_from_checkpoint=resume)
    step = int(trainer.state.global_step)
    if stop_cb.stopped and step < cfg.max_steps:
        print(f"GRPO stopped on request at step {step}", flush=True)
        return EXIT_STOPPED
    trainer.save_model(str(cfg.out_dir / "final_model"))
    if is_main:
        write_json_atomic(done_file, {"step": step, "t": round(time.time(), 1)})
        print(f"GRPO done at step {step}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
