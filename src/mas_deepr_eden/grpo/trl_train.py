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
    JudgeCostCap,
    MasReward,
    RolloutHealth,
    RunnerConfig,
    apply_learning_rate,
    async_grpo_kwargs,
    completion_message,
    cost_capped,
    judge_rollout,
    load_rows,
    masked_turn,
    resumable_checkpoints,
    row_item,
    trained_steps,
    write_json_atomic,
)
from mas_deepr_eden.grpo.segment import (
    SegmentStartCallback,
    rollout_position,
    segment_position,
)
from mas_deepr_eden.profiles import load_profile

REPO_ROOT = Path(os.environ.get("CODE") or Path(__file__).resolve().parents[3])


class MasRolloutLoop(AsyncRolloutLoop):
    """Runs in TRL's spawned rollout process; settings from ``GRPO_*`` env."""

    async def _init_kv_cap(self) -> None:
        """TRL's start (KV tokens / max_model_len), raised to initial_concurrency
        (never above max_concurrent_rollouts); TRL's control loop then grows or
        cuts it from the server's KV usage as before."""
        await super()._init_kv_cap()
        start = RunnerConfig.from_env().initial_concurrency
        if start:
            cap = min(start, self.config.max_concurrent_rollouts)
            self._kv_cap = max(int(getattr(self, "_kv_cap", 1)), cap)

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
        self.reward_engine = reward.engine()
        self.cost_cap = JudgeCostCap(self.cfg.cost_ledger, self.cfg.max_judge_cost_usd)
        self.cost_tripped = False

    def _check_cost(self) -> None:
        """Past the judge cost cap: marker + STOP file (the trainer saves and
        stops at the next step end; main() then finishes the run there)."""
        if self.cfg.max_judge_cost_usd is None and self.cfg.cost_ledger is None:
            return
        if (
            self.cost_cap.update(_judge_cost(self.reward_engine))
            and not self.cost_tripped
        ):
            self.cost_tripped = True
            self.cost_cap.trip(self.cfg.out_dir)
            if self.cfg.stop_file is not None:
                self.cfg.stop_file.touch()
            print(
                f"GRPO judge cost ${self.cost_cap.total:.2f} > cap "
                f"${self.cost_cap.cap}: stopping",
                flush=True,
            )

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
        self._check_cost()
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


def _judge_cost(engine: Any) -> float:
    judge = getattr(engine, "judge", None)
    telemetry = getattr(judge, "telemetry", None)
    return float(getattr(telemetry, "cost_usd", 0.0) or 0.0)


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


class LrOverrideCallback(TrainerCallback):
    """The configured learning rate wins over the one a resumed checkpoint
    brings back (HF Trainer loads optimizer + scheduler state before
    ``on_train_begin``); the change is printed and logged to lr_changes.jsonl."""

    def __init__(self, trainer_ref: list[Any], lr: float, out_dir: Path) -> None:
        self.trainer_ref = trainer_ref
        self.lr = lr
        self.out_dir = out_dir

    def on_train_begin(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        tr = self.trainer_ref[0]
        old = apply_learning_rate(tr.optimizer, tr.lr_scheduler, self.lr)
        if old and state.is_world_process_zero:
            rec = {
                "t": round(time.time(), 1),
                "step": int(state.global_step),
                "old": old,
                "new": self.lr,
            }
            print("GRPO learning rate override " + json.dumps(rec), flush=True)
            with (self.out_dir / "lr_changes.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")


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


def save_eval_snapshot(trainer: Any, out: Path, lora: bool) -> None:
    """Evaluable bf16 HF weights of the current policy -> ``out`` (+ READY).

    Collective: every rank must call it. Full-weight modes gather the full
    state dict on rank 0 (FSDP2 shards otherwise; ``save_model`` would write
    shard dirs under a sharded state-dict type). LoRA (single learner): the
    adapter is merged out of place, so training continues unchanged. Written
    with ``save_torch_state_dict`` + config/tokenizer (no PEFT/FSDP-aware
    ``save_pretrained`` path), then renamed into place.
    """
    import copy
    import shutil

    from huggingface_hub import save_torch_state_dict

    acc = trainer.accelerator
    model: Any = acc.unwrap_model(trainer.model)
    if lora:
        state = _merged_lora_state(model) if acc.is_main_process else {}
        base: Any = model.get_base_model()
    else:
        state = acc.get_state_dict(trainer.model)
        base = model
    if acc.is_main_process:
        tmp = out.with_name(out.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        bf16 = {
            k: (v.to(torch.bfloat16) if v.is_floating_point() else v)
            .detach()
            .cpu()
            .contiguous()
            for k, v in state.items()
        }
        save_torch_state_dict(bf16, tmp, max_shard_size="5GB")
        config = copy.deepcopy(base.config)
        config.dtype = torch.bfloat16
        config.save_pretrained(tmp)
        if getattr(base, "generation_config", None) is not None:
            base.generation_config.save_pretrained(tmp)
        trainer.processing_class.save_pretrained(tmp)
        (tmp / "rollout_state.json").write_text(json.dumps(rollout_position(trainer)))
        (tmp / "READY").write_text(f"{int(trainer.state.global_step)}\n")
        shutil.rmtree(out, ignore_errors=True)
        tmp.rename(out)
    acc.wait_for_everyone()


def _merged_lora_state(model: Any) -> dict[str, torch.Tensor]:
    """Base-model state dict with every LoRA delta added (out of place)."""
    from peft.tuners.lora import LoraLayer

    base = model.get_base_model()
    merged: dict[str, torch.Tensor] = {}
    lora_layers = {
        name: mod for name, mod in base.named_modules() if isinstance(mod, LoraLayer)
    }
    for name, tensor in base.state_dict().items():
        if "lora_" in name:
            continue
        key = name.replace(".base_layer.", ".")
        mod_name = name.rsplit(".base_layer.", 1)[0] if ".base_layer." in name else None
        if mod_name in lora_layers and name.endswith(".base_layer.weight"):
            mod = lora_layers[mod_name]
            delta = sum(
                (
                    mod.get_delta_weight(a)
                    for a in mod.active_adapters
                    if a in mod.lora_A
                ),
                torch.zeros_like(tensor),
            )
            tensor = tensor + delta.to(tensor.dtype)
        merged[key] = tensor.detach().cpu()
    return merged


class EvalExportCallback(TrainerCallback):
    """Every ``eval_every`` steps (on a checkpoint save) -> eval-export/step-N."""

    def __init__(self, trainer_ref: list[Any], out_dir: Path, every: int, lora: bool):
        self.trainer_ref = trainer_ref
        self.root = out_dir / "eval-export"
        self.every = every
        self.lora = lora

    def on_save(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        step = int(state.global_step)
        if (
            self.every <= 0
            or step % self.every
            or (self.root / f"step-{step}").exists()
        ):
            return
        save_eval_snapshot(self.trainer_ref[0], self.root / f"step-{step}", self.lora)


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
    capped_before = (
        cost_capped(cfg.out_dir, cfg.cost_ledger)
        or JudgeCostCap(cfg.cost_ledger, cfg.max_judge_cost_usd).exceeded
    )
    if capped_before and cfg.stop_file is not None:
        # restarted past the cap (job died before finishing): one step, then end
        print("GRPO judge cost cap reached earlier: resume, stop, finish", flush=True)
        cfg.stop_file.touch()

    ckpts = resumable_checkpoints(cfg.out_dir)
    resume = str(ckpts[0]) if ckpts else None
    seg_step, seg_prompt = 0, 0
    if resume is None and cfg.segment_from is not None:
        seg_step, seg_prompt = segment_position(cfg.segment_from)
        if is_main:
            print(
                f"GRPO segment restart: every checkpoint lost, weights of "
                f"{cfg.segment_from} (step {seg_step}, prompt {seg_prompt}); "
                "optimizer state fresh",
                flush=True,
            )
        if seg_step >= cfg.max_steps:  # the export is the final model already
            if is_main:
                write_json_atomic(done_file, {"step": seg_step, "segment": True})
            return 0

    rows = load_rows(cfg.prompts, limit=cfg.prompt_limit)
    kwargs = async_grpo_kwargs(
        cfg, profile, {f.name for f in dataclasses.fields(AsyncGRPOConfig)}
    )
    # FSDP2 (n_learners > 1) comes from the accelerate config file
    # (grpo_accelerate_args -> runner_core.fsdp2_accelerate_yaml)
    args = AsyncGRPOConfig(**kwargs)

    reward = MasReward(
        stage=cfg.stage,
        state_dir=cfg.out_dir,
        cut_policy=cfg.cut_policy,
        judge_model=cfg.judge_model,
        judge_base_url=cfg.judge_base_url,
        judge_api_key_env=cfg.judge_api_key_env,
        rubric_scoring=cfg.rubric_scoring,
        rubric_combine=cfg.rubric_combine,
    )
    trainer_ref: list[Any] = []
    stop_cb = StopFileCallback(trainer_ref, cfg.stop_file, cfg.save_on_stop)
    t_kwargs: dict[str, Any] = {
        "model": cfg.model,
        "reward_funcs": [reward],
        "args": args,
        "train_dataset": Dataset.from_list(rows),
        "callbacks": [
            # first: before TRL's own train-begin callback starts the rollouts
            SegmentStartCallback(trainer_ref, seg_step, seg_prompt),
            LrOverrideCallback(trainer_ref, cfg.learning_rate, cfg.out_dir),
            stop_cb,
            JsonlLogCallback(cfg.out_dir, cfg.max_steps),
            EvalExportCallback(
                trainer_ref, cfg.out_dir, cfg.eval_every, cfg.memory_mode == "lora"
            ),
        ],
    }
    peft_cfg = _peft(cfg)
    if peft_cfg is not None:
        t_kwargs["peft_config"] = peft_cfg
    trainer = MasGRPOTrainer(**t_kwargs)
    trainer_ref.append(trainer)

    if is_main:
        print(
            "GRPO start "
            + json.dumps(
                {
                    "run": cfg.run,
                    "model": cfg.model,
                    "resume": resume,
                    "segment_from": str(cfg.segment_from) if seg_step else None,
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
    capped = cost_capped(cfg.out_dir, cfg.cost_ledger)
    if stop_cb.stopped and step < cfg.max_steps and not capped:
        print(f"GRPO stopped on request at step {step}", flush=True)
        return EXIT_STOPPED
    save_eval_snapshot(trainer, cfg.out_dir / "final_model", cfg.memory_mode == "lora")
    if is_main:
        done: dict[str, Any] = {"step": step, "t": round(time.time(), 1)}
        if capped:
            done["reason"] = "judge_cost_cap"
        write_json_atomic(done_file, done)
        print(f"GRPO done at step {step}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
