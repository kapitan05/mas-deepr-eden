"""Milestone 2.4 — Patched TRL AsyncGRPOTrainer 8B memory & resume spike.

Tests Qwen/Qwen3-8B at 16k-class context on 2 learner GPUs across three
VRAM-control modes (selected via ``SPIKE_MODE``):
  - ``fsdp2_offload``: FSDP2 with CPU param offload (accelerate YAML) +
    ``token_budget`` + ``per_device_train_batch_size=1``
  - ``bnb8bit``: FSDP2 + ``optim="adamw_bnb_8bit"`` + ``token_budget``
  - ``lora``: PEFT LoRA (r=64, all-linear) + FSDP2 + ``token_budget``

Phase split (``SPIKE_PHASE``):
  - ``train``: runs steps ``0 -> STEPS_INITIAL`` (saving ``checkpoint-<k>``)
  - ``resume``: runs in a fresh process (against a freshly restarted vLLM
    server so no stale NCCL weight-transfer communicator persists), resuming
    from ``checkpoint-<k>`` up to ``STEPS_INITIAL + STEPS_RESUME`` and writing
    final consolidated weights (or CPU-merged LoRA weights) for ``compare.py``.
  - ``all``: single-process convenience mode when ``STEPS_RESUME=0``.

Dynamic TRL compatibility: inspects ``AsyncGRPOConfig`` fields so the same
script runs cleanly on ``trl>=1.20.0`` (with ``token_budget``, ``epsilon_high``,
``score_centering``, ``peft_config``) AND falls back cleanly on ``trl==1.18.2``.

Env:
  MODEL, VLLM_URL, PROMPTS, OUT, STATE, SPIKE_MODE, SPIKE_PHASE, N_LEARN,
  STEPS_INITIAL, STEPS_RESUME, MAX_COMPLETION_LEN, TOKEN_BUDGET, LR,
  USE_ACCELERATE_FSDP_YAML, WANDB_API_KEY, WANDB_PROJECT, OBS_WANDB.
Stdout: numeric step / memory / status lines only (no prompt/answer text).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
_ANSWER_RE = re.compile(r"####\s*(-?\d+)")


def extract_hash_int(text: str) -> str:
    m = _ANSWER_RE.search(text or "")
    return m.group(1).strip() if m else ""


def numeric_reward(completions: list[Any], answer: list[str], **_: Any) -> list[float]:
    scores: list[float] = []
    for comp, gold in zip(completions, answer, strict=True):
        if isinstance(comp, list) and comp:
            text = str(comp[-1].get("content") or "")
        else:
            text = str(comp or "")
        pred = extract_hash_int(text)
        # Small length shaping ensures non-zero reward variance even when
        # all completions miss the exact integer during a 3-step smoke.
        base = 1.0 if pred == str(gold).strip() else 0.0
        shaping = min(len(text), 4000) / 40000.0
        scores.append(round(base + shaping, 4))
    n = max(1, len(scores))
    exact = sum(s >= 1.0 for s in scores) / n
    print(
        f"SPIKE_REWARD n={len(scores)} mean={sum(scores) / n:.4f} exact={exact:.3f}",
        flush=True,
    )
    return scores


def load_spike_dataset(path: Path, limit: int = 64) -> Any:
    from datasets import Dataset

    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            rows.append(
                {
                    "prompt": [{"role": "user", "content": str(item["prompt"])}],
                    "answer": str(item.get("answer") or "0"),
                }
            )
            if len(rows) >= limit:
                break
    return Dataset.from_list(rows)


def build_async_grpo_kwargs(
    config_cls: Any,
    *,
    output_dir: str,
    max_steps: int,
    vllm_url: str,
    mode: str,
    max_completion_len: int,
    token_budget: int,
    lr: float,
    num_generations: int = 4,
    save_steps: int = 2,
    parallelism_config: Any = None,
    report_to: str = "none",
    run_name: str | None = None,
) -> dict[str, Any]:
    """Build AsyncGRPOConfig kwargs filtered to fields supported by installed TRL."""
    supported = {f.name for f in dataclasses.fields(config_cls)}
    raw: dict[str, Any] = {
        "output_dir": output_dir,
        "max_steps": max_steps,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "num_generations": num_generations,
        "max_completion_length": max_completion_len,
        "vllm_server_base_url": vllm_url,
        "weight_sync_steps": 1,
        "max_staleness": 2,
        "max_concurrent_rollouts": 8,
        "learning_rate": lr,
        "epsilon": 0.2,
        "epsilon_high": 0.28,
        "score_centering": False,
        "token_budget": token_budget,
        "gradient_checkpointing": True,
        "bf16": True,
        "logging_steps": 1,
        "save_strategy": "steps",
        "save_steps": save_steps,
        "save_total_limit": 2,
        "report_to": report_to,
    }
    if run_name:
        raw["run_name"] = run_name
    if mode == "bnb8bit":
        raw["optim"] = "adamw_bnb_8bit"
    if parallelism_config is not None:
        raw["parallelism_config"] = parallelism_config

    required = {"output_dir", "max_steps", "vllm_server_base_url"}
    if mode == "bnb8bit":
        required.add("optim")
    if parallelism_config is not None:
        required.add("parallelism_config")
    missing_req = sorted(k for k in required if k not in supported)
    if missing_req:
        raise ValueError(
            f"AsyncGRPOConfig missing required field(s) for mode={mode!r}: "
            f"{missing_req}"
        )

    dropped = sorted(k for k in raw if k not in supported)
    if dropped:
        logger.warning(
            "AsyncGRPOConfig (%s) does not support fields %s; dropping them",
            config_cls.__name__,
            dropped,
        )
        print(
            f"SPIKE_WARN dropped_config_fields={','.join(dropped)}",
            flush=True,
        )
    return {k: v for k, v in raw.items() if k in supported}


def latest_checkpoint(out_dir: Path) -> Path | None:
    ckpts = []
    if not out_dir.is_dir():
        return None
    for p in out_dir.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-"):
            tail = p.name.split("-", 1)[1]
            if tail.isdigit():
                ckpts.append((int(tail), p))
    return max(ckpts, key=lambda x: x[0])[1] if ckpts else None


def write_fsdp2_accelerate_yaml(
    path: Path, *, num_processes: int = 2, offload_params: bool = True
) -> Path:
    """Write an accelerate FSDP2 config YAML with optional CPU parameter offload.

    Uses ``FULL_STATE_DICT`` so ``trainer.save_model`` always emits consolidated
    HF safetensors directly loadable by ``jobs/diag/compare.py``.
    """
    content = (
        "compute_environment: LOCAL_MACHINE\n"
        "debug: false\n"
        "distributed_type: FSDP\n"
        "downcast_bf16: 'no'\n"
        "enable_cpu_affinity: false\n"
        "fsdp_config:\n"
        "  fsdp_activation_checkpointing: true\n"
        "  fsdp_auto_wrap_policy: TRANSFORMER_BASED_WRAP\n"
        f"  fsdp_cpu_ram_efficient_loading: {'true' if offload_params else 'false'}\n"
        f"  fsdp_offload_params: {'true' if offload_params else 'false'}\n"
        "  fsdp_reshard_after_forward: true\n"
        "  fsdp_state_dict_type: FULL_STATE_DICT\n"
        "  fsdp_version: 2\n"
        "machine_rank: 0\n"
        "main_training_function: main\n"
        "mixed_precision: bf16\n"
        "num_machines: 1\n"
        f"num_processes: {num_processes}\n"
        "rdzv_backend: static\n"
        "same_network: true\n"
        "use_cpu: false\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _build_peft_config(mode: str) -> Any:
    if mode != "lora":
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


def _wandb_enabled() -> bool:
    return bool(os.environ.get("WANDB_API_KEY")) and os.environ.get("OBS_WANDB") != "0"


def main() -> None:
    import inspect

    import torch
    from accelerate.utils import ParallelismConfig
    from transformers import TrainerCallback
    from trl import AsyncGRPOConfig, AsyncGRPOTrainer

    mode = os.environ.get("SPIKE_MODE", "fsdp2_offload")
    phase = os.environ.get("SPIKE_PHASE", "train")  # train | resume | all
    model_id = os.environ["MODEL"]
    vllm_url = os.environ["VLLM_URL"]
    prompts_path = Path(os.environ["PROMPTS"])
    out_dir = Path(os.environ["OUT"])
    state_dir = Path(os.environ["STATE"])
    state_dir.mkdir(parents=True, exist_ok=True)

    n_learn = int(os.environ.get("N_LEARN", "2"))
    steps_initial = int(os.environ.get("STEPS_INITIAL", "3"))
    steps_resume = int(os.environ.get("STEPS_RESUME", "2"))
    max_completion_len = int(os.environ.get("MAX_COMPLETION_LEN", "2048"))
    token_budget = int(os.environ.get("TOKEN_BUDGET", "16384"))
    lr = float(os.environ.get("LR", "1e-5"))
    use_accel_fsdp = os.environ.get("USE_ACCELERATE_FSDP_YAML", "0") == "1"
    job = os.environ.get("SLURM_JOB_ID", "manual")

    class StepMonitor(TrainerCallback):
        def __init__(self) -> None:
            self.last = time.time()
            self.peak_alloc_gib = 0.0
            self.peak_reserved_gib = 0.0

        def on_step_end(self, args: Any, state: Any, control: Any, **_: Any) -> None:
            now = time.time()
            gib = 1024**3
            alloc = torch.cuda.max_memory_allocated() / gib
            reserved = torch.cuda.max_memory_reserved() / gib
            self.peak_alloc_gib = max(self.peak_alloc_gib, alloc)
            self.peak_reserved_gib = max(self.peak_reserved_gib, reserved)
            rank_s = os.environ.get("RANK", "0")
            print(
                f"SPIKE_STEP mode={mode} phase={phase} rank={rank_s} "
                f"step={state.global_step} wall_s={now - self.last:.1f} "
                f"alloc_peak_gib={alloc:.2f} reserved_peak_gib={reserved:.2f}",
                flush=True,
            )
            self.last = now

    parallel = (
        None
        if use_accel_fsdp or n_learn <= 1
        else ParallelismConfig(
            dp_replicate_size=1, dp_shard_size=n_learn, tp_size=1, cp_size=1
        )
    )
    peft_cfg = _build_peft_config(mode)
    trainer_sig = inspect.signature(AsyncGRPOTrainer.__init__)
    if peft_cfg is not None and "peft_config" not in trainer_sig.parameters:
        raise RuntimeError(
            "Installed TRL AsyncGRPOTrainer does not support peft_config; "
            "upgrade to trl>=1.20.0"
        )

    dataset = load_spike_dataset(prompts_path, limit=64)
    report_to = "wandb" if _wandb_enabled() else "none"
    target_steps = steps_initial + steps_resume if phase == "resume" else steps_initial
    monitor = StepMonitor()
    cfg_kwargs = build_async_grpo_kwargs(
        AsyncGRPOConfig,
        output_dir=str(out_dir),
        max_steps=target_steps,
        vllm_url=vllm_url,
        mode=mode,
        max_completion_len=max_completion_len,
        token_budget=token_budget,
        lr=lr,
        save_steps=max(1, steps_initial - 1),
        parallelism_config=parallel,
        report_to=report_to,
        run_name=f"spike-trl-{mode}-{phase}-{job}",
    )
    t_kwargs: dict[str, Any] = {
        "model": model_id,
        "reward_funcs": numeric_reward,
        "args": AsyncGRPOConfig(**cfg_kwargs),
        "train_dataset": dataset,
        "callbacks": [monitor],
    }
    if peft_cfg is not None:
        t_kwargs["peft_config"] = peft_cfg
    trainer = AsyncGRPOTrainer(**t_kwargs)

    resume_ckpt: Path | None = None
    if phase == "resume":
        resume_ckpt = latest_checkpoint(out_dir)
        if resume_ckpt is None:
            raise RuntimeError(
                f"phase=resume requested but no checkpoint-* in {out_dir}"
            )
        t0 = time.time()
        trainer.train(resume_from_checkpoint=str(resume_ckpt))
        wall_s = time.time() - t0
    else:
        t0 = time.time()
        trainer.train()
        wall_s = time.time() - t0

    ok = trainer.state.global_step >= target_steps
    ckpt_after = latest_checkpoint(out_dir)

    save_final = phase in ("resume", "all") or steps_resume == 0
    final_dir = out_dir / "final"
    if save_final:
        trainer.save_model(str(final_dir))

    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        compare_ref: Path | None = None
        if save_final:
            trainer.processing_class.save_pretrained(str(final_dir))
            compare_ref = final_dir
            if mode == "lora":
                from peft import PeftModel
                from transformers import AutoModelForCausalLM

                merged_dir = out_dir / "final_merged"
                base = AutoModelForCausalLM.from_pretrained(
                    model_id, dtype=torch.bfloat16, device_map="cpu"
                )
                merged = PeftModel.from_pretrained(
                    base, str(final_dir)
                ).merge_and_unload()
                merged.save_pretrained(str(merged_dir))
                trainer.processing_class.save_pretrained(str(merged_dir))
                compare_ref = merged_dir

        result_path = state_dir / f"result-{mode}.json"
        existing: dict[str, Any] = (
            json.loads(result_path.read_text(encoding="utf-8"))
            if result_path.is_file()
            else {"mode": mode}
        )
        existing[f"{phase}_ok"] = ok
        existing[f"{phase}_steps"] = trainer.state.global_step
        existing[f"{phase}_wall_s"] = round(wall_s, 1)
        existing["peak_alloc_gib"] = round(
            max(float(existing.get("peak_alloc_gib", 0.0)), monitor.peak_alloc_gib), 2
        )
        existing["peak_reserved_gib"] = round(
            max(
                float(existing.get("peak_reserved_gib", 0.0)),
                monitor.peak_reserved_gib,
            ),
            2,
        )
        sync_times = [
            float(v)
            for entry in getattr(trainer.state, "log_history", ()) or ()
            if isinstance(entry, dict)
            for k, v in entry.items()
            if "weight_sync" in k.lower() and isinstance(v, int | float)
        ]
        if sync_times:
            prev_s = float(existing.get("sync_seconds") or 0.0)
            existing["sync_seconds"] = round(max(prev_s, max(sync_times)), 3)
        existing["checkpoint_found"] = str(ckpt_after) if ckpt_after else None
        if resume_ckpt is not None:
            existing["resumed_from"] = str(resume_ckpt)
        if compare_ref is not None:
            existing["compare_ref"] = str(compare_ref)
        result_path.write_text(json.dumps(existing, indent=1) + "\n", encoding="utf-8")
        print(f"SPIKE_RESULT {json.dumps(existing)}", flush=True)
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
