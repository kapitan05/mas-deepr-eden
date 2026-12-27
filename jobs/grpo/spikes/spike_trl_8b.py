"""Milestone 2.4 — Patched TRL AsyncGRPOTrainer 8B memory & resume spike.

Tests Qwen/Qwen3-8B at 16k-class context on 2 learner GPUs across three
VRAM-control modes (selected via ``SPIKE_MODE``):
  - ``fsdp2_offload``: FSDP2 with CPU param offload (accelerate YAML) +
    ``token_budget`` + ``per_device_train_batch_size=1``
  - ``bnb8bit``: FSDP2 + ``optim="adamw_bnb_8bit"`` + ``token_budget``
  - ``lora``: PEFT LoRA (r=64, all-linear) + FSDP2 + ``token_budget``

Dynamic TRL compatibility: inspects ``AsyncGRPOConfig`` fields so the same
script runs cleanly on ``trl>=1.20.0`` (with ``token_budget``, ``epsilon_high``,
``score_centering``, ``peft_config``) AND falls back cleanly on ``trl==1.18.2``.

Also verifies checkpoint save (``save_strategy="steps"``, ``save_steps=2``) and
resume (``resume_from_checkpoint``) before saving final weights for
``jobs/diag/compare.py``.

Env:
  MODEL, VLLM_URL, PROMPTS, OUT, STATE, SPIKE_MODE, N_LEARN, STEPS_INITIAL,
  STEPS_RESUME, MAX_COMPLETION_LEN, TOKEN_BUDGET, LR, USE_ACCELERATE_FSDP_YAML.
Stdout: numeric step / memory / status lines only (no prompt/answer text).
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import time
from pathlib import Path
from typing import Any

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
        "report_to": "none",
    }
    if mode == "bnb8bit":
        raw["optim"] = "adamw_bnb_8bit"
    if parallelism_config is not None:
        raw["parallelism_config"] = parallelism_config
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
    """Write an accelerate FSDP2 config YAML with optional CPU parameter offload."""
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
        "  fsdp_state_dict_type: SHARDED_STATE_DICT\n"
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


def main() -> None:
    import inspect

    import torch
    from accelerate.utils import ParallelismConfig
    from transformers import TrainerCallback
    from trl import AsyncGRPOConfig, AsyncGRPOTrainer

    mode = os.environ.get("SPIKE_MODE", "fsdp2_offload")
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
    lr = float(os.environ.get("LR", "1e-6"))
    use_accel_fsdp = os.environ.get("USE_ACCELERATE_FSDP_YAML", "0") == "1"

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
            print(
                f"SPIKE_STEP mode={mode} rank={os.environ.get('RANK', '0')} "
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

    def make_trainer(max_steps: int, monitor: StepMonitor) -> Any:
        cfg_kwargs = build_async_grpo_kwargs(
            AsyncGRPOConfig,
            output_dir=str(out_dir),
            max_steps=max_steps,
            vllm_url=vllm_url,
            mode=mode,
            max_completion_len=max_completion_len,
            token_budget=token_budget,
            lr=lr,
            save_steps=max(1, steps_initial - 1),
            parallelism_config=parallel,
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
        return AsyncGRPOTrainer(**t_kwargs)

    # -- Phase 1: initial training + checkpoint save
    mon1 = StepMonitor()
    t0 = time.time()
    trainer = make_trainer(steps_initial, mon1)
    trainer.train()
    train1_s = time.time() - t0
    train_ok = trainer.state.global_step >= steps_initial

    ckpt = latest_checkpoint(out_dir)
    resume_ok = False
    final_steps = trainer.state.global_step
    peak_alloc = mon1.peak_alloc_gib
    peak_reserved = mon1.peak_reserved_gib

    # -- Phase 2: resume from latest checkpoint to verify resumability
    if train_ok and steps_resume > 0 and ckpt is not None:
        del trainer
        torch.cuda.empty_cache()
        mon2 = StepMonitor()
        trainer = make_trainer(steps_initial + steps_resume, mon2)
        trainer.train(resume_from_checkpoint=str(ckpt))
        final_steps = trainer.state.global_step
        resume_ok = final_steps >= steps_initial + steps_resume
        peak_alloc = max(peak_alloc, mon2.peak_alloc_gib)
        peak_reserved = max(peak_reserved, mon2.peak_reserved_gib)
    elif train_ok and steps_resume == 0:
        resume_ok = True

    # Save final weights for jobs/diag/compare.py verification.
    final_dir = out_dir / "final"
    trainer.save_model(str(final_dir))
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        trainer.processing_class.save_pretrained(str(final_dir))
        compare_ref = final_dir
        if mode == "lora":
            # Merge LoRA adapter on CPU so compare.py can load AutoModelForCausalLM.
            from peft import PeftModel
            from transformers import AutoModelForCausalLM

            merged_dir = out_dir / "final_merged"
            base = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=torch.bfloat16, device_map="cpu"
            )
            merged = PeftModel.from_pretrained(base, str(final_dir)).merge_and_unload()
            merged.save_pretrained(str(merged_dir))
            trainer.processing_class.save_pretrained(str(merged_dir))
            compare_ref = merged_dir

        result = {
            "mode": mode,
            "train_ok": train_ok,
            "resume_ok": resume_ok,
            "final_steps": final_steps,
            "checkpoint_found": str(ckpt) if ckpt else None,
            "compare_ref": str(compare_ref),
            "train1_s": round(train1_s, 1),
            "peak_alloc_gib": round(peak_alloc, 2),
            "peak_reserved_gib": round(peak_reserved, 2),
        }
        (state_dir / f"result-{mode}.json").write_text(
            json.dumps(result, indent=1) + "\n", encoding="utf-8"
        )
        print(f"SPIKE_RESULT {json.dumps(result)}", flush=True)
        if not (train_ok and resume_ok):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
