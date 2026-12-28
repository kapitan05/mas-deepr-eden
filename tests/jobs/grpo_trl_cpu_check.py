"""Real-TRL integration check of the GRPO runner, CPU only (no GPU, no server).

Run in the environment jobs/grpo/train_grpo.sh builds (project venv + vLLM +
TRL), e.g. on a CPU compute node:

    python tests/jobs/grpo_trl_cpu_check.py --pool runs/data/rl/rl_prompts_stage1.jsonl

Checks what unit tests (no TRL installed) cannot:
  1. our AsyncGRPOConfig kwargs are accepted by the installed TRL (its own
     validation: top_p/top_k replay rule, epsilon_high, ...)
  2. the trainer/loop classes import and pickle (TRL spawns the rollout process)
  3. masking semantics through TRL's own row builder (_chain_to_sequences):
     a masked rollout yields no training rows; roles with their own prompts
     become separate rows
  4. pool rows survive Arrow (datasets) with the PromptItem inside the message
  5. Qwen3 stop ids include <|im_end|> (cut-off detection); thinking template
  6. the mas-deepr pipeline builds behind the token bridge (MasRolloutAdapter)
  7. the vLLM CLI has every flag the policy node passes
Prints one JSON summary; exit 1 if any check failed.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pickle
import sys
import tempfile
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

RESULTS: dict[str, Any] = {}


def check(name: str) -> Callable[[Callable[[], Any]], Callable[[], Any]]:
    def deco(fn: Callable[[], Any]) -> Callable[[], Any]:
        def run() -> Any:
            try:
                RESULTS[name] = {"ok": True, "info": fn()}
            except Exception as exc:
                RESULTS[name] = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "trace": traceback.format_exc()[-1500:],
                }

        return run

    return deco


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--vllm", default="vllm", help="vLLM CLI to inspect")
    a = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="grpo-cpu-check-"))
    env = {
        "GRPO_RUN": "cpu-check",
        "GRPO_MODEL": a.model,
        "GRPO_PROMPTS": str(a.pool),
        "GRPO_OUT_DIR": str(tmp / "out"),
        "GRPO_VLLM_URL": "http://127.0.0.1:9",
        "GRPO_MAX_STEPS": "3",
    }

    import transformers
    import trl

    RESULTS["versions"] = {
        "trl": trl.__version__,
        "transformers": transformers.__version__,
        "python": sys.version.split()[0],
    }
    from trl import AsyncGRPOConfig, AsyncGRPOTrainer
    from trl.trainer.async_grpo_trainer import (
        Rollout,
        TurnRecord,
        _chain_to_sequences,
    )

    from mas_deepr_eden.grpo import trl_train
    from mas_deepr_eden.grpo.runner_core import (
        MasReward,
        RunnerConfig,
        async_grpo_kwargs,
        load_rows,
        masked_turn,
        row_item,
    )
    from mas_deepr_eden.profiles import load_profile

    cfg = RunnerConfig.from_env(env)
    prof = load_profile(cfg.profile)

    @check("1_async_grpo_config")
    def _c1() -> Any:
        kw = async_grpo_kwargs(
            cfg, prof, {f.name for f in dataclasses.fields(AsyncGRPOConfig)}
        )
        kw["bf16"] = False  # CPU node; the GPU run uses bf16
        args = AsyncGRPOConfig(**kw)
        got = {
            k: getattr(args, k)
            for k in (
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "max_completion_length",
                "epsilon",
                "epsilon_high",
                "num_generations",
                "max_staleness",
                "score_centering",
                "remove_unused_columns",
                "chat_template_kwargs",
            )
        }
        assert got["top_k"] == 20 and got["temperature"] == 0.6, got
        assert got["remove_unused_columns"] is False
        par = trl_train._parallelism(cfg)
        return {"args": got, "parallelism": repr(par)}

    @check("2_pickle_and_classes")
    def _c2() -> Any:
        r = MasReward(stage="stage1", state_dir=tmp / "s", cut_policy="mask")
        pickle.loads(pickle.dumps(r))
        pickle.loads(pickle.dumps(trl_train.MasRolloutLoop))
        assert trl_train.MasGRPOTrainer.loop_cls is trl_train.MasRolloutLoop
        import inspect

        params = set(inspect.signature(AsyncGRPOTrainer.__init__).parameters)
        need = {
            "model",
            "reward_funcs",
            "args",
            "train_dataset",
            "callbacks",
            "peft_config",
        }
        missing = sorted(need - params)
        assert not missing, f"AsyncGRPOTrainer lacks {missing}"
        loop_params = set(
            inspect.signature(trl_train.MasRolloutLoop.generate_one).parameters
        )
        assert {"prompt", "tools", "group_id"} <= loop_params
        return {"trainer_params_ok": True}

    @check("3_masking_through_trl_rows")
    def _c3() -> Any:
        eos = 151645
        t1 = TurnRecord(
            prompt_ids=[1, 2], output_ids=[3, 4, eos], output_log_probs=[-0.1] * 3
        )
        t2 = TurnRecord(
            prompt_ids=[1, 2, 3, 4, eos, 9],
            output_ids=[5, eos],
            output_log_probs=[-0.1] * 2,
        )
        browser = TurnRecord(
            prompt_ids=[7, 8], output_ids=[6, eos], output_log_probs=[-0.1] * 2
        )

        def rows(turns: list[Any]) -> list[Any]:
            seqs, _ = _chain_to_sequences(
                Rollout(
                    completion=[{"role": "assistant", "content": "x"}],
                    completion_ids=[],
                    turns=turns,
                )
            )
            return seqs

        chain = rows([t1, t2])
        assert len(chain) == 1 and sum(chain[0].completion_mask) == 5, chain
        assert rows([masked_turn(t1), masked_turn(t2)]) == []
        roles = rows([t1, browser])
        assert len(roles) == 2, roles
        return {"chain_trained_tokens": 5, "masked_rows": 0, "role_rows": len(roles)}

    @check("4_pool_rows_through_arrow")
    def _c4() -> Any:
        from datasets import Dataset

        rows = load_rows(a.pool, limit=64)
        ds = Dataset.from_list(rows)
        items = [row_item(ds[i]["prompt"]) for i in range(len(ds))]
        assert [it.question_id for it in items] == [r["question_id"] for r in rows]
        kinds: dict[str, int] = {}
        for it in items:
            kinds[f"{it.source}/{it.kind}"] = kinds.get(f"{it.source}/{it.kind}", 0) + 1
        return {"rows": len(ds), "sources": kinds, "columns": ds.column_names}

    @check("5_tokenizer_stop_ids_and_template")
    def _c5() -> Any:
        from transformers import AutoTokenizer, GenerationConfig

        from mas_deepr_eden.grpo.bridge import render_prompt

        tok = AutoTokenizer.from_pretrained(a.model)
        gen = GenerationConfig.from_pretrained(a.model)
        eos = (
            gen.eos_token_id
            if isinstance(gen.eos_token_id, list)
            else [gen.eos_token_id]
        )
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        assert im_end in eos, (im_end, eos)
        body = {"messages": [{"role": "user", "content": "What is 2+2?"}]}
        ids = render_prompt(tok, body, enable_thinking=True, chat_template=None)
        text = tok.decode(ids)
        assert text.rstrip().endswith("<|im_start|>assistant"), text[-80:]
        return {"eos_ids": eos, "im_end": im_end, "prompt_tail": text[-40:]}

    @check("6_adapter_builds_pipeline")
    def _c6() -> Any:
        from transformers import AutoTokenizer

        from mas_deepr_eden.grpo.rewards import PhasedRewardEngine, RewardConfig
        from mas_deepr_eden.grpo.rollout_adapter import MasRolloutAdapter

        async def sampler(ids: list[int]) -> Any:
            raise RuntimeError("not called in this check")

        adapter = MasRolloutAdapter(
            profile=prof,
            tokenizer=AutoTokenizer.from_pretrained(a.model),
            sampler=sampler,
            reward_engine=PhasedRewardEngine(RewardConfig()),
            state_dir=tmp / "state",
            repo_root=Path(os.environ.get("CODE", ".")),
        )
        adapter.close()
        return {"memory": adapter.memory, "max_tool_calls": adapter.max_tool_calls}

    @check("7_vllm_flags_in_source")
    def _c7() -> Any:
        # the CLI needs a GPU to start ("Failed to infer device type"): grep the
        # installed package instead; the wrapper re-checks on the GPU node
        import importlib.util

        spec = importlib.util.find_spec("vllm")
        assert spec is not None and spec.origin is not None
        root = Path(spec.origin).parent
        want = {
            "return_sampling_mask": 0,
            "enable_scale_out": 0,
            "weight_transfer_config": 0,
            "logprobs_mode": 0,
        }
        for f in root.rglob("*.py"):
            text = f.read_text(encoding="utf-8", errors="ignore")
            for k in want:
                if k in text:
                    want[k] += 1
        missing = [k for k, n in want.items() if n == 0]
        assert not missing, f"vLLM source lacks {missing}"
        return {"files_mentioning": want}

    @check("8_eval_snapshot_export")
    def _c8() -> Any:
        import types

        import torch
        from accelerate import Accelerator
        from peft import LoraConfig, get_peft_model
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        cfg_small = AutoConfig.from_pretrained(a.model)
        cfg_small.update(
            {
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "vocab_size": 1024,
                "layer_types": ["full_attention", "full_attention"],
                "max_window_layers": 2,
            }
        )
        torch.manual_seed(0)
        tok = AutoTokenizer.from_pretrained(a.model)
        acc = Accelerator(cpu=True)

        def fake_trainer(model: Any) -> Any:
            return types.SimpleNamespace(
                accelerator=acc,
                model=model,
                processing_class=tok,
                state=types.SimpleNamespace(global_step=7),
            )

        def load_dir(d: Path) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for f in sorted(d.glob("*.safetensors")):
                out.update(load_file(str(f)))
            return out

        # full weights (fp32 master) -> bf16 snapshot, reloadable by transformers
        full = AutoModelForCausalLM.from_config(cfg_small, dtype=torch.float32)
        d_full = tmp / "snap-full"
        trl_train.save_eval_snapshot(fake_trainer(full), d_full, lora=False)
        assert (d_full / "READY").read_text().strip() == "7"
        sd = load_dir(d_full)
        ref = full.state_dict()
        assert set(sd) == set(ref) - {
            k for k in ref if k.endswith("rotary_emb.inv_freq")
        }, sorted(set(sd) ^ set(ref))[:6]
        assert all(
            v.dtype == torch.bfloat16 for v in sd.values() if v.is_floating_point()
        )
        reloaded = AutoModelForCausalLM.from_pretrained(d_full)
        assert str(reloaded.config.dtype).endswith("bfloat16"), reloaded.config.dtype

        # LoRA: out-of-place merge == PEFT merge_and_unload; training model untouched
        base = AutoModelForCausalLM.from_config(cfg_small, dtype=torch.bfloat16)
        base_sd = {k: v.clone() for k, v in base.state_dict().items()}
        peft_model = get_peft_model(
            base,
            LoraConfig(
                r=8, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM"
            ),
        )
        for n, prm in peft_model.named_parameters():
            if "lora_B" in n:
                torch.nn.init.normal_(prm, std=0.05)
        before = {k: v.clone() for k, v in peft_model.state_dict().items()}
        d_lora = tmp / "snap-lora"
        trl_train.save_eval_snapshot(fake_trainer(peft_model), d_lora, lora=True)
        after = peft_model.state_dict()
        assert all(torch.equal(before[k], after[k]) for k in before), (
            "training model changed"
        )
        mine = load_dir(d_lora)
        merged = peft_model.merge_and_unload().state_dict()
        assert set(mine) == set(merged) - {
            k for k in merged if k.endswith("inv_freq")
        }, sorted(set(mine) ^ set(merged))[:6]
        worst = max(
            (mine[k].float() - merged[k].float()).abs().max().item() for k in mine
        )
        changed = sum(
            not torch.equal(mine[k], base_sd[k]) for k in mine if k in base_sd
        )
        assert changed > 0, "LoRA deltas missing from the snapshot"
        assert worst < 2e-2, worst
        return {
            "full_keys": len(sd),
            "lora_keys": len(mine),
            "lora_max_abs_diff_vs_peft_merge": worst,
            "lora_changed_tensors": changed,
        }

    for fn in (_c1, _c2, _c3, _c4, _c5, _c6, _c7, _c8):
        fn()
    ok = all(v.get("ok", True) for k, v in RESULTS.items() if k != "versions")
    RESULTS["ALL_OK"] = ok
    print(json.dumps(RESULTS, indent=1, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
