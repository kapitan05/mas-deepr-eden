"""Engine-free pieces of the production GRPO runner (runner_core)."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import pickle
from pathlib import Path

import pytest

from mas_deepr_eden.grpo.rewards import RolloutInfo
from mas_deepr_eden.grpo.runner_core import (
    EXIT_STOPPED,
    INFO_KEY,
    ITEM_KEY,
    MasReward,
    RolloutHealth,
    RolloutVerdict,
    RunnerConfig,
    async_grpo_kwargs,
    completion_message,
    fsdp2_accelerate_yaml,
    info_from_message,
    item_to_row,
    judge_rollout,
    load_rows,
    masked_turn,
    resumable_checkpoints,
    row_item,
    trained_steps,
)
from mas_deepr_eden.profiles import load_profile
from mas_deepr_eden.sft.schema import PromptItem

STOP = {151645}  # <|im_end|>


def _env(tmp_path: Path, **extra: str) -> dict[str, str]:
    env = {
        "GRPO_RUN": "grpo-test",
        "GRPO_MODEL": "Qwen/Qwen3-8B",
        "GRPO_PROMPTS": str(tmp_path / "p.jsonl"),
        "GRPO_OUT_DIR": str(tmp_path / "out"),
        "GRPO_VLLM_URL": "http://10.0.0.1:8000",
        "GRPO_MAX_STEPS": "5",
        "PATH": "/usr/bin",  # non-GRPO vars are ignored
    }
    env.update(extra)
    return env


def _item(qid: str = "q1", answer: str | None = "Paris") -> PromptItem:
    return PromptItem(
        question_id=qid,
        source="musique",
        prompt=f"question {qid}?",
        kind="short_form",
        answer=answer,
        answer_aliases=["paris, france"],
    )


@dataclasses.dataclass
class FakeTurn:  # stands in for TRL's TurnRecord (a dataclass)
    prompt_ids: list[int]
    output_ids: list[int]
    output_log_probs: list[float]
    output_mask: list[int] | None = None


# -- config -------------------------------------------------------------------


def test_config_from_env_defaults(tmp_path: Path) -> None:
    cfg = RunnerConfig.from_env(
        _env(tmp_path, GRPO_MODEL_FILE="x", GRPO_HF_HOME="/tmp/h", GRPO_MIRROR_S="")
    )
    assert cfg.max_steps == 5 and cfg.stage == "stage1" and cfg.cut_policy == "mask"
    assert cfg.out_dir == tmp_path / "out"
    assert cfg.memory_mode == "fsdp2" and cfg.num_generations == 8


def test_config_rejects_unknown_and_bad_values(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="GRPO_MAX_STEP"):
        RunnerConfig.from_env(_env(tmp_path, GRPO_MAX_STEP="3"))  # typo
    with pytest.raises(ValueError, match="judge"):
        RunnerConfig.from_env(_env(tmp_path, GRPO_STAGE="stage2"))
    with pytest.raises(ValueError, match="http_timeout_s"):
        RunnerConfig.from_env(_env(tmp_path, GRPO_HTTP_TIMEOUT_S="2000"))
    with pytest.raises(ValueError):
        RunnerConfig.from_env(_env(tmp_path, GRPO_MEMORY_MODE="zero3"))


def test_sampling_follows_thinking_profile_without_presence_penalty(
    tmp_path: Path,
) -> None:
    cfg = RunnerConfig.from_env(_env(tmp_path))
    prof = load_profile("qwen3-8b-think")
    s = cfg.sampling(prof)
    assert s == {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "max_completion_length": prof.max_completion_len,
    }
    over = RunnerConfig.from_env(_env(tmp_path, GRPO_TEMPERATURE="1.0"))
    assert over.sampling(prof)["temperature"] == 1.0


# AsyncGRPOConfig's own fields in TRL 1.20.0 + the TrainingArguments it inherits
# that the runner sets (the Eden CPU check uses the real class).
TRL_1_20_FIELDS = set(
    [
        "model_init_kwargs",
        "dtype",
        "trust_remote_code",
        "router_aux_loss_coef",
        "learning_rate",
        "logging_steps",
        "lr_scheduler_type",
        "ignore_data_skip",
        "remove_unused_columns",
        "num_generations",
        "max_completion_length",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "chat_template_kwargs",
        "max_tool_calling_iterations",
        "vllm_server_base_url",
        "vllm_server_timeout",
        "epsilon",
        "epsilon_high",
        "score_centering",
        "vllm_importance_sampling_clip_min",
        "vllm_importance_sampling_clip_max",
        "num_sampler_logprobs",
        "token_budget",
        "max_concurrent_rollouts",
        "max_staleness",
        "weight_sync_steps",
        "rollout_worker_timeout",
        "log_completions",
        "num_completions_to_print",
        "output_dir",
        "max_steps",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "gradient_checkpointing",
        "bf16",
        "save_strategy",
        "save_steps",
        "save_total_limit",
        "report_to",
        "run_name",
        "seed",
        "optim",
    ]
)


def test_async_grpo_kwargs_strict(tmp_path: Path) -> None:
    cfg = RunnerConfig.from_env(_env(tmp_path, GRPO_MEMORY_MODE="bnb8bit"))
    prof = load_profile("qwen3-8b-think")
    kw = async_grpo_kwargs(cfg, prof, TRL_1_20_FIELDS)
    assert kw["optim"] == "adamw_bnb_8bit"
    assert (kw["temperature"], kw["top_p"], kw["top_k"], kw["min_p"]) == (
        0.6,
        0.95,
        20,
        0.0,
    )
    assert kw["epsilon_high"] == 0.28 and kw["score_centering"] is False
    assert kw["chat_template_kwargs"] == {"enable_thinking": True}
    assert "presence_penalty" not in kw and "token_budget" not in kw
    with pytest.raises(ValueError, match="epsilon_high"):
        async_grpo_kwargs(cfg, prof, TRL_1_20_FIELDS - {"epsilon_high"})


def test_fsdp2_yaml_offload_flag() -> None:
    on = fsdp2_accelerate_yaml(num_processes=2, offload_params=True)
    off = fsdp2_accelerate_yaml(num_processes=2, offload_params=False)
    assert "fsdp_offload_params: true" in on and "fsdp_version: 2" in on
    assert "fsdp_offload_params: false" in off and "num_processes: 2" in off
    # TRL's fsdp2.yaml: checkpointing comes from the trainer, never both
    for y in (on, off):
        assert "fsdp_activation_checkpointing: false" in y
        assert "distributed_type: FSDP" in y


# -- rows -----------------------------------------------------------------------


def test_row_round_trip_and_load_rows(tmp_path: Path) -> None:
    row = item_to_row(_item())
    assert row["prompt"][0]["content"] == "question q1?"
    assert ITEM_KEY in row["prompt"][0]
    assert row_item(row["prompt"]) == _item()
    p = tmp_path / "p.jsonl"
    p.write_text("".join(_item(f"q{i}").model_dump_json() + "\n" for i in range(5)))
    assert [r["question_id"] for r in load_rows(p, limit=3)] == ["q0", "q1", "q2"]
    p.write_text(_item("a").model_dump_json() + "\n" + _item("a").model_dump_json())
    with pytest.raises(ValueError, match="duplicate"):
        load_rows(p)
    p.write_text(_item("b", answer=None).model_dump_json() + "\n")
    with pytest.raises(ValueError, match="without answer"):
        load_rows(p)
    with pytest.raises(ValueError, match="mas_item"):
        row_item([{"role": "user", "content": "x"}])


# -- rollouts ---------------------------------------------------------------------


def test_judge_rollout_policies() -> None:
    ok = [[1, 2, 151645], [3, 151645]]
    cut = [[1, 2, 151645], [3, 4, 5]]  # second turn hit max_tokens
    v = judge_rollout(error=None, turn_outputs=ok, stop_ids=STOP, cut_policy="mask")
    assert v == RolloutVerdict(True, None, 0, 2)
    v = judge_rollout(error=None, turn_outputs=cut, stop_ids=STOP, cut_policy="mask")
    assert (v.trainable, v.reason, v.cut_turns) == (False, "cut", 1)
    v = judge_rollout(error=None, turn_outputs=cut, stop_ids=STOP, cut_policy="zero")
    assert (v.trainable, v.reason, v.cut_turns) == (True, "cut", 1)
    v = judge_rollout(
        error="Timeout", turn_outputs=ok, stop_ids=STOP, cut_policy="zero"
    )
    assert (v.trainable, v.reason) == (False, "error")
    v = judge_rollout(error=None, turn_outputs=[], stop_ids=STOP, cut_policy="mask")
    assert (v.trainable, v.reason) == (False, "no_turns")


def test_masked_turn_keeps_tokens_drops_training() -> None:
    t = FakeTurn([1], [5, 6, 7], [-0.1, -0.2, -0.3])
    m = masked_turn(t)
    assert m.output_mask == [0, 0, 0] and m.output_ids == [5, 6, 7]
    assert t.output_mask is None  # original untouched


def test_info_round_trip() -> None:
    info = RolloutInfo(
        final_answer="FINAL ANSWER: Paris",
        shown_urls={"https://b", "https://a"},
        invalid_tool_calls=1,
        browser_tool_calls=3,
    )
    v = RolloutVerdict(True, None, 0, 4)
    msg = completion_message(info, v)
    assert msg["content"] == "FINAL ANSWER: Paris" and INFO_KEY in msg
    back, v2 = info_from_message(json.loads(json.dumps(msg)))
    assert back == info and v2 == v


def test_health_window() -> None:
    h = RolloutHealth(window=8, min_rollouts=4, max_error_frac=0.5, max_cut_frac=0.5)
    err = RolloutVerdict(False, "error", 0, 0)
    good = RolloutVerdict(True, None, 0, 3)
    cut = RolloutVerdict(False, "cut", 1, 3)
    assert h.add(err) is None and h.add(err) is None and h.add(err) is None  # < min
    assert "error rate" in (h.add(err) or "")
    h = RolloutHealth(window=4, min_rollouts=4, max_error_frac=0.5, max_cut_frac=0.5)
    for v in (good, err, good, err):
        assert h.add(v) is None  # 50% is not > 50%
    h = RolloutHealth(window=4, min_rollouts=4, max_error_frac=0.9, max_cut_frac=0.5)
    for v in (cut, cut, good):
        assert h.add(v) is None
    assert "cut-off rate" in (h.add(cut) or "")


# -- reward ---------------------------------------------------------------------------


def _completion(answer: str, verdict: RolloutVerdict, error: str | None = None) -> list:
    info = RolloutInfo(final_answer=answer, error=error, browser_tool_calls=2)
    return [completion_message(info, verdict)]


def test_mas_reward_stage1_group(tmp_path: Path) -> None:
    reward = MasReward(stage="stage1", state_dir=tmp_path, cut_policy="mask")
    restored = pickle.loads(pickle.dumps(reward))  # TRL spawns the rollout process
    assert restored._engine is None and restored.__name__ == "mas_reward"
    good = RolloutVerdict(True, None, 0, 5)
    prompt = item_to_row(_item())["prompt"]
    completions = [
        _completion("FINAL ANSWER: Paris", good),
        _completion("FINAL ANSWER: Lyon", good),
        _completion("", RolloutVerdict(False, "error", 0, 2), error="Timeout"),
        _completion("FINAL ANSWER: Paris", RolloutVerdict(False, "cut", 1, 5)),
    ]
    out = asyncio.run(restored(prompts=[prompt] * 4, completions=completions))
    assert out[0] == 1.0 and out[1] is not None and out[1] < 0.5
    assert out[2] is None and out[3] is None  # never trained on
    row = json.loads((tmp_path / "groups.jsonl").read_text().splitlines()[-1])
    assert row["question_id"] == "q1" and row["n_scored"] == 2
    assert row["errors"] == 1 and row["cut"] == 1 and row["rewards"][2] is None


def test_mas_reward_cut_zero_policy(tmp_path: Path) -> None:
    reward = MasReward(stage="stage1", state_dir=tmp_path, cut_policy="zero")
    prompt = item_to_row(_item())["prompt"]
    cut = RolloutVerdict(True, "cut", 1, 5)
    good = RolloutVerdict(True, None, 0, 5)
    out = asyncio.run(
        reward(
            prompts=[prompt] * 2,
            completions=[
                _completion("FINAL ANSWER: Paris", cut),
                _completion("FINAL ANSWER: Paris", good),
            ],
        )
    )
    assert out == [0.0, 1.0]


# -- checkpoints ------------------------------------------------------------


def test_resumable_checkpoints_need_both_states(tmp_path: Path) -> None:
    assert (
        resumable_checkpoints(tmp_path / "none") == [] and trained_steps(tmp_path) == 0
    )
    for step, files in (
        (10, ("trainer_state.json", "rollout_state.json")),
        (20, ("trainer_state.json", "rollout_state.json")),
        (30, ("rollout_state.json",)),  # save cut before trainer_state.json
    ):
        d = tmp_path / f"checkpoint-{step}"
        d.mkdir()
        for f in files:
            (d / f).write_text(json.dumps({"global_step": step}))
    (tmp_path / "checkpoint-x").mkdir()
    assert [p.name for p in resumable_checkpoints(tmp_path)] == [
        "checkpoint-20",
        "checkpoint-10",
    ]
    assert trained_steps(tmp_path) == 20
    assert EXIT_STOPPED == 75


def test_model_dtype_follows_memory_mode(tmp_path: Path) -> None:
    full = RunnerConfig.from_env(_env(tmp_path))
    lora = RunnerConfig.from_env(
        _env(tmp_path, GRPO_MEMORY_MODE="lora", GRPO_N_LEARNERS="1")
    )
    forced = RunnerConfig.from_env(
        _env(
            tmp_path, GRPO_MEMORY_MODE="lora", GRPO_N_LEARNERS="1", GRPO_DTYPE="float32"
        )
    )
    assert full.model_dtype() == "float32"
    assert lora.model_dtype() == "bfloat16"
    assert forced.model_dtype() == "float32"


def test_config_rejects_bad_combinations(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="lora runs one learner"):
        RunnerConfig.from_env(_env(tmp_path, GRPO_MEMORY_MODE="lora"))
    with pytest.raises(ValueError, match="multiple of save_steps"):
        RunnerConfig.from_env(
            _env(tmp_path, GRPO_EVAL_EVERY="15", GRPO_SAVE_STEPS="10")
        )
    ok = RunnerConfig.from_env(
        _env(
            tmp_path, GRPO_MEMORY_MODE="lora", GRPO_N_LEARNERS="1", GRPO_EVAL_EVERY="20"
        )
    )
    assert ok.eval_every == 20


def test_judge_cost_cap_ledger_across_jobs(tmp_path: Path) -> None:
    """User 2026-12-28 #7: stop the run once judge spend passes the cap; the
    ledger (home file) carries the spend of earlier jobs."""
    from mas_deepr_eden.grpo.runner_core import JudgeCostCap, cost_capped

    ledger = tmp_path / "home" / "judge_cost.json"
    ledger.parent.mkdir()
    first = JudgeCostCap(ledger, 50.0)
    assert not first.update(30.0, force=True)
    assert json.loads(ledger.read_text())["total_usd"] == 30.0
    second = JudgeCostCap(ledger, 50.0)  # next job: prior 30
    assert second.prior == 30.0 and not second.exceeded
    assert not second.update(19.0)
    assert second.update(21.0)  # 51 > 50, ledger written at once
    assert json.loads(ledger.read_text())["total_usd"] == 51.0
    out = tmp_path / "node"
    out.mkdir()
    assert not cost_capped(out, ledger)
    second.trip(out)
    assert cost_capped(out, ledger)
    assert cost_capped(tmp_path / "other-node", ledger)  # home marker
    assert JudgeCostCap(ledger, 50.0).exceeded
    assert not JudgeCostCap(ledger, None).exceeded  # no cap: ledger only
    assert JudgeCostCap(tmp_path / "missing.json", 1.0).prior == 0.0


def test_runner_config_cost_env(tmp_path: Path) -> None:
    cfg = RunnerConfig.from_env(
        _env(
            tmp_path,
            GRPO_MAX_JUDGE_COST_USD="50",
            GRPO_COST_LEDGER="/home/x/judge_cost.json",
        )
    )
    assert cfg.max_judge_cost_usd == 50.0 and str(cfg.cost_ledger).endswith(".json")


def test_every_grpo_var_in_wrappers_and_tasks_is_known() -> None:
    """Each GRPO_* name in the wrappers / task JSONs is a RunnerConfig field or
    wrapper-only (else RunnerConfig.from_env stops the learner at start)."""
    import re

    from mas_deepr_eden.grpo.runner_core import _WRAPPER_ONLY_VARS, RunnerConfig

    root = Path(__file__).resolve().parents[2]
    files = [
        *sorted((root / "jobs/grpo").glob("*.sh")),
        *sorted((root / "configs/tasks").rglob("*.json")),
    ]
    used: set[str] = set()
    for f in files:
        used |= set(re.findall(r"\bGRPO_[A-Z0-9_]+\b", f.read_text()))
    fields = {f"GRPO_{n.upper()}" for n in RunnerConfig.model_fields}
    assert not sorted(used - fields - set(_WRAPPER_ONLY_VARS))
