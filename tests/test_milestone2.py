"""Tests for Milestone 2: thinking probes, 3-engine spikes, and Task Board specs."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from mas_deepr_eden.grpo.spike_utils import (
    build_spike_summary,
    evaluate_gate_a,
    generate_spike_dataset,
    parse_gpu_csv,
    push_spike_to_wandb,
)
from mas_deepr_eden.obs.traces import source_summary, trace_rows
from mas_deepr_eden.profiles import load_profile
from mas_deepr_eden.queue.board import parse_task
from mas_deepr_eden.queue.cli import main as qctl_main
from mas_deepr_eden.queue.schema import TaskSpec
from mas_deepr_eden.sft.probe_report import (
    build_probe_slice,
    push_probe_to_wandb,
    summarize_think_probe,
)

ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = ROOT / "configs" / "tasks" / "milestone2"
PROFILES_DIR = ROOT / "configs" / "profiles"


def _load_spike_trl_module() -> Any:
    path = ROOT / "jobs" / "grpo" / "spikes" / "spike_trl_8b.py"
    spec = importlib.util.spec_from_file_location("spike_trl_8b", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Task Board Manifests
# ---------------------------------------------------------------------------


def test_milestone2_task_manifests_valid_and_loadable(tmp_path: Path) -> None:
    files = sorted(TASKS_DIR.glob("*.json"))
    expected = {
        "probe-8b-think",
        "probe-teacher-think",
        "spike-open-instruct-8b",
        "spike-trl-8b",
        "spike-verl-8b",
        "spike-verl-8b-w2",
    }
    assert {f.stem for f in files} == expected

    seen_ids: set[str] = set()
    for path in files:
        raw = json.loads(path.read_text(encoding="utf-8"))
        spec = TaskSpec.model_validate(raw)
        task = parse_task(spec.model_dump())
        assert spec.id == path.stem
        assert spec.id not in seen_ids
        seen_ids.add(spec.id)
        assert task.id == spec.id
        # Profile must resolve to a real ModelProfile YAML.
        assert spec.profile is not None
        prof = load_profile(spec.profile, profiles_dir=PROFILES_DIR)
        assert prof.name == spec.profile
        # Script referenced by `bash <script>` must exist in repo.
        parts = spec.cmd.split()
        assert parts[0] == "bash" and len(parts) >= 2
        assert (ROOT / parts[1]).is_file(), f"missing script for {spec.id}: {parts[1]}"
        assert spec.done_marker is not None

    # Smoke-test qctl `add` + `list` against a temporary board directory.
    board = tmp_path / "board"
    rc = qctl_main(["--board", str(board), "add", *(str(f) for f in files)])
    assert rc == 0
    assert qctl_main(["--board", str(board), "list"]) == 0


# ---------------------------------------------------------------------------
# 2. Thinking Probe Slice & Report
# ---------------------------------------------------------------------------


def test_build_probe_slice_balanced_and_deterministic(tmp_path: Path) -> None:
    frames = tmp_path / "frames.jsonl"
    rqa = tmp_path / "research_qa.jsonl"
    frames.write_text(
        "\n".join(
            json.dumps(
                {
                    "question_id": f"f-{i}",
                    "prompt": f"FRAMES Q{i}",
                    "source": "frames",
                    "answer": str(i),
                }
            )
            for i in range(40)
        )
        + "\n",
        encoding="utf-8",
    )
    rqa.write_text(
        "\n".join(
            json.dumps(
                {
                    "question_id": f"r-{i}",
                    "prompt": f"RQA Q{i}",
                    "source": "research_qa",
                    "rubrics": [{"criterion": "c", "weight": 1.0}],
                }
            )
            for i in range(40)
        )
        + "\n",
        encoding="utf-8",
    )
    out1 = tmp_path / "slice1.jsonl"
    out2 = tmp_path / "slice2.jsonl"
    c1 = build_probe_slice(
        frames_path=frames,
        research_qa_path=rqa,
        n_frames=25,
        n_research_qa=25,
        seed=0,
        out_path=out1,
    )
    build_probe_slice(
        frames_path=frames,
        research_qa_path=rqa,
        n_frames=25,
        n_research_qa=25,
        seed=0,
        out_path=out2,
    )
    assert c1 == {"total": 50, "frames": 25, "research_qa": 25}
    assert out1.read_text() == out2.read_text()


def _write_synthetic_probe_run(
    run_dir: Path, *, invalid_tool: bool = False
) -> tuple[Path, Path]:
    run_dir.mkdir(parents=True, exist_ok=True)
    prompts = run_dir / "prompts.jsonl"
    prompts.write_text(
        json.dumps(
            {
                "question_id": "q1",
                "prompt": "Who discovered radium?",
                "source": "frames",
                "kind": "short_form",
                "answer": "Marie Curie",
                "answer_aliases": ["Marie Sklodowska-Curie"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "done.jsonl").write_text(
        json.dumps({"question_id": "q1"}) + "\n", encoding="utf-8"
    )

    tool_name = "invented_tool" if invalid_tool else "wikipedia_search"
    exchanges = [
        {
            "question_id": "q1",
            "prompt_tokens": 300,
            "completion_tokens": 120,
            "tools": [],
            "request_messages": [
                {
                    "role": "system",
                    "content": "You are a Research Manager decomposing a question.",
                },
                {"role": "user", "content": "Who discovered radium?"},
            ],
            "response": {
                "role": "assistant",
                "content": "1. Who discovered radium?",
                "reasoning_content": "Need one focused lookup on radium discovery.",
            },
        },
        {
            "question_id": "q1",
            "prompt_tokens": 900,
            "completion_tokens": 250,
            "tools": [{"type": "function", "function": {"name": "wikipedia_search"}}],
            "request_messages": [
                {"role": "system", "content": "You are a Web Browser agent."},
                {"role": "user", "content": "Who discovered radium?"},
            ],
            "response": {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Search Wikipedia for radium discovery history.",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": tool_name, "arguments": "{}"},
                    }
                ],
            },
        },
        {
            "question_id": "q1",
            "prompt_tokens": 1400,
            "completion_tokens": 180,
            "tools": [],
            "request_messages": [
                {
                    "role": "system",
                    "content": "You are the Final Synthesizer writing the answer.",
                },
                {"role": "user", "content": "Evidence: Marie Curie discovered radium."},
            ],
            "response": {
                "role": "assistant",
                "content": (
                    "<think>Evidence confirms Marie Curie.</think>\n"
                    "FINAL ANSWER: Marie Curie"
                ),
            },
        },
    ]
    (run_dir / "exchanges.jsonl").write_text(
        "\n".join(json.dumps(e) for e in exchanges) + "\n", encoding="utf-8"
    )

    records = [
        {
            "record_id": "q1:browser:0",
            "question_id": "q1",
            "role": "browser",
            "source": "frames",
            "origin": "regen",
            "teacher_model": "Qwen/Qwen3-8B",
            "messages": [
                {"role": "system", "content": "Browser"},
                {"role": "user", "content": "Q"},
                {
                    "role": "assistant",
                    "content": "Found Marie Curie.",
                    "reasoning_content": "Checking facts.",
                },
            ],
            "tools": [{"type": "function", "function": {"name": "wikipedia_search"}}],
        },
        {
            "record_id": "q1:synthesizer:0",
            "question_id": "q1",
            "role": "synthesizer",
            "source": "frames",
            "origin": "regen",
            "teacher_model": "Qwen/Qwen3-8B",
            "messages": [
                {"role": "system", "content": "Synthesizer"},
                {"role": "user", "content": "Evidence"},
                {
                    "role": "assistant",
                    "content": "FINAL ANSWER: Marie Curie",
                    "reasoning_content": "Evidence confirms Marie Curie.",
                },
            ],
            "tools": [],
        },
    ]
    (run_dir / "records-0.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )

    ctx_path = run_dir / "context.json"
    ctx_path.write_text(
        json.dumps(
            {
                "runs": {
                    run_dir.name: {
                        "sft_rows": {
                            "all|all": {
                                "n": 2,
                                "p50": 1500,
                                "p90": 4200,
                                "p99": 4200,
                                "max": 4200,
                                "lost_pct": {
                                    "16384": 0.0,
                                    "20480": 0.0,
                                    "24576": 0.0,
                                },
                            }
                        },
                        "recommendation": {"sft_cutoff": 16384},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    return prompts, ctx_path


def test_summarize_think_probe_base_8b_and_teacher(tmp_path: Path) -> None:
    run_ok = tmp_path / "probe_ok"
    prompts, ctx = _write_synthetic_probe_run(run_ok, invalid_tool=False)
    rep = summarize_think_probe(
        run_dir=run_ok,
        mode="base_8b_think",
        prompts_path=prompts,
        context_json=ctx,
        elapsed_s=18.0,
    )
    assert rep["valid_tool_call_pct"] == 100.0
    assert rep["think_presence_pct"] == 100.0
    assert rep["short_scores"]["by_source"]["frames"]["em_pct"] == 100.0
    assert rep["verdict"]["r1_zero_feasible"] is True
    assert rep["verdict"]["recommended_cutoff_len"] == 16384
    assert rep["browser_calls_per_q"]["mean"] == 1.0

    # Teacher probe slow throughput flags Gate B blocker.
    rep_slow = summarize_think_probe(
        run_dir=run_ok,
        mode="teacher_think",
        prompts_path=prompts,
        context_json=ctx,
        elapsed_s=120.0,  # 30 q/h < 150 q/h
    )
    assert rep_slow["verdict"]["regen_5k_recommended"] is False
    assert any("q_per_hour" in b for b in rep_slow["verdict"]["blockers"])

    # Invalid tool call fails R1-Zero feasibility.
    run_bad = tmp_path / "probe_bad"
    p_bad, c_bad = _write_synthetic_probe_run(run_bad, invalid_tool=True)
    rep_bad = summarize_think_probe(
        run_dir=run_bad,
        mode="base_8b_think",
        prompts_path=p_bad,
        context_json=c_bad,
        elapsed_s=18.0,
    )
    assert rep_bad["valid_tool_call_pct"] == 0.0
    assert rep_bad["verdict"]["r1_zero_feasible"] is False


# ---------------------------------------------------------------------------
# 3. GRPO Spike Utilities (Dataset Gen, GPU CSV, Gate A Summary)
# ---------------------------------------------------------------------------


def test_generate_spike_datasets_all_formats(tmp_path: Path) -> None:
    trl_path = tmp_path / "trl.jsonl"
    info_trl = generate_spike_dataset(
        fmt="trl", out_path=trl_path, n_samples=4, target_prompt_tokens=2048, seed=7
    )
    assert info_trl["n_samples"] == 4
    rows_trl = [json.loads(line) for line in trl_path.read_text().splitlines()]
    assert len(rows_trl) == 4
    assert len(rows_trl[0]["prompt"]) >= 7500  # ~2048 tokens * 4 chars
    assert rows_trl[0]["answer"].isdigit()

    oi_path = tmp_path / "oi.jsonl"
    generate_spike_dataset(
        fmt="open_instruct",
        out_path=oi_path,
        n_samples=3,
        target_prompt_tokens=512,
        seed=7,
    )
    rows_oi = [json.loads(line) for line in oi_path.read_text().splitlines()]
    assert rows_oi[0]["dataset"] == "gsm8k"
    assert rows_oi[0]["messages"][0]["role"] == "user"
    assert rows_oi[0]["ground_truth"].isdigit()

    pyarrow = pytest.importorskip("pyarrow.parquet")
    verl_path = tmp_path / "verl.parquet"
    generate_spike_dataset(
        fmt="verl", out_path=verl_path, n_samples=3, target_prompt_tokens=512, seed=7
    )
    tbl = pyarrow.read_table(verl_path).to_pylist()
    assert len(tbl) == 3
    assert tbl[0]["data_source"] == "openai/gsm8k"
    assert tbl[0]["reward_model"]["style"] == "rule"
    assert tbl[0]["prompt"][0]["role"] == "user"


def test_parse_gpu_csv_and_gate_a_summary(tmp_path: Path) -> None:
    csv0 = tmp_path / "gpu0.csv"
    csv1 = tmp_path / "gpu1.csv"
    csv0.write_text(
        "2026/12/27 10:00:00, 0, 80 %, 45000 MiB\n"
        "2026/12/27 10:00:05, 1, 82 %, 46000 MiB\n",
        encoding="utf-8",
    )
    csv1.write_text(
        "2026/12/27 10:00:00, 0, 90 %, 62000 MiB\n"
        "2026/12/27 10:00:05, 1, 95 %, 65536 MiB\n",
        encoding="utf-8",
    )
    g1 = parse_gpu_csv(csv1)
    assert g1["peak_gib"] == 64.0
    assert g1["gpus"]["gpu1"]["mean_util_pct"] == 95.0

    summary = build_spike_summary(
        engine="trl",
        model="Qwen/Qwen3-8B",
        mode="fsdp2_offload",
        train_ok=True,
        resume_ok=True,
        sync_status="REPLICAS_MATCH",
        node0_gpu_csv=csv0,
        node1_gpu_csv=csv1,
        learner_node="node1",
    )
    assert summary["learner_peak_gib"] == 64.0
    assert summary["gate_a"]["gate_a_pass"] is True

    # Over 78 GiB or REPLICAS_MISMATCH must fail Gate A.
    bad_vram = evaluate_gate_a(
        train_ok=True,
        resume_ok=True,
        learner_peak_gib=82.5,
        sync_status="REPLICAS_MATCH",
    )
    assert bad_vram["gate_a_pass"] is False
    bad_sync = evaluate_gate_a(
        train_ok=True,
        resume_ok=True,
        learner_peak_gib=60.0,
        sync_status="REPLICAS_MISMATCH",
    )
    assert bad_sync["gate_a_pass"] is False


# ---------------------------------------------------------------------------
# 4. TRL 8B Spike Helper Compatibility (trl 1.20 vs 1.18.2)
# ---------------------------------------------------------------------------


def test_spike_trl_8b_helpers_trl120_and_trl118(tmp_path: Path) -> None:
    mod = _load_spike_trl_module()

    @dataclasses.dataclass
    class FakeConfig120:
        output_dir: str = ""
        max_steps: int = 1
        per_device_train_batch_size: int = 1
        gradient_accumulation_steps: int = 1
        num_generations: int = 4
        max_completion_length: int = 2048
        vllm_server_base_url: str = ""
        weight_sync_steps: int = 1
        max_staleness: int = 2
        max_concurrent_rollouts: int = 8
        learning_rate: float = 1e-6
        epsilon: float = 0.2
        epsilon_high: float | None = None
        score_centering: bool = True
        token_budget: int | None = None
        gradient_checkpointing: bool = True
        bf16: bool = True
        logging_steps: int = 1
        save_strategy: str = "no"
        save_steps: int = 500
        save_total_limit: int | None = None
        report_to: str = "none"
        run_name: str | None = None
        optim: str = "adamw_torch"
        parallelism_config: Any = None

    @dataclasses.dataclass
    class FakeConfig118:
        output_dir: str = ""
        max_steps: int = 1
        per_device_train_batch_size: int = 1
        num_generations: int = 4
        max_completion_length: int = 2048
        vllm_server_base_url: str = ""
        weight_sync_steps: int = 1
        max_staleness: int = 2
        max_concurrent_rollouts: int = 8
        learning_rate: float = 1e-6
        epsilon: float = 0.2
        gradient_checkpointing: bool = True
        bf16: bool = True
        logging_steps: int = 1
        save_strategy: str = "no"
        report_to: str = "none"

    kw120 = mod.build_async_grpo_kwargs(
        FakeConfig120,
        output_dir="/tmp/out",
        max_steps=3,
        vllm_url="http://10.0.0.1:8000",
        mode="bnb8bit",
        max_completion_len=2048,
        token_budget=16384,
        lr=1e-6,
        report_to="wandb",
        run_name="spike-trl-bnb8bit",
    )
    assert kw120["token_budget"] == 16384
    assert kw120["epsilon_high"] == 0.28
    assert kw120["optim"] == "adamw_bnb_8bit"
    assert kw120["report_to"] == "wandb"
    assert kw120["run_name"] == "spike-trl-bnb8bit"

    kw118 = mod.build_async_grpo_kwargs(
        FakeConfig118,
        output_dir="/tmp/out",
        max_steps=3,
        vllm_url="http://10.0.0.1:8000",
        mode="fsdp2_offload",
        max_completion_len=2048,
        token_budget=16384,
        lr=1e-6,
    )
    assert "token_budget" not in kw118
    assert "epsilon_high" not in kw118
    assert kw118["per_device_train_batch_size"] == 1

    yaml_path = mod.write_fsdp2_accelerate_yaml(
        tmp_path / "fsdp2.yaml", num_processes=2, offload_params=True
    )
    yaml_text = yaml_path.read_text(encoding="utf-8")
    assert "fsdp_version: 2" in yaml_text
    assert "fsdp_offload_params: true" in yaml_text
    assert "fsdp_state_dict_type: FULL_STATE_DICT" in yaml_text

    (tmp_path / "checkpoint-2").mkdir()
    (tmp_path / "checkpoint-10").mkdir()
    assert mod.latest_checkpoint(tmp_path) == tmp_path / "checkpoint-10"

    scores = mod.numeric_reward(
        [
            [{"role": "assistant", "content": "Thinking... #### 42"}],
            [{"role": "assistant", "content": "Wrong #### 99"}],
        ],
        answer=["42", "42"],
    )
    assert scores[0] > 1.0
    assert scores[1] < 0.2


# ---------------------------------------------------------------------------
# 5. Shell Syntax Validation (bash -n)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path",
    [
        "jobs/sft/generate.sbatch",
        "jobs/sft/_mas_env.sh",
        "jobs/sft/train_lib.sh",
        "jobs/sft/eval_lib.sh",
        "jobs/sft/backup_artifacts.sh",
        "jobs/sft/probe_8b_think.sh",
        "jobs/sft/probe_teacher_think.sh",
        "jobs/grpo/spikes/_spike_common.sh",
        "jobs/grpo/spikes/spike_open_instruct.sh",
        "jobs/grpo/spikes/spike_trl_8b.sh",
        "jobs/grpo/spikes/spike_verl.sh",
        "jobs/grpo/spikes/register_milestone2.sh",
    ],
)
def test_milestone2_shell_scripts_syntax(rel_path: str) -> None:
    res = subprocess.run(
        ["bash", "-n", str(ROOT / rel_path)], capture_output=True, text=True
    )
    assert res.returncode == 0, res.stderr


# ---------------------------------------------------------------------------
# 6. Audit Regressions: Observability, HF Backup, and Engine Quirks
# ---------------------------------------------------------------------------


def test_traces_exposes_thinking_metrics() -> None:
    exchanges = [
        {
            "question_id": "q1",
            "prompt_tokens": 200,
            "completion_tokens": 100,
            "tools": [{"type": "function", "function": {"name": "wikipedia_search"}}],
            "request_messages": [
                {"role": "system", "content": "You are a Web Browser agent."},
                {"role": "user", "content": "Q"},
            ],
            "response": {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Let me search Wikipedia first.",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "wikipedia_search", "arguments": "{}"},
                    }
                ],
            },
        }
    ]
    rows = trace_rows(exchanges=exchanges)
    assert len(rows) == 1
    assert rows[0]["thinking_turns"] == 1
    assert rows[0]["reasoning_chars"] == len("Let me search Wikipedia first.")
    agg = source_summary(rows)
    assert agg["all"]["thinking_turn_pct"] == 100.0
    assert agg["all"]["reasoning_chars_p50"] == len("Let me search Wikipedia first.")


def test_wandb_push_helpers_noop_without_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    summary = build_spike_summary(
        engine="verl",
        model="Qwen/Qwen3-8B",
        mode="separate_async",
        train_ok=True,
        resume_ok=True,
    )
    assert "provenance" in summary
    assert push_spike_to_wandb(summary, project="p", name="n") is False
    assert (
        push_probe_to_wandb({"mode": "base_8b_think"}, project="p", name="n") is False
    )


def _non_comment_code(path: Path) -> str:
    return "\n".join(
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    )


def test_audit_script_invariants() -> None:
    oi = _non_comment_code(ROOT / "jobs/grpo/spikes/spike_open_instruct.sh")
    assert 'rm -rf "$ckpt_dir"' in oi
    assert 'mkdir -p "$ckpt_dir"' not in oi
    assert "--wandb_project " in oi
    assert "--wandb_project_name" not in oi
    assert "spike_hf_backup" in oi

    verl = _non_comment_code(ROOT / "jobs/grpo/spikes/spike_verl.sh")
    assert "ray_kwargs.ray_init.address" not in verl
    assert "spike_hf_backup" in verl
    assert "tenacity" in verl

    trl = _non_comment_code(ROOT / "jobs/grpo/spikes/spike_trl_8b.sh")
    assert "serve_subphase" in trl
    assert "wandb" in trl
    assert "tenacity" in trl
    assert "spike_hf_backup" in trl

    p8b = _non_comment_code(ROOT / "jobs/sft/probe_8b_think.sh")
    assert 'cd "$REPO"' in p8b
    assert "--wandb-project" in p8b
    assert "mas_deepr_eden.sft.hf_backup" in p8b

    backup = _non_comment_code(ROOT / "jobs/sft/backup_artifacts.sh")
    for needle in ("runs/probes/*", "runs/grpo/*", "runs/gen/*", "runs/queue"):
        assert needle in backup
