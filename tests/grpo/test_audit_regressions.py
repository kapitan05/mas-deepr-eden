"""Regression tests for every flaw in the GRPO & resilience audit (Flaws 1-20 + LOW)."""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import json
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from mas_deepr.config import Settings  # type: ignore[import-untyped, unused-ignore]
from mas_deepr.data import Question  # type: ignore[import-untyped, unused-ignore]

from mas_deepr_eden.data.decontam import (
    EVAL_LOADERS,
    EvalIndex,
    build_index,
    check_text,
    load_eval_index,
)
from mas_deepr_eden.grpo.bridge import (
    TokenBridgeTransport,
    _collect_shown_urls,
    collect_turns,
    render_prompt,
)
from mas_deepr_eden.grpo.prompts import (
    DEFAULT_N_LONG,
    REQUIRED_EVAL_SOURCES,
    build_rl_pools,
    check_reachability,
    load_exclusions,
    load_short_rl_candidates,
)
from mas_deepr_eden.grpo.rewards import (
    GroupRewardResult,
    JudgeConfig,
    JudgeTelemetry,
    OpenAIJudgeClient,
    PhasedRewardEngine,
    ReasoningEffort,
    RewardConfig,
    RolloutInfo,
    compute_deterministic_gates,
)
from mas_deepr_eden.grpo.rollout_adapter import (
    MasRolloutAdapter,
    RoleSequence,
    RolloutResult,
    ScoredGroup,
    aggregate_step_metrics,
    build_training_examples,
)
from mas_deepr_eden.grpo.spike_utils import (
    build_spike_summary,
    detect_learner_gpus,
    evaluate_gate_a,
    parse_sync_seconds,
)
from mas_deepr_eden.profiles import load_profile
from mas_deepr_eden.sft.schema import PromptItem, RubricItem

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class _StubTurn:
    prompt_ids: list[int]
    output_ids: list[int]
    output_log_probs: list[float] = field(default_factory=list)


class _RecordingTokenizer:
    eos_token_id: int | None = 99

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def apply_chat_template(
        self,
        conversation: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        tokenize: bool = True,
        return_dict: bool = False,
        **kwargs: Any,
    ) -> list[int]:
        self.calls.append(
            {
                "conversation": conversation,
                "tools": tools,
                "add_generation_prompt": add_generation_prompt,
                "tokenize": tokenize,
                "return_dict": return_dict,
                **kwargs,
            }
        )
        return [1, 2, 3]

    def decode(self, ids: Any, *, skip_special_tokens: bool = False) -> str:
        return "FINAL ANSWER: ok<|im_end|>"


def _load_spike_trl_module() -> Any:
    path = ROOT / "jobs" / "grpo" / "spikes" / "spike_trl_8b.py"
    spec = importlib.util.spec_from_file_location("spike_trl_8b_audit", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_bash(
    script: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )


# ---------------------------------------------------------------------------
# CRITICAL 1 & 2 (+ By-Reading-Only #2): Timeout, mcp_patch, context guard
# ---------------------------------------------------------------------------


async def test_01_02_rollout_timeout_httpx_timeout_mcp_patch_and_context_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Flaws 1 & 2 + context_window_tokens: per-rollout timeout, finite httpx
    timeout, mcp_patch.apply() before build_pipeline, and max_model_len guard."""
    import mas_deepr.agents.topology as topology
    import mas_deepr.llm.factory as llm_factory

    from mas_deepr_eden.sft import mcp_patch

    order: list[str] = []
    orig_apply = mcp_patch.apply

    def spy_apply() -> None:
        order.append("mcp_patch.apply")
        orig_apply()

    captured_settings: list[Any] = []

    def fake_build_pipeline(*, spec: Any, settings: Any, tracker: Any) -> str:
        order.append("build_pipeline")
        captured_settings.append(settings)
        return "stub-pipeline"

    monkeypatch.setattr(mcp_patch, "apply", spy_apply)
    monkeypatch.setattr(topology, "build_pipeline", fake_build_pipeline)
    orig_builder = llm_factory._build_async_client

    async def fake_sampler(prompt_ids: list[int]) -> _StubTurn:
        return _StubTurn(
            prompt_ids=prompt_ids, output_ids=[10], output_log_probs=[-0.1]
        )

    profile = load_profile("qwen3-8b-think", profiles_dir=ROOT / "configs" / "profiles")
    profile = profile.model_copy(update={"max_model_len": 20480})
    adapter = MasRolloutAdapter(
        profile=profile,
        tokenizer=_RecordingTokenizer(),
        sampler=fake_sampler,
        reward_engine=PhasedRewardEngine(RewardConfig(stage="stage1")),
        state_dir=tmp_path / "state",
        repo_root=ROOT,
        rollout_timeout_s=0.15,
        http_timeout_s=45.0,
    )
    try:
        # Flaw 2: mcp_patch.apply() called BEFORE build_pipeline.
        assert order[:2] == ["mcp_patch.apply", "build_pipeline"]
        # By-Reading-Only #2: profile.max_model_len passed to context guard.
        assert adapter.settings.context_window_tokens == 20480
        assert captured_settings[0].context_window_tokens == 20480
        # Flaw 1: bridged AsyncOpenAI client gets a finite httpx.Timeout (not None).
        built_client = llm_factory._build_async_client(
            api_key="x", base_url="http://x", settings=adapter.settings
        )
        assert built_client._client.timeout == httpx.Timeout(45.0)
        await built_client.close()

        # Flaw 1: 1 hung rollout of 4 times out -> run_group returns promptly.
        counter = {"n": 0}

        @dataclass
        class _FakeResult:
            final_answer: str
            sub_questions: list[str]

        async def fake_run_pipeline(*args: Any, **kwargs: Any) -> _FakeResult:
            idx = counter["n"]
            counter["n"] += 1
            if idx == 0:
                await asyncio.sleep(5.0)
            return _FakeResult(final_answer="FINAL ANSWER: Paris", sub_questions=["q"])

        monkeypatch.setattr(topology, "run_pipeline", fake_run_pipeline)

        item = PromptItem(
            question_id="q-timeout",
            source="musique",
            prompt="Capital of France?",
            kind="short_form",
            answer="Paris",
        )
        t0 = time.monotonic()
        grp = await adapter.run_group(item, group_size=4, group_id=0, step=1)
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0
        errors = [r.error for r in grp.rollouts if r.error]
        assert len(errors) == 1
        assert "TimeoutError" in (errors[0] or "")
        # Flaw 3 combined: 3 identical correct + 1 timeout -> zero_std=True, all adv=0.
        assert grp.reward_result.zero_std is True
        assert grp.reward_result.advantages == [0.0, 0.0, 0.0, 0.0]
    finally:
        adapter.close()
        llm_factory._build_async_client = orig_builder


# ---------------------------------------------------------------------------
# CRITICAL 3: Errored rollouts excluded before mean/std; skip group if <2 valid
# ---------------------------------------------------------------------------


async def test_03_errored_rollouts_excluded_from_stats_and_skip_under_two() -> None:
    item = PromptItem(
        question_id="q-err",
        source="musique",
        prompt="Capital of France?",
        kind="short_form",
        answer="Paris",
    )
    engine = PhasedRewardEngine(RewardConfig(stage="stage1"))

    # 7 identical correct + 1 MCP error -> zero_std=True, all advantages 0.0.
    rollouts_7_1 = [
        RolloutInfo(final_answer="FINAL ANSWER: Paris") for _ in range(7)
    ] + [RolloutInfo(final_answer="", error="RuntimeError: MCP broken")]
    res = await engine.score_group(item, rollouts_7_1, step=1)
    assert res.zero_std is True
    assert res.advantages == [0.0] * 8
    assert res.valid_mask == [True] * 7 + [False]
    assert res.excluded_count == 1
    assert res.metrics["reward/mean"] == 1.0

    # Only 1 valid rollout left (< 2) -> skip group (zero_std=True, all adv 0).
    rollouts_1_3 = [RolloutInfo(final_answer="FINAL ANSWER: Paris")] + [
        RolloutInfo(final_answer="", error="MCP error") for _ in range(3)
    ]
    res2 = await engine.score_group(item, rollouts_1_3, step=1)
    assert res2.zero_std is True
    assert res2.advantages == [0.0] * 4

    # 2 distinct valid rollouts + 1 errored -> errored gets adv=0 and is dropped.
    rollouts_mix = [
        RolloutInfo(final_answer="FINAL ANSWER: Paris"),
        RolloutInfo(final_answer="FINAL ANSWER: Lyon"),
        RolloutInfo(final_answer="", error="MCP error"),
    ]
    res3 = await engine.score_group(item, rollouts_mix, step=1)
    assert res3.zero_std is False
    assert res3.advantages[0] == pytest.approx(1.0)
    assert res3.advantages[1] == pytest.approx(-1.0)
    assert res3.advantages[2] == 0.0


# ---------------------------------------------------------------------------
# CRITICAL 4: Judge outage != score 0; exclude from stats; never cache failures
# ---------------------------------------------------------------------------


class _FlakyJudge:
    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)
        self.telemetry = JudgeTelemetry()

    async def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> str:
        self.telemetry.calls += 1
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            self.telemetry.errors += 1
            raise nxt
        return nxt


async def test_04_judge_outage_excluded_from_stats_and_never_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = PromptItem(
        question_id="q-judge-out",
        source="dr_tulu_rl",
        prompt="Explain CRISPR.",
        kind="long_form",
        rubrics=[RubricItem(criterion="Explain Cas9.", weight=1.0)],
    )
    # 3 equal answers scored 2 (=1.0) + 1 judge 503 outage -> zero_std=True, all adv=0.
    flaky = _FlakyJudge(
        [
            '{"score": 2}',
            '{"score": 2}',
            '{"score": 2}',
            RuntimeError("HTTP 503 Service Unavailable"),
        ]
    )
    engine = PhasedRewardEngine(
        RewardConfig(stage="stage2", evolving_rubrics=False), judge=flaky
    )
    rollouts = [RolloutInfo(final_answer="Cas9 cuts DNA.") for _ in range(4)]
    res = await engine.score_group(item, rollouts, step=1)
    assert res.valid_mask == [True, True, True, False]
    assert res.zero_std is True
    assert res.advantages == [0.0, 0.0, 0.0, 0.0]

    # Non-zero-std group with 1 judge outage: build_training_examples must drop it!
    flaky2 = _FlakyJudge(['{"score": 2}', '{"score": 0}', RuntimeError("503 outage")])
    engine2 = PhasedRewardEngine(
        RewardConfig(stage="stage2", evolving_rubrics=False), judge=flaky2
    )
    res2 = await engine2.score_group(item, rollouts[:3], step=1)
    assert res2.zero_std is False
    assert res2.valid_mask == [True, True, False]
    assert res2.advantages[2] == 0.0
    ro_results = [
        RolloutResult(
            question_id=item.question_id,
            group_id=0,
            answer_kind="long_form",
            final_answer="Cas9 cuts DNA.",
            sub_questions=1,
            turns=[],
            role_sequences=[
                RoleSequence(
                    role="synthesizer",
                    prompt_ids=[1, 2],
                    output_ids=[3, 4],
                    output_log_probs=[-0.1, -0.1],
                )
            ],
            rollout_info=rollouts[i],
            wall_s=1.0,
        )
        for i in range(3)
    ]
    examples, _ = build_training_examples(
        [ScoredGroup(item=item, group_id=0, rollouts=ro_results, reward_result=res2)]
    )
    # Only the 2 validly judged rollouts enter training examples (never the 3rd!).
    assert len(examples) == 2

    # OpenAIJudgeClient MUST NEVER cache exceptions or non-JSON garbage replies.
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    db = tmp_path / "judge_cache.sqlite"
    client = OpenAIJudgeClient(
        JudgeConfig(model="gpt-6-luna", cache_path=db, max_retries=1)
    )
    try:

        async def fail_create(**_: Any) -> Any:
            raise RuntimeError("503 down")

        monkeypatch.setattr(client._client.chat.completions, "create", fail_create)
        with pytest.raises(RuntimeError):
            await client.complete(system_prompt="sys", user_prompt="usr-fail")

        async def bad_json_create(**_: Any) -> Any:
            msg = MagicMock(content="<html>502 Bad Gateway</html>")
            return MagicMock(choices=[MagicMock(message=msg)], usage=None)

        monkeypatch.setattr(client._client.chat.completions, "create", bad_json_create)
        out = await client.complete(system_prompt="sys", user_prompt="usr-bad-json")
        assert "502" in out

        # Cache table must still have 0 rows!
        conn = sqlite3.connect(str(db))
        try:
            count = conn.execute("SELECT COUNT(*) FROM judge_cache").fetchone()[0]
        finally:
            conn.close()
        assert count == 0
    finally:
        await client.close()


# ---------------------------------------------------------------------------
# CRITICAL 5: Empty answer in _score_long_group = lowest floor (-1.0), not 0.0
# ---------------------------------------------------------------------------


async def test_05_long_group_empty_answer_scores_lowest_floor() -> None:
    item = PromptItem(
        question_id="q-empty",
        source="dr_tulu_rl",
        prompt="Compare A and B.",
        kind="long_form",
        rubrics=[RubricItem(criterion="Bad claim.", weight=-1.0)],
    )
    # 3 real answers that get penalized to [-0.5, -0.25, -0.25] + 1 empty answer.
    fake = _FlakyJudge(['{"score": 1}', '{"score": 0}', '{"score": 0}'])
    engine = PhasedRewardEngine(
        RewardConfig(stage="stage2", evolving_rubrics=False), judge=fake
    )
    rollouts = [
        # score=1 -> 0.5 * (-1) = -0.5
        RolloutInfo(final_answer="Real attempt 1"),
        # score=0 -> 0.0, hallucinated URL penalty -0.25 -> -0.25
        RolloutInfo(final_answer="Real attempt 2 https://fake.example/x"),
        RolloutInfo(final_answer="Real attempt 3 https://fake.example/y"),
        # Empty answer -> MUST be -1.0, never 0.0!
        RolloutInfo(final_answer="   "),
    ]
    res = await engine.score_group(item, rollouts, step=1)
    assert res.rewards == [-0.5, -0.25, -0.25, -1.0]
    assert res.advantages[3] < -1.0
    assert all(res.advantages[i] > res.advantages[3] for i in range(3))


# ---------------------------------------------------------------------------
# CRITICAL 6: _collect_shown_urls counts ONLY tool results / successful fetches
# ---------------------------------------------------------------------------


def test_06_collect_shown_urls_ignores_user_messages_and_failed_fetches() -> None:
    body = {
        "messages": [
            {"role": "system", "content": "See https://sys.example/ignore"},
            {
                "role": "user",
                "content": (
                    "Folded browser note citing invented URL "
                    "https://invented-by-browser.example/fake"
                ),
            },
            {
                "role": "assistant",
                "content": "Trying fetches https://assistant-text.example/ignore",
                "tool_calls": [
                    {
                        "id": "call_fail",
                        "type": "function",
                        "function": {
                            "name": "fetch_page",
                            "arguments": '{"url": "https://404.example/missing"}',
                        },
                    },
                    {
                        "id": "call_mcp_err",
                        "type": "function",
                        "function": {
                            "name": "fetch_page",
                            "arguments": '{"url": "https://err.example/down"}',
                        },
                    },
                    {
                        "id": "call_pending",
                        "type": "function",
                        "function": {
                            "name": "fetch_page",
                            "arguments": '{"url": "https://pending.example/unanswered"}',
                        },
                    },
                    {
                        "id": "call_ok",
                        "type": "function",
                        "function": {
                            "name": "fetch_page",
                            "arguments": '{"url": "https://real-paper.example/good"}',
                        },
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_fail",
                "content": "[fetch_failed: HTTP 404 for https://404.example/missing]",
            },
            {
                "role": "tool",
                "tool_call_id": "call_mcp_err",
                "content": "[mcp_call_failed: timeout https://err.example/down]",
            },
            {
                "role": "tool",
                "tool_call_id": "call_ok",
                "content": "Full page body text with https://linked.example/ref.",
            },
            {
                "role": "tool",
                "tool_call_id": "call_search",
                "content": '[{"url": "https://en.wikipedia.org/wiki/Real_Page"}]',
            },
        ]
    }
    shown: set[str] = set()
    _collect_shown_urls(body, shown)
    assert shown == {
        "real-paper.example/good",
        "linked.example/ref",
        "en.wikipedia.org/wiki/real_page",
    }
    gate = compute_deterministic_gates(
        RolloutInfo(
            final_answer="See https://invented-by-browser.example/fake",
            shown_urls=shown,
        ),
        answer_kind="long_form",
    )
    assert gate.unseen_url_count == 1
    assert gate.unseen_url_penalty == 0.25
    assert gate.grounding_multiplier == 0.5


# ---------------------------------------------------------------------------
# CRITICAL 7, 8, 9, 10, HIGH 15 & By-Reading-Only #3: jobs/grpo/grpo_lib.sh
# ---------------------------------------------------------------------------


def test_07_08_09_grpo_lib_checkpoints_rubrics_and_telemetry_symmetry(
    tmp_path: Path,
) -> None:
    """Flaws 7, 8, 9: ignore/prune cut checkpoints, step-ordered rubric restore
    across n1(10)->n2(50)->n1, and symmetric telemetry paths (no shrink)."""
    lib = ROOT / "jobs/grpo/grpo_lib.sh"
    home_out = tmp_path / "home_out"
    n1 = tmp_path / "node1"
    n2 = tmp_path / "node2"

    script = f"""
set -euo pipefail
export REPO="{tmp_path}"
export HOME_OUT="{home_out}"
export NODE_OUT="{n1}"
export CKPT_QUIET_S=0
export GRPO_PY="{sys.executable}"
. "{lib}"

# --- Flaw 7: cut checkpoint-20 must NOT beat complete checkpoint-10 ---
mkdir -p "$NODE_OUT/checkpoint-10" "$NODE_OUT/checkpoint-20"
echo '{{"global_step": 10}}' > "$NODE_OUT/checkpoint-10/trainer_state.json"
echo '{{"step": 10}}' > "$NODE_OUT/rubric_buffer.json"
printf 'h\\n1\\n2\\n' > "$NODE_OUT/progress.tsv"
printf '{{"step":1}}\\n{{"step":2}}\\n{{"step":3}}\\n' > "$NODE_OUT/step_metrics.jsonl"

latest=$(grpo_latest_ckpt "$NODE_OUT")
[ "$(basename "$latest")" = "checkpoint-10" ]

grpo_mirror_state
[ -f "$HOME_OUT/resume/checkpoint-10/COMPLETE" ]
[ ! -e "$HOME_OUT/resume/checkpoint-20" ]

# Explicit attempt to mirror cut checkpoint-20 must be rejected, keeping checkpoint-10.
grpo_mirror_state "$NODE_OUT/checkpoint-20"
[ -f "$HOME_OUT/resume/checkpoint-10/COMPLETE" ]
[ ! -e "$HOME_OUT/resume/checkpoint-20" ]

# --- Flaw 8 & 9: switch to fresh node2 -> restore -> advance to step 50 ---
export NODE_OUT="{n2}"
grpo_restore_state
[ -f "$NODE_OUT/checkpoint-10/COMPLETE" ]
[ "$(wc -l < "$NODE_OUT/step_metrics.jsonl" | tr -d ' ')" = "3" ]
[ "$(wc -l < "$NODE_OUT/progress.tsv" | tr -d ' ')" = "3" ]

mkdir -p "$NODE_OUT/checkpoint-50"
echo '{{"global_step": 50}}' > "$NODE_OUT/checkpoint-50/trainer_state.json"
echo '{{"step": 50}}' > "$NODE_OUT/rubric_buffer.json"
printf '{{"step":4}}\\n' >> "$NODE_OUT/step_metrics.jsonl"
printf '3\\n' >> "$NODE_OUT/progress.tsv"
grpo_mirror_state
[ -f "$HOME_OUT/resume/checkpoint-50/COMPLETE" ]
[ "$(wc -l < "$HOME_OUT/step_metrics.jsonl" | tr -d ' ')" = "4" ]

# --- Switch BACK to stale node1 (ckpt-10, cut ckpt-20, rubric step-10, 3 lines) ---
export NODE_OUT="{n1}"
# Even a premature mirror from stale node1 must NOT clobber home step-50 or shrink logs!
grpo_mirror_state
grep -q '"step": 50' "$HOME_OUT/resume/rubric_buffer.json"
[ -f "$HOME_OUT/resume/checkpoint-50/COMPLETE" ]
[ "$(wc -l < "$HOME_OUT/step_metrics.jsonl" | tr -d ' ')" = "4" ]

# Restore on node1 must prune cut ckpt-20, replace ckpt-10 with ckpt-50,
# overwrite stale step-10 rubric_buffer.json with step-50, and restore 4 lines!
grpo_restore_state
[ ! -e "$NODE_OUT/checkpoint-20" ]
[ ! -e "$NODE_OUT/checkpoint-10" ]
[ -f "$NODE_OUT/checkpoint-50/COMPLETE" ]
grep -q '"step": 50' "$NODE_OUT/rubric_buffer.json"
[ "$(wc -l < "$NODE_OUT/step_metrics.jsonl" | tr -d ' ')" = "4" ]
[ "$(wc -l < "$NODE_OUT/progress.tsv" | tr -d ' ')" = "4" ]
"""
    res = _run_bash(script)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"


def test_10_grpo_lib_wal_sqlite_backup_preserves_live_wal_rows(tmp_path: Path) -> None:
    """Flaw 10: mirroring a live WAL SQLite DB with uncheckpointed -wal frames
    must produce a readable self-contained copy with all tables & rows."""
    lib = ROOT / "jobs/grpo/grpo_lib.sh"
    home_out = tmp_path / "home_out"
    node_out = tmp_path / "node_out"
    node_out.mkdir(parents=True)

    db_path = node_out / "judge_cache.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute(
        "CREATE TABLE judge_cache (cache_key TEXT PRIMARY KEY, response TEXT NOT NULL)"
    )
    conn.execute("INSERT INTO judge_cache VALUES ('k1', '{\"score\": 2}')")
    conn.commit()
    # Confirm WAL file holds the uncheckpointed schema/data while writer stays open.
    assert Path(f"{db_path}-wal").stat().st_size > 0

    try:
        res = _run_bash(
            f"""
set -euo pipefail
export REPO="{tmp_path}"
export HOME_OUT="{home_out}"
export NODE_OUT="{node_out}"
export CKPT_QUIET_S=0
export GRPO_PY="{sys.executable}"
. "{lib}"
grpo_mirror_state
"""
        )
        assert res.returncode == 0, res.stderr
    finally:
        conn.close()

    mirrored = home_out / "resume" / "judge_cache.sqlite"
    assert mirrored.is_file()
    assert not Path(f"{mirrored}-wal").exists()
    check_conn = sqlite3.connect(str(mirrored))
    try:
        rows = check_conn.execute(
            "SELECT cache_key, response FROM judge_cache"
        ).fetchall()
    finally:
        check_conn.close()
    assert rows == [("k1", '{"score": 2}')]


def test_15_grpo_lib_uses_mas_cache_db_not_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Flaw 15: grpo_lib.sh must export MAS_CACHE_DB (read by mas-deepr Settings)."""
    text = (ROOT / "jobs/grpo/grpo_lib.sh").read_text(encoding="utf-8")
    assert "MAS_CACHE_DB" in text
    assert "MAS_CACHE_PATH" not in text
    target = tmp_path / "mcp_cache.sqlite"
    monkeypatch.setenv("MAS_CACHE_DB", str(target))
    assert Settings().cache_db == target


def test_bro3_mcp_watchdog_restarts_dead_process(tmp_path: Path) -> None:
    """By-Reading-Only #3: watchdog restarts MCP when process dies or stalls."""
    lib = ROOT / "jobs/grpo/grpo_lib.sh"
    fake_mas = tmp_path / "mas"
    (fake_mas / "scripts").mkdir(parents=True)
    # Fake MCP server that sleeps forever and logs its own PID.
    (fake_mas / "scripts" / "run_mcp_server.py").write_text(
        "import os, time\n"
        "print(f'FAKE_MCP_UP pid={os.getpid()}', flush=True)\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    # Stub preflight package on PYTHONPATH so preflight mcp returns 0 immediately.
    stub_pkg = tmp_path / "stub_src" / "mas_deepr_eden" / "sft"
    stub_pkg.mkdir(parents=True)
    (tmp_path / "stub_src" / "mas_deepr_eden" / "__init__.py").write_text("")
    (stub_pkg / "__init__.py").write_text("")
    (stub_pkg / "preflight.py").write_text("raise SystemExit(0)\n")

    script = f"""
set -euo pipefail
export REPO="{tmp_path}"
export SRC="{tmp_path}/stub_src_parent"
mkdir -p "$SRC"
ln -s "{tmp_path}/stub_src" "$SRC/src"
export HOME_OUT="{tmp_path}/home"
export NODE_OUT="{tmp_path}/node"
export GRPO_MCP_BOOT_S=1
export GRPO_WATCHDOG_POLL_S=1
export GRPO_MCP_STALL_DUMP_S=1
export GRPO_MCP_STALL_RESTART_S=2
free_port() {{
  echo 18765
}}
. "{lib}"
trap 'grpo_stop_mcp' EXIT
grpo_start_mcp_with_watchdog "{sys.executable}" "{fake_mas}" "{tmp_path}/logs"
pid1=$(cat "$NODE_OUT/mcp.pid")
kill -9 "$pid1"
sleep 2
pid2=$(cat "$NODE_OUT/mcp.pid")
[ "$pid1" != "$pid2" ]
kill -0 "$pid2"
"""
    res = _run_bash(script)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"


# ---------------------------------------------------------------------------
# HIGH 11, 12, 13, 14 & By-Reading-Only #4: Spikes & Gate A
# ---------------------------------------------------------------------------


def test_11_spike_verl_separate_async_sets_nccl_backend() -> None:
    """Flaw 11: veRL separate_async must set checkpoint_engine.backend=nccl."""
    text = (ROOT / "jobs/grpo/spikes/spike_verl.sh").read_text(encoding="utf-8")
    assert "actor_rollout_ref.rollout.checkpoint_engine.backend=nccl" in text


def test_12_all_spikes_gate_done_on_summary_gate_a_pass(tmp_path: Path) -> None:
    """Flaw 12: DONE must ONLY be written if summary.json gate_a.gate_a_pass is True."""
    for name in ("spike_trl_8b.sh", "spike_open_instruct.sh", "spike_verl.sh"):
        text = (ROOT / "jobs/grpo/spikes" / name).read_text(encoding="utf-8")
        assert "spike_gate_a_passed" in text, f"{name} does not gate DONE on gate_a"

    fail_sum = tmp_path / "fail.json"
    fail_sum.write_text(
        json.dumps(
            {"gate_a": {"gate_a_pass": False, "reasons": ["learner_peak_gib=85>78"]}}
        )
    )
    pass_sum = tmp_path / "pass.json"
    pass_sum.write_text(json.dumps({"gate_a": {"gate_a_pass": True, "reasons": []}}))

    res = _run_bash(
        f"""
set -euo pipefail
spike_gate_a_passed() {{
  local py_bin=$1 summary=$2
  [ -s "$summary" ] || return 1
  "$py_bin" - "$summary" <<'PY'
import json, sys
d = json.loads(open(sys.argv[1], encoding="utf-8").read())
sys.exit(0 if d.get("gate_a", {{}}).get("gate_a_pass") is True else 1)
PY
}}
! spike_gate_a_passed "{sys.executable}" "{fail_sum}"
spike_gate_a_passed "{sys.executable}" "{pass_sum}"
"""
    )
    assert res.returncode == 0, res.stderr


def test_13_gate_a_requires_measured_replica_match_and_sync_seconds() -> None:
    """Flaw 13: SKIPPED / INTERNAL_* must FAIL Gate A; sync_seconds checked."""
    for bad_status in (
        "SKIPPED",
        "FAILED",
        "UNVERIFIED",
        "INTERNAL_NCCL_OK",
        "INTERNAL_SYNC_OK",
        "COMPARE_FAILED",
        "REPLICAS_MISMATCH",
    ):
        g = evaluate_gate_a(
            train_ok=True,
            resume_ok=True,
            learner_peak_gib=60.0,
            sync_status=bad_status,
        )
        assert g["gate_a_pass"] is False, f"{bad_status} unexpectedly passed Gate A"

    # Measured REPLICAS_MATCH passes when sync_seconds <= 15s, fails when > 15s.
    ok = evaluate_gate_a(
        train_ok=True,
        resume_ok=True,
        learner_peak_gib=60.0,
        sync_status="REPLICAS_MATCH",
        sync_seconds=4.2,
    )
    assert ok["gate_a_pass"] is True

    slow = evaluate_gate_a(
        train_ok=True,
        resume_ok=True,
        learner_peak_gib=60.0,
        sync_status="REPLICAS_MATCH",
        sync_seconds=19.5,
    )
    assert slow["gate_a_pass"] is False
    assert any("sync_seconds" in r for r in slow["reasons"])

    # Log parser extracts real sync durations from engine logs.
    assert (
        parse_sync_seconds("time/broadcast_weights: 2.34\ntime/broadcast_weights: 3.1")
        == 3.1
    )
    assert parse_sync_seconds("timing_s/update_weights: 5.5") == 5.5
    assert parse_sync_seconds("no timing here") is None

    # open-instruct & veRL spike scripts must not emit fake INTERNAL_*_OK verdicts.
    assert "INTERNAL_NCCL_OK" not in (
        ROOT / "jobs/grpo/spikes/spike_open_instruct.sh"
    ).read_text(encoding="utf-8")
    assert "INTERNAL_SYNC_OK" not in (
        ROOT / "jobs/grpo/spikes/spike_verl.sh"
    ).read_text(encoding="utf-8")


def test_14_learner_peak_uses_only_learner_gpus_not_vllm(tmp_path: Path) -> None:
    """Flaw 14: disaggregated learner peak must exclude vLLM's reservation."""
    csv0 = tmp_path / "gpu0.csv"  # vLLM node: 77.97 GiB
    csv1 = tmp_path / "gpu1.csv"  # learner node: 60.0 GiB
    csv0.write_text(
        "2026/12/27 10:00:00, 0, 50 %, 79841 MiB\n"
        "2026/12/27 10:00:05, 1, 50 %, 79800 MiB\n",
        encoding="utf-8",
    )
    csv1.write_text(
        "2026/12/27 10:00:00, 0, 95 %, 61440 MiB\n"
        "2026/12/27 10:00:05, 1, 95 %, 60000 MiB\n",
        encoding="utf-8",
    )

    oi_log = (
        "(LLMRayActor pid=100, ip=10.0.0.1) vLLM engine ready\n"
        "(PolicyTrainerRayGroup pid=200, ip=10.0.0.2) step=1 loss=0.2\n"
    )
    gpus = detect_learner_gpus(
        oi_log, node0_hosts=["10.0.0.1"], node1_hosts=["10.0.0.2"], ngpus_per_node=2
    )
    assert gpus == ["node1:0", "node1:1"]

    summary = build_spike_summary(
        engine="open-instruct",
        model="Qwen/Qwen3-8B",
        mode="fsdp2",
        train_ok=True,
        resume_ok=True,
        sync_status="REPLICAS_MATCH",
        node0_gpu_csv=csv0,
        node1_gpu_csv=csv1,
        learner_gpus=gpus,
    )
    assert summary["learner_peak_gib"] == 60.0
    assert summary["rollout_peak_gib"] == pytest.approx(77.97, abs=0.02)
    assert summary["gate_a"]["gate_a_pass"] is True

    # Single-node mixed GPU case (node0:0=77.97 vLLM, node0:1=60.0 learner).
    mixed_csv = tmp_path / "mixed.csv"
    mixed_csv.write_text(
        "2026/12/27 10:00:00, 0, 50 %, 79841 MiB\n"
        "2026/12/27 10:00:00, 1, 95 %, 61440 MiB\n",
        encoding="utf-8",
    )
    mixed_sum = build_spike_summary(
        engine="verl",
        model="Qwen/Qwen3-8B",
        mode="separate_async",
        train_ok=True,
        resume_ok=True,
        sync_status="REPLICAS_MATCH",
        node0_gpu_csv=mixed_csv,
        learner_gpus=["node0:1"],
    )
    assert mixed_sum["learner_peak_gib"] == 60.0
    assert mixed_sum["rollout_peak_gib"] == pytest.approx(77.97, abs=0.02)

    # Missing node1 learner CSV must NOT silently fall back to node0 vLLM CSV!
    missing_learner = build_spike_summary(
        engine="trl",
        model="Qwen/Qwen3-8B",
        mode="fsdp2_offload",
        train_ok=True,
        resume_ok=True,
        sync_status="REPLICAS_MATCH",
        node0_gpu_csv=csv0,
        node1_gpu_csv=None,
        learner_node="node1",
    )
    assert missing_learner["learner_peak_gib"] == 0.0
    assert missing_learner["gate_a"]["gate_a_pass"] is False


def test_bro4_build_async_grpo_kwargs_warns_and_rejects_missing_required(
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    """By-Reading-Only #4: warn on dropped optional fields, fail on required."""
    mod = _load_spike_trl_module()

    @dataclasses.dataclass
    class MinimalCfg:
        output_dir: str = ""
        max_steps: int = 1
        vllm_server_base_url: str = ""

    # Mode bnb8bit REQUIRES `optim` -> must raise instead of silently dropping it.
    with pytest.raises(ValueError, match="optim"):
        mod.build_async_grpo_kwargs(
            MinimalCfg,
            output_dir="/tmp/o",
            max_steps=3,
            vllm_url="http://10.0.0.1:8000",
            mode="bnb8bit",
            max_completion_len=1024,
            token_budget=8192,
            lr=1e-6,
        )

    # Optional fields dropped -> loud warning + SPIKE_WARN stdout line.
    with caplog.at_level("WARNING"):
        kw = mod.build_async_grpo_kwargs(
            MinimalCfg,
            output_dir="/tmp/o",
            max_steps=3,
            vllm_url="http://10.0.0.1:8000",
            mode="fsdp2_offload",
            max_completion_len=1024,
            token_budget=8192,
            lr=1e-6,
        )
    assert "token_budget" not in kw
    assert "SPIKE_WARN dropped_config_fields=" in capsys.readouterr().out
    assert any("does not support fields" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# MEDIUM 16, 17, 18, 19, 20: Decontam, RL Prompts, Reachability, Metrics
# ---------------------------------------------------------------------------


def test_16_decontam_includes_simpleqa_loader(tmp_path: Path) -> None:
    """Flaw 16: SimpleQA must be in EVAL_LOADERS and block leaked prompts."""
    assert "simpleqa" in EVAL_LOADERS
    csv_path = tmp_path / "simple_qa_test_set.csv"
    csv_path.write_text(
        "metadata,problem,answer\n"
        '"{}",Who won the 1962 Nobel Prize in Chemistry?,Max Perutz and John Kendrew\n',
        encoding="utf-8",
    )
    settings = Settings(data_dir=tmp_path)
    qs = EVAL_LOADERS["simpleqa"](settings)
    assert len(qs) == 1 and qs[0].source == "simpleqa"

    idx = load_eval_index(
        settings,
        loaders={"simpleqa": EVAL_LOADERS["simpleqa"]},
        strict_sources=("simpleqa",),
    )
    hit = check_text("Who won the 1962 Nobel Prize in Chemistry?", idx)
    assert hit.contaminated and hit.source == "simpleqa"


def test_17_prompts_rejects_missing_exclude_and_skipped_eval_cache(
    tmp_path: Path,
) -> None:
    """Flaw 17: missing exclude file raises FileNotFoundError; cached eval index
    with skipped sources or missing strict_sources is never silently reused."""
    with pytest.raises(FileNotFoundError, match=r"missing_sft\.jsonl"):
        load_exclusions([tmp_path / "missing_sft.jsonl"])

    # Cached index where a source was skipped (HTTP 503) must NOT be reused.
    cache = tmp_path / "eval_index.json"
    bad_cached = EvalIndex(sources={"frames": 10}, skipped={"research_qa": "HTTP 503"})
    bad_cached.save(cache)

    def broken(_: Settings) -> list[Question]:
        raise RuntimeError("HTTP 503")

    def ok(src: str) -> Any:
        return lambda _: [
            Question(question_id="1", source=src, split="test", prompt=f"Q {src}")
        ]

    with pytest.raises(RuntimeError, match="research_qa"):
        load_eval_index(
            Settings(data_dir=tmp_path),
            cache_path=cache,
            loaders={
                "frames": ok("frames"),
                "research_qa": broken,
                "health_bench": ok("health_bench"),
                "simpleqa": ok("simpleqa"),
            },
            strict_sources=REQUIRED_EVAL_SOURCES,
        )

    # Cached index missing a newly-required source (simpleqa) must rebuild too!
    stale_cache = tmp_path / "stale_eval_index.json"
    EvalIndex(sources={"frames": 1, "research_qa": 1, "health_bench": 1}).save(
        stale_cache
    )
    rebuilt = load_eval_index(
        Settings(data_dir=tmp_path),
        cache_path=stale_cache,
        loaders={s: ok(s) for s in REQUIRED_EVAL_SOURCES},
        strict_sources=REQUIRED_EVAL_SOURCES,
    )
    assert set(REQUIRED_EVAL_SOURCES).issubset(rebuilt.sources)


def test_18_prompts_ngram_excludes_sft_overlap_and_lower_n_long_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Flaw 18: >=50% 8-gram overlap with SFT prompts is excluded; default
    n_long < 1908; load_short_rl_candidates properly converts Question objects."""
    sft_prompt = (
        "Compare transformer attention complexity and memory bottlenecks across "
        "long context biomedical literature retrieval benchmarks."
    )
    # Near-duplicate OpenScholar RL prompt (not exact match, shares >50% 8-grams).
    near_dup_rl = (
        "Please compare transformer attention complexity and memory bottlenecks "
        "across long context biomedical literature retrieval benchmarks in detail."
    )
    clean_rl = (
        "Evaluate cryogenic electron microscopy resolution improvements for "
        "membrane protein complexes discovered after 2020."
    )
    long_cands = [
        PromptItem(
            question_id="drtulu-rl-openscholar-00001",
            source="dr_tulu_rl",
            prompt=near_dup_rl,
            kind="long_form",
            rubrics=[RubricItem(criterion="C1", weight=1.0)],
            metadata={"drtulu_rl_subsource": "openscholar"},
        ),
        PromptItem(
            question_id="drtulu-rl-openscholar-00002",
            source="dr_tulu_rl",
            prompt=clean_rl,
            kind="long_form",
            rubrics=[RubricItem(criterion="C2", weight=1.0)],
            metadata={"drtulu_rl_subsource": "openscholar"},
        ),
    ]
    _, stage2, report = build_rl_pools(
        short_candidates=[],
        long_candidates=long_cands,
        eval_index=build_index({}),
        exclude_norms={sft_prompt.lower()},
    )
    assert [x.question_id for x in stage2] == ["drtulu-rl-openscholar-00002"]
    assert report.dropped_excluded["dr_tulu_rl/openscholar"] == 1

    # Default --n-long must be safely below the ~1,908 available academic rows.
    assert DEFAULT_N_LONG < 1908
    task_spec = json.loads(
        (ROOT / "configs/tasks/milestone3/prep-rl-pool.json").read_text(
            encoding="utf-8"
        )
    )
    assert int(task_spec["env"]["N_LONG"]) < 1908
    assert "N_LONG=${N_LONG:-1800}" in (ROOT / "jobs/grpo/prep_rl_pool.sh").read_text(
        encoding="utf-8"
    )

    # Bonus regression: load_short_rl_candidates converts Questions cleanly & drops val.
    import mas_deepr.data as md_data

    import mas_deepr_eden.data.extra_sources as extra_src

    monkeypatch.setattr(
        md_data,
        "load_musique",
        lambda s: [
            Question(
                question_id="musique-3hop__1",
                source="musique",
                split="train",
                prompt="Q1?",
                answer="A1",
            )
        ],
    )
    monkeypatch.setattr(
        extra_src,
        "load_twowiki",
        lambda s: [
            Question(
                question_id="2wiki-1",
                source="2wiki",
                split="train",
                prompt="Q2?",
                answer="A2",
            )
        ],
    )
    monkeypatch.setattr(
        extra_src,
        "load_bioasq",
        lambda s: [
            Question(
                question_id="bioasq-1",
                source="bioasq",
                split="train",
                prompt="Q3?",
                answer="A3",
            ),
            Question(
                question_id="bioasq-val",
                source="bioasq",
                split="val",
                prompt="Val Q?",
                answer="Val A",
            ),
        ],
    )
    loaded = load_short_rl_candidates(include_hotpotqa=False)
    assert all(isinstance(x, PromptItem) for x in loaded)
    assert [x.question_id for x in loaded] == ["musique-3hop__1", "2wiki-1", "bioasq-1"]


async def test_19_check_reachability_uses_mcp_client_and_counts_errors(
    tmp_path: Path,
) -> None:
    """Flaw 19: check_reachability uses MCP client (not raw post) & counts errors."""
    items = [
        PromptItem(
            question_id=f"drtulu-rl-scholarqa-{i:05d}",
            source="dr_tulu_rl",
            prompt=f"Academic topic number {i} on protein folding",
            kind="long_form",
            rubrics=[RubricItem(criterion="C", weight=1.0)],
            metadata={"drtulu_rl_subsource": "scholarqa"},
        )
        for i in range(4)
    ]
    p_file = tmp_path / "rl.jsonl"
    p_file.write_text("\n".join(x.model_dump_json() for x in items) + "\n")

    outcomes: list[object] = [
        [{"title": "Paper", "url": "https://doi.org/10.1000/1"}],
        [],
        "[mcp_call_failed: timeout]",
        RuntimeError("connection refused"),
    ]
    called_tools: list[str] = []

    async def fake_caller(name: str, args: dict[str, object]) -> object:
        called_tools.append(name)
        nxt = outcomes.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    res = await check_reachability(
        p_file, mcp_url="http://127.0.0.1:9999/mcp", n=4, caller=fake_caller
    )
    assert called_tools == ["semantic_scholar_search"] * 4
    assert res["n_probed"] == 4
    assert res["hits"] == 1
    assert res["reachable_pct"] == 25.0
    assert res["errors"] == 2


def test_20_aggregate_step_metrics_aggregates_over_all_groups() -> None:
    """Flaw 20: rubric/judge/reward metrics aggregate across ALL groups."""
    item_l = PromptItem(
        question_id="ql",
        source="dr_tulu_rl",
        prompt="Long Q",
        kind="long_form",
        rubrics=[RubricItem(criterion="C", weight=1.0)],
    )
    item_s = PromptItem(
        question_id="qs",
        source="musique",
        prompt="Short Q",
        kind="short_form",
        answer="A",
    )

    def _ro(qid: str, kind: Any) -> RolloutResult:
        return RolloutResult(
            question_id=qid,
            group_id=0,
            answer_kind=kind,
            final_answer="FINAL ANSWER: A",
            sub_questions=1,
            turns=[],
            role_sequences=[
                RoleSequence(
                    role="synthesizer",
                    prompt_ids=[1, 2],
                    output_ids=[3, 4],
                    output_log_probs=[-0.1, -0.1],
                )
            ],
            rollout_info=RolloutInfo(final_answer="FINAL ANSWER: A"),
            wall_s=1.0,
        )

    g0 = ScoredGroup(
        item=item_l,
        group_id=0,
        rollouts=[_ro("ql", "long_form")],
        reward_result=GroupRewardResult(
            rewards=[0.8],
            advantages=[0.0],
            zero_std=True,
            all_zero=False,
            new_pos_rubrics=2,
            new_neg_rubrics=1,
            pruned_rubrics=1,
            metrics={
                "reward/persistent_mean": 0.9,
                "rubrics/new_pos": 2.0,
                "rubrics/new_neg": 1.0,
                "rubrics/pruned": 1.0,
                "rubrics/kept_evolving": 3.0,
                "rubrics/queries": 10.0,
                "rubrics/active_mean": 3.5,
                "judge/calls": 12.0,
                "judge/cache_hits": 4.0,
                "judge/cost_usd": 0.008,
                "judge/latency_s_mean": 1.2,
            },
        ),
    )
    g1 = ScoredGroup(
        item=item_l,
        group_id=1,
        rollouts=[_ro("ql", "long_form")],
        reward_result=GroupRewardResult(
            rewards=[0.4],
            advantages=[0.0],
            zero_std=True,
            all_zero=False,
            new_pos_rubrics=1,
            new_neg_rubrics=0,
            pruned_rubrics=2,
            metrics={
                "reward/persistent_mean": 0.5,
                "rubrics/new_pos": 1.0,
                "rubrics/new_neg": 0.0,
                "rubrics/pruned": 2.0,
                "rubrics/kept_evolving": 1.0,
                "rubrics/queries": 8.0,  # out-of-order earlier snapshot
                "rubrics/active_mean": 2.0,
                "judge/calls": 8.0,
                "judge/cache_hits": 2.0,
                "judge/cost_usd": 0.005,
                "judge/latency_s_mean": 0.8,
            },
        ),
    )
    # Last group is short_form with NO rubric or judge metrics!
    g2 = ScoredGroup(
        item=item_s,
        group_id=2,
        rollouts=[_ro("qs", "short_form")],
        reward_result=GroupRewardResult(
            rewards=[1.0],
            advantages=[0.0],
            zero_std=True,
            all_zero=False,
            metrics={"reward/short_em": 1.0},
        ),
    )

    m = aggregate_step_metrics([g0, g1, g2])
    assert m["rubrics/new_pos"] == 3.0
    assert m["rubrics/new_neg"] == 1.0
    assert m["rubrics/pruned"] == 3.0
    assert m["rubrics/kept_evolving"] == 2.0
    assert m["rubrics/queries"] == 10.0
    assert m["rubrics/active_mean"] == 3.5
    assert m["reward/persistent_mean"] == 0.7
    assert m["reward/short_em"] == 1.0
    assert m["judge/calls"] == 12.0
    assert m["judge/cost_usd"] == 0.008
    assert m["judge/cache_hit_pct"] == 25.0
    assert m["judge/latency_s_mean"] == 1.0


# ---------------------------------------------------------------------------
# LOW & By-Reading-Only #1: enable_thinking=False, bridge formatting, semaphore
# ---------------------------------------------------------------------------


def test_low_render_prompt_passes_enable_thinking_false() -> None:
    """LOW: render_prompt passes enable_thinking=False when chat_template is None."""
    tok = _RecordingTokenizer()
    render_prompt(
        tok,
        {"messages": [{"role": "user", "content": "hi"}]},
        enable_thinking=False,
        chat_template=None,
    )
    assert tok.calls[-1]["enable_thinking"] is False

    # Also verify on real Qwen/Qwen3-8B tokenizer if cached locally.
    from transformers import AutoTokenizer

    try:
        q8: Any = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", local_files_only=True)
    except Exception:
        return
    ids = render_prompt(
        q8,
        {"messages": [{"role": "user", "content": "hi"}]},
        enable_thinking=False,
        chat_template=None,
    )
    decoded = q8.decode(ids, skip_special_tokens=False)
    assert "<think>\n\n</think>\n\n" in decoded


async def test_low_bridge_handles_compact_json_empty_think_and_blank_line() -> None:
    """LOW: compact JSON args, empty <think></think>, and blank line before tool call
    parse cleanly per turn without corrupting turn token records."""
    replies = [
        '<think></think>\n\nIntro.\n\n<tool_call>\n{"name":"f","arguments":{"a":1}}\n</tool_call><|im_end|>'
    ]

    class _RawTok(_RecordingTokenizer):
        def decode(self, ids: Any, *, skip_special_tokens: bool = False) -> str:
            return replies[0]

    async def sampler(prompt_ids: list[int]) -> _StubTurn:
        return _StubTurn(
            prompt_ids=prompt_ids, output_ids=[1, 2, 3], output_log_probs=[-0.1] * 3
        )

    transport = TokenBridgeTransport(_RawTok(), sampler, enable_thinking=True)
    async with httpx.AsyncClient(transport=transport) as client:
        with collect_turns() as turns:
            resp = await client.post(
                "http://bridge/v1/chat/completions",
                json={
                    "model": "policy",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
    assert resp.status_code == 200
    msg = resp.json()["choices"][0]["message"]
    assert msg["content"] == "Intro."
    assert msg["tool_calls"][0]["function"]["name"] == "f"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"a": 1}
    assert len(turns) == 1 and turns[0].output_ids == [1, 2, 3]


async def test_bro1_judge_semaphore_released_during_retry_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """By-Reading-Only #1: semaphore must NOT be held during retry backoff."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = OpenAIJudgeClient(
        JudgeConfig(model="gpt-6-luna", max_concurrency=1, max_retries=2)
    )
    events: list[str] = []
    call1_attempts = {"n": 0}

    async def fake_create(**kwargs: Any) -> Any:
        prompt = kwargs["messages"][1]["content"]
        if prompt == "req1":
            call1_attempts["n"] += 1
            if call1_attempts["n"] == 1:
                events.append("req1_fail")
                raise RuntimeError("429 rate limit")
            events.append("req1_retry_ok")
        else:
            events.append("req2_ok")
        msg = MagicMock(content='{"score": 2}')
        return MagicMock(choices=[MagicMock(message=msg)], usage=None)

    monkeypatch.setattr(client._client.chat.completions, "create", fake_create)
    try:
        t1 = asyncio.create_task(client.complete(system_prompt="s", user_prompt="req1"))
        # Let req1 hit its transient failure and enter tenacity backoff (~1s).
        await asyncio.sleep(0.05)
        t2 = asyncio.create_task(client.complete(system_prompt="s", user_prompt="req2"))
        r2 = await asyncio.wait_for(t2, timeout=0.5)
        r1 = await asyncio.wait_for(t1, timeout=5.0)
        assert r1 == '{"score": 2}' and r2 == '{"score": 2}'
        # req2 MUST complete BEFORE req1's retry fires (proves semaphore was released!).
        assert events == ["req1_fail", "req2_ok", "req1_retry_ok"]
    finally:
        await client.close()


# ---------------------------------------------------------------------------
# PR #13 Re-test Regressions (Items 1-5)
# ---------------------------------------------------------------------------


def test_retest_01_grpo_lib_default_60s_quiet_restore_resume_and_final_mirror(
    tmp_path: Path,
) -> None:
    """PR #13 re-test #1: default CKPT_QUIET_S=60 applies ONLY to --quiet
    background mirror; restore, resume, and final mirror use marker only and
    never delete a newer node checkpoint."""
    lib = ROOT / "jobs/grpo/grpo_lib.sh"
    home_out = tmp_path / "home_out"
    n_fresh = tmp_path / "node_fresh"
    n_ahead = tmp_path / "node_ahead"

    # Seed home with complete checkpoint-40.
    ckpt40 = home_out / "resume" / "checkpoint-40"
    ckpt40.mkdir(parents=True)
    (ckpt40 / "trainer_state.json").write_text('{"global_step": 40}\n')
    (ckpt40 / "COMPLETE").write_text("")

    script = f"""
set -euo pipefail
export REPO="{tmp_path}"
export HOME_OUT="{home_out}"
export NODE_OUT="{n_fresh}"
export GRPO_PY="{sys.executable}"
unset CKPT_QUIET_S
. "{lib}"
[ "$CKPT_QUIET_S" = "60" ]

# 1. Fresh node restores checkpoint-40 and IMMEDIATELY finds it (no 60s wait!).
grpo_restore_state
got=$(grpo_latest_ckpt "$NODE_OUT")
[ "$(basename "$got")" = "checkpoint-40" ]

# 2. Node has fresh checkpoint-50 (age 0s < 60s), home has older checkpoint-40:
#    grpo_restore_state MUST keep checkpoint-50 (never rm -rf it!).
export NODE_OUT="{n_ahead}"
mkdir -p "$NODE_OUT/checkpoint-50"
echo '{{"global_step": 50}}' > "$NODE_OUT/checkpoint-50/trainer_state.json"
grpo_restore_state
[ -f "$NODE_OUT/checkpoint-50/trainer_state.json" ]
[ "$(basename "$(grpo_latest_ckpt "$NODE_OUT")")" = "checkpoint-50" ]

# 3. Background --quiet mirror skips fresh checkpoint-50 (< 60s old).
grpo_mirror_state --quiet
[ ! -e "$HOME_OUT/resume/checkpoint-50" ]
[ -f "$HOME_OUT/resume/checkpoint-40/COMPLETE" ]

# 4. Final mirror (without --quiet) at job stop mirrors fresh checkpoint-50 immediately!
grpo_mirror_state
[ -f "$HOME_OUT/resume/checkpoint-50/COMPLETE" ]

# 5. Background --quiet mirror DOES mirror checkpoint-60 once older than 60s.
mkdir -p "$NODE_OUT/checkpoint-60"
echo '{{"global_step": 60}}' > "$NODE_OUT/checkpoint-60/trainer_state.json"
grpo_mirror_state --quiet
[ ! -e "$HOME_OUT/resume/checkpoint-60" ]
"{sys.executable}" - "$NODE_OUT/checkpoint-60/trainer_state.json" <<'PY'
import os, sys, time
t = time.time() - 90
os.utime(sys.argv[1], (t, t))
PY
grpo_mirror_state --quiet
[ -f "$HOME_OUT/resume/checkpoint-60/COMPLETE" ]
"""
    res = _run_bash(script)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"


def test_retest_02_grpo_lib_rubric_step_without_any_checkpoint(tmp_path: Path) -> None:
    """PR #13 re-test #2: _grpo_file_step reads/writes rubric_buffer.json.step
    consistently so old rubrics never overwrite new ones even with ZERO checkpoints."""
    lib = ROOT / "jobs/grpo/grpo_lib.sh"
    home_out = tmp_path / "home_out"
    n1 = tmp_path / "node1"
    n2 = tmp_path / "node2"

    script = f"""
set -euo pipefail
export REPO="{tmp_path}"
export HOME_OUT="{home_out}"
export NODE_OUT="{n1}"
export GRPO_PY="{sys.executable}"
. "{lib}"

# Node 1 at step 5 with NO checkpoint anywhere.
mkdir -p "$NODE_OUT"
echo '{{"step": 5}}' > "$NODE_OUT/status.json"
echo '{{"rubrics": "step-5"}}' > "$NODE_OUT/rubric_buffer.json"
grpo_mirror_state
[ "$(_grpo_file_step "$HOME_OUT/resume/rubric_buffer.json")" = "5" ]
[ "$(_grpo_file_step "$NODE_OUT/rubric_buffer.json")" = "5" ]

# Fresh Node 2 restores step-5 rubrics, advances to step 25 (still NO checkpoint).
export NODE_OUT="{n2}"
grpo_restore_state
grep -q '"step-5"' "$NODE_OUT/rubric_buffer.json"
echo '{{"step": 25}}' > "$NODE_OUT/status.json"
echo '{{"rubrics": "step-25"}}' > "$NODE_OUT/rubric_buffer.json"
grpo_mirror_state
[ "$(_grpo_file_step "$HOME_OUT/resume/rubric_buffer.json")" = "25" ]
grep -q '"step-25"' "$HOME_OUT/resume/rubric_buffer.json"

# Stale Node 1 (still step 5, NO checkpoint) attempts mirror -> MUST NOT overwrite 25!
export NODE_OUT="{n1}"
grpo_mirror_state
grep -q '"step-25"' "$HOME_OUT/resume/rubric_buffer.json"
[ "$(_grpo_file_step "$HOME_OUT/resume/rubric_buffer.json")" = "25" ]

# Restore on stale Node 1 -> MUST upgrade rubric_buffer.json from step 5 to step 25!
grpo_restore_state
grep -q '"step-25"' "$NODE_OUT/rubric_buffer.json"
[ "$(_grpo_file_step "$NODE_OUT/rubric_buffer.json")" = "25" ]
"""
    res = _run_bash(script)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"


def test_retest_03_mcp_watchdog_separate_stack_log_and_probe_before_restart(
    tmp_path: Path,
) -> None:
    """PR #13 re-test #3: SIGUSR2 dumps to a separate stack log (never resetting
    watched log mtime); watchdog probes before restart so hung servers restart
    while healthy idle servers are kept alive."""
    lib = ROOT / "jobs/grpo/grpo_lib.sh"
    fake_mas = tmp_path / "mas"
    (fake_mas / "scripts").mkdir(parents=True)
    (fake_mas / "scripts" / "run_mcp_server.py").write_text(
        "import os, time\n"
        "print(f'FAKE_MCP_UP pid={os.getpid()}', flush=True)\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )

    # --- Case A: Hung server (startup preflight OK, watchdog probe FAILS) ---
    stub_hung = tmp_path / "stub_hung"
    pkg_h = stub_hung / "src" / "mas_deepr_eden" / "sft"
    pkg_h.mkdir(parents=True)
    (stub_hung / "src" / "mas_deepr_eden" / "__init__.py").write_text("")
    (pkg_h / "__init__.py").write_text("")
    probe_flag = tmp_path / "probe_hung_flag"
    # First call (startup preflight) creates flag and returns 0; later probes fail!
    (pkg_h / "preflight.py").write_text(
        "from pathlib import Path\n"
        f"p = Path({str(probe_flag)!r})\n"
        "if not p.exists():\n"
        "    p.write_text('started')\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n",
        encoding="utf-8",
    )

    script_hung = f"""
set -euo pipefail
unset SLURM_JOB_ID  # log names fall back to "manual" only outside Slurm
export REPO="{tmp_path}/hung_repo"
export SRC="{stub_hung}"
export HOME_OUT="{tmp_path}/hung_home"
export NODE_OUT="{tmp_path}/hung_node"
export GRPO_MCP_BOOT_S=1
export GRPO_WATCHDOG_POLL_S=1
export GRPO_MCP_STALL_DUMP_S=1
export GRPO_MCP_STALL_RESTART_S=2
free_port() {{ echo 18766; }}
. "{lib}"
trap 'grpo_stop_mcp' EXIT
grpo_start_mcp_with_watchdog "{sys.executable}" "{fake_mas}" "{tmp_path}/hung_logs"
pid1=$(cat "$NODE_OUT/mcp.pid")
# Wait long enough for dump (>1s), restart (>2s), probe failure, and relaunch.
sleep 6
pid2=$(cat "$NODE_OUT/mcp.pid")
# Stack dump must have landed in separate mcp-stacks-*.log (NOT mcp-*.log).
test -s "{tmp_path}/hung_logs/mcp-stacks-manual.log"
! grep -q "Current thread" "{tmp_path}/hung_logs/mcp-manual.log"
# Hung server MUST have been restarted with a new live PID.
[ "$pid1" != "$pid2" ]
kill -0 "$pid2"
"""
    res_hung = _run_bash(script_hung)
    assert res_hung.returncode == 0, (
        f"hung stdout:\n{res_hung.stdout}\nstderr:\n{res_hung.stderr}"
    )

    # --- Case B: Healthy idle server (silent log, probe SUCCEEDS -> NOT killed) ---
    stub_ok = tmp_path / "stub_ok"
    pkg_o = stub_ok / "src" / "mas_deepr_eden" / "sft"
    pkg_o.mkdir(parents=True)
    (stub_ok / "src" / "mas_deepr_eden" / "__init__.py").write_text("")
    (pkg_o / "__init__.py").write_text("")
    (pkg_o / "preflight.py").write_text("raise SystemExit(0)\n", encoding="utf-8")

    script_idle = f"""
set -euo pipefail
unset SLURM_JOB_ID  # log names fall back to "manual" only outside Slurm
export REPO="{tmp_path}/idle_repo"
export SRC="{stub_ok}"
export HOME_OUT="{tmp_path}/idle_home"
export NODE_OUT="{tmp_path}/idle_node"
export GRPO_MCP_BOOT_S=1
export GRPO_WATCHDOG_POLL_S=1
export GRPO_MCP_STALL_DUMP_S=1
export GRPO_MCP_STALL_RESTART_S=2
free_port() {{ echo 18767; }}
. "{lib}"
trap 'grpo_stop_mcp' EXIT
grpo_start_mcp_with_watchdog "{sys.executable}" "{fake_mas}" "{tmp_path}/idle_logs"
pid1=$(cat "$NODE_OUT/mcp.pid")
sleep 5
pid2=$(cat "$NODE_OUT/mcp.pid")
[ "$pid1" = "$pid2" ]
kill -0 "$pid1"
grep -q "probe OK (healthy idle)" "{tmp_path}/idle_logs/mcp-stall-manual.log"
"""
    res_idle = _run_bash(script_idle)
    assert res_idle.returncode == 0, (
        f"idle stdout:\n{res_idle.stdout}\nstderr:\n{res_idle.stderr}"
    )


def test_retest_04_prep_rl_pool_fails_on_missing_or_empty_exclude(
    tmp_path: Path,
) -> None:
    """PR #13 re-test #4: prep_rl_pool.sh must fail loudly if ANY required
    exclude file is missing or empty (never drop it silently)."""
    fake_home = tmp_path / "home"
    fake_repo = fake_home / "mas-deepr-eden"
    (fake_repo / "runs" / "data" / "eval").mkdir(parents=True)
    required = [
        fake_repo / "runs/data/prompts.jsonl",
        fake_repo / "runs/data/prompts_v2.jsonl",
        fake_repo / "runs/data/prompts_think.jsonl",
        fake_repo / "runs/data/eval/indomain.jsonl",
        fake_repo / "runs/data/eval/train_exclude_neardup.jsonl",
        fake_repo / "runs/data/eval/train_exclude_sqav2.jsonl",
    ]
    for p in required:
        p.write_text('{"question_id":"q1","prompt":"p"}\n', encoding="utf-8")

    # 1. Missing prompts_v2.jsonl -> must exit non-zero and NOT touch DONE.
    (fake_repo / "runs/data/prompts_v2.jsonl").unlink()
    env = {
        "PATH": "/usr/bin:/bin:/usr/local/bin",
        "HOME": str(fake_home),
        "SRC": str(ROOT),
        "TASK_LOCAL": str(tmp_path / "local"),
        "UV_CACHE_DIR": str(tmp_path / "uv-cache"),
    }
    res_missing = subprocess.run(
        ["bash", str(ROOT / "jobs/grpo/prep_rl_pool.sh")],
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
    )
    assert res_missing.returncode != 0
    assert "prompts_v2.jsonl" in res_missing.stderr
    assert not (fake_repo / "runs/data/rl/DONE").exists()

    # 2. All present, but train_exclude_sqav2.jsonl is 0 bytes -> must fail too!
    (fake_repo / "runs/data/prompts_v2.jsonl").write_text(
        '{"question_id":"q1","prompt":"p"}\n', encoding="utf-8"
    )
    (fake_repo / "runs/data/eval/train_exclude_sqav2.jsonl").write_text(
        "", encoding="utf-8"
    )
    res_empty = subprocess.run(
        ["bash", str(ROOT / "jobs/grpo/prep_rl_pool.sh")],
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
    )
    assert res_empty.returncode != 0
    assert "train_exclude_sqav2.jsonl" in res_empty.stderr
    assert not (fake_repo / "runs/data/rl/DONE").exists()


async def test_retest_05_judge_cache_only_caches_parsed_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #13 re-test #5: valid JSON lacking a parseable score (e.g.
    {"reasoning": "..."} or {"score": true} or incomplete batch) must NEVER be
    cached; a later valid score succeeds and caches cleanly."""
    from mas_deepr_eden.grpo.rewards import (
        RUBRIC_SCORING_PROMPT,
        JudgeCache,
        RubricSpec,
    )

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    db = tmp_path / "judge_retest5.sqlite"
    client = OpenAIJudgeClient(
        JudgeConfig(model="gpt-6-luna", cache_path=db, max_retries=1)
    )
    engine = PhasedRewardEngine(
        RewardConfig(stage="stage2", evolving_rubrics=False, batch_rubrics=True),
        judge=client,
    )

    # Sequence of judge replies for the SAME single criterion:
    #   1) valid JSON WITHOUT "score" -> must NOT cache, returns None
    #   2) valid JSON with bool "score": true -> must NOT cache, returns None
    #   3) valid parsed score {"score": 2} -> returns 1.0 AND caches it
    #   4) subsequent call hits cache (no backend call!)
    replies = [
        '{"reasoning": "looks thorough but forgot score field"}',
        '{"score": true}',
        '{"score": 2}',
    ]
    backend_calls = {"n": 0}

    async def fake_create(**_: Any) -> Any:
        backend_calls["n"] += 1
        txt = replies.pop(0)
        return MagicMock(
            choices=[MagicMock(message=MagicMock(content=txt))], usage=None
        )

    monkeypatch.setattr(client._client.chat.completions, "create", fake_create)
    try:
        spec = RubricSpec(description="Explains mechanism clearly.", weight=1.0)
        assert await engine._score_one_criterion("Q?", "Ans", spec) is None
        assert await engine._score_one_criterion("Q?", "Ans", spec) is None
        conn = sqlite3.connect(str(db))
        try:
            assert conn.execute("SELECT COUNT(*) FROM judge_cache").fetchone()[0] == 0
        finally:
            conn.close()

        # Third attempt gets valid score -> NOT stuck on cached failure!
        score = await engine._score_one_criterion("Q?", "Ans", spec)
        assert score == 1.0
        assert backend_calls["n"] == 3
        conn = sqlite3.connect(str(db))
        try:
            assert conn.execute("SELECT COUNT(*) FROM judge_cache").fetchone()[0] == 1
        finally:
            conn.close()

        # Fourth attempt hits cache (no extra backend call).
        score_cached = await engine._score_one_criterion("Q?", "Ans", spec)
        assert score_cached == 1.0
        assert backend_calls["n"] == 3
        assert client.telemetry.cache_hits == 1

        # Incomplete batch response (1 of 2 indices) must NOT be cached either!
        specs2 = [
            RubricSpec(description="Crit A", weight=1.0),
            RubricSpec(description="Crit B", weight=1.0),
        ]
        # Batch returns only index 0 (missing index 1) -> fallback scores A=2, B=0.
        replies.extend(
            [
                '{"scores": [{"index": 0, "score": 2}]}',
                '{"score": 2}',
                '{"score": 0}',
            ]
        )
        batch_res = await engine._score_rubric_list("Q2?", "Ans2", specs2)
        assert batch_res == [1.0, 0.0]
        conn = sqlite3.connect(str(db))
        try:
            cached_rows = [
                r[0]
                for r in conn.execute("SELECT response FROM judge_cache").fetchall()
            ]
        finally:
            conn.close()
        assert not any('"scores"' in r for r in cached_rows)

        # Pre-existing poisoned entry in SQLite must be bypassed and replaced!
        poisoned_key = JudgeCache.make_key(
            "gpt-6-luna", "low", RUBRIC_SCORING_PROMPT, "poisoned-prompt"
        )
        assert client._cache is not None
        client._cache.put(poisoned_key, '{"note": "missing score"}')
        replies.append('{"score": 1}')
        healed = await client.complete(
            system_prompt=RUBRIC_SCORING_PROMPT, user_prompt="poisoned-prompt"
        )
        assert healed == '{"score": 1}'
        assert client._cache.get(poisoned_key) == '{"score": 1}'
    finally:
        await client.close()
