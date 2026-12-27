"""Unit tests for shared <think> parsing/formatting and ModelProfile configs."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from mas_deepr_eden.profiles import (
    PROFILES_DIR,
    ModelProfile,
    format_shell_exports,
    list_profiles,
    load_profile,
)
from mas_deepr_eden.thinking import (
    format_thinking,
    normalize_reasoning,
    split_thinking,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# -- thinking.py --------------------------------------------------------------


def test_split_thinking_canonical_and_edge_cases() -> None:
    rc, vis = split_thinking("<think>\nStep 1.\nStep 2.\n</think>\n\nFinal answer.")
    assert rc == "Step 1.\nStep 2."
    assert vis == "Final answer."

    # Empty think block (Qwen3 non-thinking prefix) -> None reasoning.
    rc, vis = split_thinking("<think>\n\n</think>\n\nJust answer.")
    assert rc is None
    assert vis == "Just answer."

    # Missing opening <think> (generation prompt already injected it).
    rc, vis = split_thinking("Thinking silently.\n</think>\n\nDone.")
    assert rc == "Thinking silently."
    assert vis == "Done."

    # Unclosed <think> (truncated by max_tokens): visible content MUST be empty.
    rc, vis = split_thinking(
        "<think>\nStill thinking "
        '<tool_call>{"name": "wiki", "arguments": {}}</tool_call>'
    )
    assert rc is not None and "Still thinking" in rc
    assert vis == ""

    # Plain non-thinking text untouched.
    rc, vis = split_thinking("Plain reply without tags.")
    assert rc is None
    assert vis == "Plain reply without tags."


def test_format_thinking_matches_qwen3_canonical() -> None:
    assert format_thinking("Plan.", "Answer.") == "<think>\nPlan.\n</think>\n\nAnswer."
    assert format_thinking("\nPlan.\n", "\nAnswer.") == (
        "<think>\nPlan.\n</think>\n\nAnswer."
    )
    assert format_thinking("Plan.", "") == "<think>\nPlan.\n</think>\n\n"
    assert format_thinking(None, "Answer.") == "Answer."
    assert format_thinking("   \n ", "Answer.") == "Answer."
    assert normalize_reasoning("  \n\t ") is None


# -- profiles.py --------------------------------------------------------------


def test_all_shipped_profiles_validate() -> None:
    names = list_profiles()
    assert {
        "qwen3-4b-nothink",
        "qwen3-8b-think",
        "qwen3-8b-nothink",
        "qwen3-235b-think",
        "qwen3-235b-nothink",
    } <= set(names)
    for name in names:
        prof = load_profile(name)
        assert prof.name == name
        if prof.sft_config:
            assert (REPO_ROOT / prof.sft_config).is_file(), prof.sft_config
        if prof.chat_template:
            assert (REPO_ROOT / prof.chat_template).is_file(), prof.chat_template


def test_profile_vllm_serve_args() -> None:
    p4 = load_profile("qwen3-4b-nothink")
    args4 = p4.vllm_serve_args(repo_root=REPO_ROOT)
    assert "--reasoning-parser" not in args4
    assert "--chat-template" not in args4

    p8t = load_profile("qwen3-8b-think")
    args8t = p8t.vllm_serve_args(repo_root=REPO_ROOT)
    assert "--reasoning-parser" in args8t
    assert args8t[args8t.index("--reasoning-parser") + 1] == "qwen3"
    assert p8t.lf_template == "qwen3"
    assert p8t.cutoff_len == 20480

    p8nt = load_profile("qwen3-8b-nothink")
    args8nt = p8nt.vllm_serve_args(repo_root=REPO_ROOT)
    assert "--reasoning-parser" not in args8nt
    assert "--chat-template" in args8nt
    assert args8nt[args8nt.index("--chat-template") + 1].endswith("qwen3_nothink.jinja")


def test_profile_consistency_validation() -> None:
    with pytest.raises(ValidationError):
        ModelProfile(
            name="bad1",
            model_id="Qwen/Qwen3-8B",
            thinking=True,
            lf_template="qwen3_nothink",
        )
    with pytest.raises(ValidationError):
        ModelProfile(
            name="bad2",
            model_id="Qwen/Qwen3-8B",
            thinking=True,
            lf_template="qwen3",
            disable_thinking_in_request=True,
        )
    with pytest.raises(ValidationError):
        ModelProfile(
            name="bad3",
            model_id="Qwen/Qwen3-8B",
            thinking=False,
            reasoning_parser="qwen3",
        )
    with pytest.raises(ValidationError):
        ModelProfile(
            name="bad4",
            model_id="Qwen/Qwen3-8B",
            max_model_len=8192,
            cutoff_len=16384,
        )


def test_shell_profile_helper_stdlib_matches_pydantic() -> None:
    """``jobs/sft/_profile.sh`` stdlib fallback must match ``profiles.py``."""
    script = REPO_ROOT / "jobs" / "sft" / "_profile.sh"
    for name in list_profiles(PROFILES_DIR):
        expected = load_profile(name).shell_env()
        # Force the stdlib fallback by pointing PYP at a nonexistent binary.
        keys = " ".join(expected)
        cmd = (
            f'SRC="{REPO_ROOT}" PYP=/nonexistent-python . "{script}" && '
            f'load_profile_vars "{name}" && '
            f'for k in {keys}; do printf "%s=%s\\n" "$k" "${{!k}}"; done'
        )
        proc = subprocess.run(
            ["bash", "-c", cmd], capture_output=True, text=True, check=True
        )
        got = dict(line.split("=", 1) for line in proc.stdout.splitlines())
        assert got == expected, f"mismatch for profile {name}"
        assert "PROFILE_NAME=" in format_shell_exports(load_profile(name))
