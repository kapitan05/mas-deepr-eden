"""Universal model profiles for ``{4B, 8B, 235B} x {thinking, non-thinking}``.

One YAML file per profile under ``configs/profiles/<name>.yaml`` drives data
generation, filtering, LLaMA-Factory export/training, GRPO, and evaluation so
every stage stays consistent across models and reasoning modes.

CLI (usable from shell jobs and worker tasks)::

    python -m mas_deepr_eden.profiles list
    python -m mas_deepr_eden.profiles show qwen3-8b-think
    eval "$(python -m mas_deepr_eden.profiles env qwen3-8b-think)"
"""

from __future__ import annotations

import argparse
import json
import shlex
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROFILES_DIR = Path(__file__).resolve().parents[2] / "configs" / "profiles"


class ModelProfile(BaseModel):
    """Configuration contract for a model + thinking mode across all stages."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")
    model_id: str = Field(min_length=1)
    tokenizer_id: str | None = None
    family: Literal["qwen3", "gpt-oss"] = "qwen3"
    thinking: bool = False
    lf_template: Literal["qwen3", "qwen3_nothink"] = "qwen3_nothink"
    tool_call_parser: Literal["hermes", "openai"] = "hermes"
    reasoning_parser: str | None = None
    # True for hybrid Qwen3-8B when served in non-thinking mode so vLLM injects
    # enable_thinking=False via chat_template_kwargs (unless a custom nothink
    # chat_template file is supplied).
    disable_thinking_in_request: bool = False
    chat_template: str | None = None  # optional repo-relative .jinja path
    tp: int = Field(default=1, ge=1)
    max_model_len: int = Field(default=32768, ge=1024)
    cutoff_len: int = Field(default=16384, ge=1024)
    max_completion_len: int = Field(default=4096, ge=256)
    temperature: float = Field(default=0.7, ge=0.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    # vLLM-only sampling extras, injected into every chat request (recorder).
    # Qwen3 thinking: top_k 20, min_p 0; presence_penalty (0..2) curbs the
    # endless-repetition loops base Qwen3-8B showed in the 2026-12-27 smoke.
    top_k: int | None = Field(default=None, ge=1)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    final_turn_keeps_tools: bool = True
    supports_code_exec: bool = False
    memory: str = "folding"
    sft_config: str | None = None
    gpu_memory_utilization: float = Field(default=0.85, gt=0.0, le=0.98)

    @model_validator(mode="after")
    def _check_consistency(self) -> ModelProfile:
        if self.thinking and self.disable_thinking_in_request:
            raise ValueError(
                "thinking=True cannot be combined with disable_thinking_in_request=True"
            )
        if self.thinking and self.lf_template != "qwen3":
            raise ValueError(
                f"thinking=True requires lf_template='qwen3', got {self.lf_template!r}"
            )
        if not self.thinking and self.reasoning_parser is not None:
            raise ValueError(
                "thinking=False should not set reasoning_parser "
                f"(got {self.reasoning_parser!r})"
            )
        if self.cutoff_len > self.max_model_len:
            raise ValueError(
                f"cutoff_len ({self.cutoff_len}) > max_model_len ({self.max_model_len})"
            )
        return self

    @property
    def effective_tokenizer(self) -> str:
        return self.tokenizer_id or self.model_id

    def vllm_serve_args(self, *, repo_root: Path | None = None) -> list[str]:
        """Standard ``vllm serve`` flags for this profile."""
        args = [
            "--max-model-len",
            str(self.max_model_len),
            "--gpu-memory-utilization",
            str(self.gpu_memory_utilization),
            "--tensor-parallel-size",
            str(self.tp),
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            self.tool_call_parser,
        ]
        if self.reasoning_parser:
            args.extend(["--reasoning-parser", self.reasoning_parser])
        if self.chat_template:
            path = (
                (repo_root / self.chat_template)
                if repo_root is not None
                else Path(self.chat_template)
            )
            args.extend(["--chat-template", str(path)])
        return args

    def shell_env(self) -> dict[str, str]:
        """Shell-friendly ``PROFILE_*`` variables."""
        return {
            "PROFILE_NAME": self.name,
            "PROFILE_MODEL_ID": self.model_id,
            "PROFILE_TOKENIZER": self.effective_tokenizer,
            "PROFILE_FAMILY": self.family,
            "PROFILE_THINKING": "1" if self.thinking else "0",
            "PROFILE_THINKING_BOOL": "true" if self.thinking else "false",
            "PROFILE_LF_TEMPLATE": self.lf_template,
            "PROFILE_TOOL_PARSER": self.tool_call_parser,
            "PROFILE_REASONING_PARSER": self.reasoning_parser or "",
            "PROFILE_DISABLE_THINKING_IN_REQUEST": (
                "1" if self.disable_thinking_in_request else "0"
            ),
            "PROFILE_DISABLE_THINKING_BOOL": (
                "true" if self.disable_thinking_in_request else "false"
            ),
            "PROFILE_CHAT_TEMPLATE": self.chat_template or "",
            "PROFILE_TP": str(self.tp),
            "PROFILE_MAX_MODEL_LEN": str(self.max_model_len),
            "PROFILE_CUTOFF_LEN": str(self.cutoff_len),
            "PROFILE_MAX_COMPLETION_LEN": str(self.max_completion_len),
            "PROFILE_TEMPERATURE": str(self.temperature),
            "PROFILE_TOP_P": "" if self.top_p is None else str(self.top_p),
            "PROFILE_TOP_K": "" if self.top_k is None else str(self.top_k),
            "PROFILE_MIN_P": "" if self.min_p is None else str(self.min_p),
            "PROFILE_PRESENCE_PENALTY": (
                "" if self.presence_penalty is None else str(self.presence_penalty)
            ),
            "PROFILE_FINAL_TURN_KEEPS_TOOLS": (
                "true" if self.final_turn_keeps_tools else "false"
            ),
            "PROFILE_SUPPORTS_CODE_EXEC": (
                "true" if self.supports_code_exec else "false"
            ),
            "PROFILE_MEMORY": self.memory,
            "PROFILE_SFT_CONFIG": self.sft_config or "",
            "PROFILE_GPU_MEM_UTIL": str(self.gpu_memory_utilization),
        }


def list_profiles(profiles_dir: Path = PROFILES_DIR) -> list[str]:
    """Available profile names under ``profiles_dir``."""
    if not profiles_dir.is_dir():
        return []
    return sorted(p.stem for p in profiles_dir.glob("*.yaml"))


def resolve_profile_path(
    name_or_path: str | Path, *, profiles_dir: Path = PROFILES_DIR
) -> Path:
    path = Path(name_or_path)
    if path.is_file():
        return path
    candidate = profiles_dir / f"{name_or_path}.yaml"
    if candidate.is_file():
        return candidate
    available = ", ".join(list_profiles(profiles_dir)) or "(none)"
    raise FileNotFoundError(
        f"unknown model profile {name_or_path!r}; available: {available}"
    )


def load_profile(
    name_or_path: str | Path, *, profiles_dir: Path = PROFILES_DIR
) -> ModelProfile:
    """Load and validate a ``ModelProfile`` by name or YAML file path."""
    path = resolve_profile_path(name_or_path, profiles_dir=profiles_dir)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: profile YAML must be a mapping")
    data = {"name": path.stem, **raw}
    return ModelProfile.model_validate(data)


def format_shell_exports(profile: ModelProfile) -> str:
    """``KEY='value'`` lines safe to ``eval`` in bash."""
    return "\n".join(f"{k}={shlex.quote(v)}" for k, v in profile.shell_env().items())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--profiles-dir", type=Path, default=PROFILES_DIR)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    show = sub.add_parser("show")
    show.add_argument("profile")
    env = sub.add_parser("env")
    env.add_argument("profile")
    args = parser.parse_args(argv)
    if args.cmd == "list":
        for name in list_profiles(args.profiles_dir):
            print(name)
        return 0
    profile = load_profile(args.profile, profiles_dir=args.profiles_dir)
    if args.cmd == "show":
        print(json.dumps(profile.model_dump(), indent=2))
    else:
        print(format_shell_exports(profile))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
