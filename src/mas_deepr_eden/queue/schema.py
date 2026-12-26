"""Pydantic schema of a board task (the CLI validates with it before writing).

Mirrors board.Task / board.parse_task, which the workers use (stdlib only);
tests/queue/test_schema.py keeps the two in step.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from mas_deepr_eden.queue.board import (
    ENV_KEY_RE,
    ID_RE,
    NODE_RE,
    PROFILE_RE,
    REV_RE,
)


def _anchored(rx: str) -> str:
    return f"^(?:{rx})$"


TaskId = Annotated[str, StringConstraints(pattern=_anchored(ID_RE.pattern))]
Profile = Annotated[str, StringConstraints(pattern=_anchored(PROFILE_RE.pattern))]
Rev = Annotated[str, StringConstraints(pattern=_anchored(REV_RE.pattern))]
Node = Annotated[str, StringConstraints(pattern=_anchored(NODE_RE.pattern))]
EnvKey = Annotated[str, StringConstraints(pattern=_anchored(ENV_KEY_RE.pattern))]


class TaskSpec(BaseModel):
    """A task on the Eden board (runs/queue/tasks/<id>.json).

    cmd runs with `bash -c` in a git snapshot of the code ($CODE, commit
    code_rev or the board's CODE_REV); requires/done_marker are paths relative
    to the repo on Eden home. Exit 0 = done (if done_marker exists, when set),
    exit 75 = "not now" (cooldown, no attempt used), else a failed attempt;
    after retries+1 failures the task is parked until `qctl release`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    id: TaskId
    cmd: str = Field(min_length=1)
    shape: Literal["W4", "W2", "W1", "CPU"]
    kind: str = "task"
    priority: int = Field(0, ge=-1000, le=1000)
    profile: Profile | None = None
    env: dict[EnvKey, str] = Field(default_factory=dict)
    requires: list[str] = Field(default_factory=list)
    done_marker: str | None = None
    retries: int = Field(1, ge=0, le=5)
    filler: bool = False
    timeout_min: int = Field(1430, ge=1, le=1440)
    min_left_min: int = Field(30, ge=0, le=1440)
    min_tmp_gb: int = Field(0, ge=0, le=4000)
    code_rev: Rev | None = None
    node: Node | None = None
    cooldown_min: int = Field(10, ge=0, le=1440)
    note: str = ""

    @field_validator("cmd")
    @classmethod
    def _cmd_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("cmd must not be blank")
        return v

    @field_validator("requires")
    @classmethod
    def _rel_paths(cls, v: list[str]) -> list[str]:
        for p in v:
            _check_rel(p)
        return v

    @field_validator("done_marker")
    @classmethod
    def _rel_marker(cls, v: str | None) -> str | None:
        if v is not None:
            _check_rel(v)
        return v


def _check_rel(p: str) -> None:
    if not p or p.startswith("/") or ".." in p.split("/"):
        raise ValueError(f"repo-relative path without '..' expected, got {p!r}")
