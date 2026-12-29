"""The pydantic TaskSpec (CLI) and board.parse_task (workers) agree."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from mas_deepr_eden.queue.board import Task, parse_task
from mas_deepr_eden.queue.schema import TaskSpec

BASE = {"id": "t1", "cmd": "echo hi", "shape": "W2"}
CASES: list[dict[str, Any]] = [
    {},
    {"profile": "qwen3-8b-think", "priority": 5, "env": {"A": "1"}},
    {"requires": ["runs/sft/x/TRAIN_DONE"], "done_marker": "runs/x/DONE"},
    {"filler": True, "retries": 0, "timeout_min": 60, "min_tmp_gb": 150},
    {"code_rev": "sft-train-eval", "node": "stud-3", "kind": "eval", "note": "n"},
    {"id": "Bad"},
    {"shape": "W3"},
    {"cmd": " "},
    {"priority": "1"},
    {"priority": 1.5},
    {"filler": "yes"},
    {"retries": 6},
    {"timeout_min": 0},
    {"requires": ["/etc"]},
    {"requires": "x"},
    {"done_marker": "a/../b"},
    {"env": {"A": 1}},
    {"env": {"9A": "x"}},
    {"profile": "UPPER"},
    {"code_rev": "has space"},
    {"extra": 1},
]


@pytest.mark.parametrize("kw", CASES)
def test_parity(kw: dict[str, Any]) -> None:
    d = {**BASE, **kw}
    try:
        parse_task(d)
        ok_board = True
    except ValueError:
        ok_board = False
    try:
        TaskSpec.model_validate(d)
        ok_spec = True
    except ValidationError:
        ok_spec = False
    assert ok_board == ok_spec, d


def test_defaults_match() -> None:
    a = parse_task(BASE).to_json()
    b = TaskSpec.model_validate(BASE).model_dump()
    assert a == b
    assert set(Task.__dataclass_fields__) == set(TaskSpec.model_fields)
