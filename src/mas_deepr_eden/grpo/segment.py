"""Restart a GRPO stage from an export when every checkpoint is lost.

The wrapper (jobs/grpo/train_grpo.sh, 1b) passes ``GRPO_SEGMENT_FROM`` =
the newest ``evals/step-N`` when neither node nor home holds a checkpoint;
the trainer then loads those weights (optimizer state fresh) and this
callback keeps the global step N and TRL's prompt position, so logs,
checkpoint names, exports and ``max_steps`` stay global and prompts are not
replayed. Light module (transformers + stdlib): checked on a node by
tests/jobs/grpo_segment_cpu_check.py with the real installed loop.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

from transformers import TrainerCallback


def rollout_position(trainer: Any) -> dict[str, int]:
    """Step + TRL's resume position (computed as AsyncGRPOTrainer._save_checkpoint
    does): stored with every export, so a run whose checkpoints are all lost
    can continue from it (SegmentStartCallback). Main process only."""
    pos = {"global_step": int(trainer.state.global_step)}
    try:
        consumed = trainer._trained_groups | trainer._dropped_groups
        first = next(g for g in itertools.count() if g not in consumed)
        start = int(trainer.rollout_worker._loop_kwargs["dataset_start_index"])
        pos["prompt_index"] = start + first
        pos["model_version"] = int(trainer.model_version)
    except (AttributeError, KeyError, TypeError):
        pass  # position unknown: a restart from this export begins at prompt 0
    return pos


def segment_position(export: Path) -> tuple[int, int]:
    """(global step, prompt index) of an export: rollout_state.json, else the
    step in READY (older exports) and prompt 0."""
    try:
        d = json.loads((export / "rollout_state.json").read_text())
        return int(d["global_step"]), int(d.get("prompt_index", 0))
    except (OSError, ValueError, KeyError, TypeError):
        return int((export / "READY").read_text().split()[0]), 0


class SegmentStartCallback(TrainerCallback):
    """Every checkpoint was lost: training restarts from an export's weights.
    At train begin (before TRL starts its rollout worker) the global step and
    the prompt position jump to the export's, so logs, checkpoint names,
    exports and max_steps stay global and prompts are not replayed. The
    optimizer state (Adam moments) starts fresh. No-op on a checkpoint resume."""

    def __init__(self, trainer_ref: list[Any], step: int, prompt_index: int) -> None:
        self.trainer_ref = trainer_ref
        self.step = step
        self.prompt_index = prompt_index
        self.applied = False

    def on_train_begin(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        if state.global_step or not self.step:
            return
        state.global_step = self.step
        t = self.trainer_ref[0] if self.trainer_ref else None
        if t is not None:  # loss averaging / speed metrics count from here
            t._initial_global_step = self.step
            t._globalstep_last_logged = self.step
            worker = getattr(t, "rollout_worker", None)
            if worker is not None and self.prompt_index:
                worker._loop_kwargs["dataset_start_index"] = self.prompt_index
                t._groups_before_resume = self.prompt_index
        self.applied = True
