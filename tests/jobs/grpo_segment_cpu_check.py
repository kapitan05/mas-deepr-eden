"""CPU check of the segment restart (mas_deepr_eden.grpo.segment) against the
real installed transformers training loop and TRL code (no GPU, no network):

1. a tiny random Llama trained with transformers.Trainer, max_steps 6, the
   callback set to step 4: exactly 2 optimizer steps run, checkpoints are
   named checkpoint-5/-6, global_step ends at 6, and the first logged loss
   is a per-step loss (not divided by the 4 skipped steps);
2. resuming that run from checkpoint-6 to max_steps 7: the callback is a
   no-op (1 step, global 7);
3. TRL wiring: the callback moves the rollout worker's dataset_start_index
   and _groups_before_resume; rollout_position matches TRL's own
   _save_checkpoint arithmetic; TRL adds _TrainBeginCallback with
   add_callback (after the user callbacks), and the handler appends;
4. segment_position reads rollout_state.json, else READY + prompt 0.

    PYTHONPATH=src $TRL_VENV/bin/python tests/jobs/grpo_segment_cpu_check.py
(TRL_VENV: a venv with trl==1.20.0, e.g. grpo_install_trl's).
Exit 1 on failure.
"""

from __future__ import annotations

import inspect
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch.utils.data import Dataset
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers.trainer_callback import CallbackHandler

from mas_deepr_eden.grpo.segment import (
    SegmentStartCallback,
    rollout_position,
    segment_position,
)

FAILS: list[str] = []


def check(name: str, ok: bool, detail: object = "") -> None:
    print(("ok   " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


class Toks(Dataset[dict[str, torch.Tensor]]):
    def __len__(self) -> int:
        return 64

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(i)
        ids = torch.randint(0, 64, (12,), generator=g)
        return {"input_ids": ids, "labels": ids.clone()}


class Count(TrainerCallback):
    def __init__(self) -> None:
        self.steps: list[int] = []
        self.losses: list[float] = []

    def on_step_end(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        self.steps.append(int(state.global_step))

    def on_log(
        self, args: Any, state: Any, control: Any, logs: Any = None, **_: Any
    ) -> None:
        if logs and "loss" in logs:
            self.losses.append(float(logs["loss"]))


def run(
    out: Path, max_steps: int, seg_step: int, resume: str | None
) -> tuple[Trainer, Count]:
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    model = LlamaForCausalLM(cfg)
    args = TrainingArguments(
        output_dir=str(out),
        max_steps=max_steps,
        save_steps=1,
        logging_steps=1,
        per_device_train_batch_size=2,
        learning_rate=1e-3,
        lr_scheduler_type="constant",
        report_to=[],
        use_cpu=True,
        save_only_model=False,
        disable_tqdm=True,
    )
    ref: list[Any] = []
    count = Count()
    tr = Trainer(
        model=model,
        args=args,
        train_dataset=Toks(),
        callbacks=[SegmentStartCallback(ref, seg_step, 0), count],
    )
    ref.append(tr)
    tr.train(resume_from_checkpoint=resume)
    return tr, count


def main() -> int:
    import transformers
    import trl

    print(f"transformers {transformers.__version__} trl {trl.__version__}")
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "run"
        tr, c = run(out, 6, 4, None)
        names = sorted(p.name for p in out.glob("checkpoint-*"))
        check("1: 2 optimizer steps after the jump (5, 6)", c.steps == [5, 6], c.steps)
        check(
            "1: global_step ends at 6", tr.state.global_step == 6, tr.state.global_step
        )
        check(
            "1: checkpoints named globally",
            names == ["checkpoint-5", "checkpoint-6"],
            names,
        )
        check(
            "1: first logged loss is per step (> 1.0, ~ln 64 = 4.16)",
            bool(c.losses) and c.losses[0] > 1.0,
            c.losses,
        )
        st = json.loads((out / "checkpoint-6" / "trainer_state.json").read_text())
        check(
            "1: trainer_state global_step 6", st["global_step"] == 6, st["global_step"]
        )
        tr2, c2 = run(out, 7, 4, str(out / "checkpoint-6"))
        check("2: resume: callback no-op, 1 step to 7", c2.steps == [7], c2.steps)
        check("2: global_step 7", tr2.state.global_step == 7, tr2.state.global_step)

    worker = SimpleNamespace(_loop_kwargs={"dataset_start_index": 0})
    fake = SimpleNamespace(rollout_worker=worker, _groups_before_resume=0)
    cb = SegmentStartCallback([fake], 50, 812)
    state = SimpleNamespace(global_step=0)
    cb.on_train_begin(None, state, None)
    check("3: step jump", state.global_step == 50 and cb.applied)
    check("3: worker prompt index", worker._loop_kwargs["dataset_start_index"] == 812)
    check("3: groups before resume", fake._groups_before_resume == 812)
    state2 = SimpleNamespace(global_step=30)
    SegmentStartCallback([fake], 50, 9).on_train_begin(None, state2, None)
    check("3: no-op after a checkpoint resume", state2.global_step == 30)

    pos_t = SimpleNamespace(
        state=SimpleNamespace(global_step=100),
        _trained_groups={0, 1, 2, 4},
        _dropped_groups={3},
        rollout_worker=SimpleNamespace(_loop_kwargs={"dataset_start_index": 10}),
        model_version=7,
    )
    pos = rollout_position(pos_t)
    check(
        "3: rollout_position = TRL arithmetic",
        pos == {"global_step": 100, "prompt_index": 15, "model_version": 7},
        pos,
    )
    check(
        "3: rollout_position without a worker -> step only",
        rollout_position(SimpleNamespace(state=SimpleNamespace(global_step=3)))
        == {"global_step": 3},
    )
    from trl.trainer import async_grpo_trainer as agt

    src = inspect.getsource(agt.AsyncGRPOTrainer.__init__)
    check(
        "3: TRL adds _TrainBeginCallback via add_callback",
        "self.add_callback(_TrainBeginCallback(self))" in src,
    )
    h = CallbackHandler([TrainerCallback()], None, None, None, None)
    marker = TrainerCallback()
    h.add_callback(marker)
    check(
        "3: add_callback appends (user callbacks fire first)", h.callbacks[-1] is marker
    )
    tb = inspect.getsource(agt.AsyncGRPOTrainer._save_checkpoint)
    check(
        "3: TRL prompt_index arithmetic unchanged",
        '_loop_kwargs["dataset_start_index"] + first_unconsumed' in tb,
    )

    with tempfile.TemporaryDirectory() as d:
        e = Path(d)
        (e / "READY").write_text("40\n")
        check("4: READY fallback", segment_position(e) == (40, 0), segment_position(e))
        (e / "rollout_state.json").write_text(
            json.dumps({"global_step": 50, "prompt_index": 812, "model_version": 50})
        )
        check(
            "4: rollout_state.json",
            segment_position(e) == (50, 812),
            segment_position(e),
        )

    print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
