"""apply_learning_rate: a resumed checkpoint must not bring the old rate back."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from mas_deepr_eden.grpo.runner_core import apply_learning_rate


def _sched(base: list[float]) -> SimpleNamespace:
    return SimpleNamespace(base_lrs=list(base), _last_lr=list(base))


def test_resume_old_rate_replaced() -> None:
    opt = SimpleNamespace(param_groups=[{"lr": 5e-7}, {"lr": 5e-7}])
    sched = _sched([5e-7, 5e-7])
    old = apply_learning_rate(opt, sched, 1e-6)
    assert old == [5e-7, 5e-7]
    assert [g["lr"] for g in opt.param_groups] == [1e-6, 1e-6]
    assert sched.base_lrs == [1e-6, 1e-6]
    assert sched._last_lr == [1e-6, 1e-6]


def test_same_rate_no_change() -> None:
    opt = SimpleNamespace(param_groups=[{"lr": 1e-6}])
    sched = _sched([1e-6])
    assert apply_learning_rate(opt, sched, 1e-6) == []
    assert opt.param_groups[0]["lr"] == 1e-6


def test_accelerate_wrapper_and_schedule_factor() -> None:
    # AcceleratedScheduler keeps the torch scheduler in .scheduler; a group
    # mid-warmup (factor 0.5) keeps its factor on the new base
    inner = _sched([5e-7])
    opt = SimpleNamespace(param_groups=[{"lr": 2.5e-7, "initial_lr": 5e-7}])
    apply_learning_rate(opt, SimpleNamespace(scheduler=inner), 1e-6)
    assert math.isclose(opt.param_groups[0]["lr"], 5e-7)
    assert opt.param_groups[0]["initial_lr"] == 1e-6
    assert inner.base_lrs == [1e-6]


def test_group_count_mismatch_raises() -> None:
    opt = SimpleNamespace(param_groups=[{"lr": 5e-7}])
    with pytest.raises(ValueError):
        apply_learning_rate(opt, _sched([5e-7, 5e-7]), 1e-6)


def test_real_torch_resume_roundtrip() -> None:
    torch = pytest.importorskip("torch")
    tf_opt = pytest.importorskip("transformers.optimization")
    p = torch.nn.Parameter(torch.zeros(3))

    def make(lr: float):  # type: ignore[no-untyped-def]
        o = torch.optim.AdamW([p], lr=lr)
        return o, tf_opt.get_constant_schedule(o)

    o1, s1 = make(5e-7)
    for _ in range(3):
        p.grad = torch.ones(3)
        o1.step()
        s1.step()
    o2, s2 = make(1e-6)  # new run config
    o2.load_state_dict(o1.state_dict())  # HF Trainer resume
    s2.load_state_dict(s1.state_dict())
    assert s2.get_last_lr() == [5e-7]  # the bug: old rate back
    assert apply_learning_rate(o2, s2, 1e-6) == [5e-7]
    p.grad = torch.ones(3)
    o2.step()
    s2.step()
    assert o2.param_groups[0]["lr"] == pytest.approx(1e-6)
    assert s2.get_last_lr() == [pytest.approx(1e-6)]
