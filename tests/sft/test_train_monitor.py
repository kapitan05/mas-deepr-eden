"""train_monitor: plan, ZeRO A/B choice, status, resume check."""

import json
from pathlib import Path

import pytest

from mas_deepr_eden.sft.train_monitor import (
    EXIT_NAN,
    AbRun,
    ab_dataset,
    choose_zero,
    eval_losses,
    main,
    make_plan,
    measure_ab,
    read_log,
    resume_check,
    segments,
    status,
)


def _e(step: int, elapsed: int, loss: float | None = 1.0, **kw: object) -> str:
    h, m, s = elapsed // 3600, elapsed // 60 % 60, elapsed % 60
    entry = {
        "current_steps": step,
        "total_steps": 100,
        "loss": loss,
        "lr": kw.pop("lr", 1e-5),
        "epoch": step / 20,
        "elapsed_time": f"{h}:{m:02d}:{s:02d}",
        "total_tokens": kw.pop("tokens", step * 1000),
        **kw,
    }
    return json.dumps(entry)


def _log(path: Path, lines: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def test_plan_quarter_epoch_saves_half_epoch_evals() -> None:
    plan = make_plan(38_000, global_batch=512, epochs=5)
    assert plan.steps_per_epoch == 74 and plan.total_steps == 370
    assert plan.save_steps == 18 and plan.eval_steps == 36
    tiny = make_plan(1_000, global_batch=512, epochs=1)  # smoke-sized
    assert tiny.steps_per_epoch == 1 and tiny.save_steps == 1


def test_plan_cli_reads_export_stats(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stats = tmp_path / "dataset_stats.json"
    stats.write_text(json.dumps({"mas_deepr_sft": {"export": {"kept": 9572}}}))
    args = ["plan", "--stats", str(stats), "--global-batch", "512", "--epochs", "5"]
    assert main(args) == 0
    out = dict(line.split("=") for line in capsys.readouterr().out.split())
    assert out["PLAN_STEPS_PER_EPOCH"] == "18" and out["PLAN_SAVE_STEPS"] == "5"


def test_segments_split_on_restart_not_on_eval_entries() -> None:
    lines = [
        _e(5, 50),
        _e(10, 100),
        _e(10, 120, loss=None, eval_loss=0.9),  # eval at the same step
        _e(15, 150),
        _e(15, 20),  # resumed process: elapsed restarts
        _e(20, 70),
    ]
    entries = [json.loads(x) for x in lines]
    assert [len(s) for s in segments(entries)] == [4, 2]


def test_status_reports_speed_eta_and_nan(tmp_path: Path) -> None:
    log = _log(
        tmp_path / "trainer_log.jsonl",
        [_e(5, 100), _e(10, 200), _e(15, 300), _e(15, 310, loss=None, eval_loss=0.8)],
    )
    st = status(read_log(log))
    assert st["step"] == 15 and st["seconds_per_step"] == 20.0
    assert st["tokens_per_s"] == pytest.approx(10000 / 210, rel=1e-3)
    assert st["eta_hours"] == pytest.approx(85 * 20 / 3600, abs=0.01)
    assert st["last_eval_loss"] == 0.8 and st["bad_loss_steps"] == []
    with log.open("a") as handle:
        handle.write(_e(20, 400, loss=float("nan")) + "\n")
        handle.write('{"current_steps": 2')  # torn line
    out = tmp_path / "status.json"
    assert main(["status", "--log", str(log), "--out", str(out)]) == EXIT_NAN
    assert json.loads(out.read_text())["bad_loss_steps"] == [20]


def _state(path: Path, step: int, history: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"global_step": step, "log_history": history}))
    return path


def _roles(step: int, m: float, b: float, s: float) -> list[dict[str, object]]:
    # one entry per eval dataset, as HF logs eval_on_each_dataset (smoke 2070940)
    return [
        {"eval_mas_deepr_sft_val_manager_loss": m, "step": step, "epoch": 0.1},
        {"eval_mas_deepr_sft_val_browser_loss": b, "step": step, "epoch": 0.1},
        {"eval_mas_deepr_sft_val_synthesizer_loss": s, "step": step, "epoch": 0.1},
    ]


def test_eval_losses_per_role_from_newest_state(tmp_path: Path) -> None:
    train: dict[str, object] = {"loss": 0.7, "step": 10, "epoch": 0.1}
    first = _roles(10, 0.6, 0.6, 0.6)
    old = _state(tmp_path / "a/trainer_state.json", 10, [train, *first])
    new = _state(
        tmp_path / "b/trainer_state.json",
        30,
        [train, *first, *_roles(30, 0.4915, 0.5592, 0.5597)],
    )
    torn = tmp_path / "c/trainer_state.json"
    torn.parent.mkdir()
    torn.write_text('{"global_step": 40, "log_hi')
    step, losses = eval_losses([old, torn, new, tmp_path / "missing.json"])
    assert step == 30
    assert losses == {"manager": 0.4915, "browser": 0.5592, "synthesizer": 0.5597}
    assert eval_losses([torn]) == (None, {})
    nan = _state(
        tmp_path / "d/trainer_state.json", 5, _roles(5, float("nan"), 0.5, 0.5)
    )
    assert eval_losses([nan])[1] == {"browser": 0.5, "synthesizer": 0.5}
    log = _log(tmp_path / "trainer_log.jsonl", [_e(5, 100), _e(10, 200)])
    out = tmp_path / "status.json"
    args = ["status", "--log", str(log), "--out", str(out)]
    assert main([*args, "--state", str(old), "--state", str(new)]) == 0
    st = json.loads(out.read_text())
    assert st["val_step"] == 30 and st["val_losses"]["manager"] == 0.4915
    assert main(args) == 0 and json.loads(out.read_text())["val_losses"] == {}


def test_resume_check_passes_and_catches_restart_from_zero(tmp_path: Path) -> None:
    before = [_e(15, 150, loss=1.10, lr=3e-5), _e(20, 200, loss=1.00, lr=2.9e-5)]
    good = _log(
        tmp_path / "good.jsonl", [*before, _e(20, 60, loss=1.01, lr=2.9e-5)]
    )  # checkpoint-18: resumed run logs step 20 again
    result = resume_check(read_log(good), ckpt_step=18)
    assert result["ok"] is True and result["first_resumed_step"] == 20

    zero = _log(tmp_path / "zero.jsonl", [*before, _e(5, 50, loss=2.0, lr=1e-6)])
    result = resume_check(read_log(zero), ckpt_step=18)
    assert result["ok"] is False and "<= checkpoint" in str(result["problem"])

    lr_bad = _log(tmp_path / "lr.jsonl", [*before, _e(20, 60, loss=1.0, lr=4e-5)])
    result = resume_check(read_log(lr_bad), ckpt_step=18)
    assert result["ok"] is False and "scheduler" in str(result["problem"])

    waiting = _log(tmp_path / "wait.jsonl", before)
    assert resume_check(read_log(waiting), ckpt_step=18)["problem"] == (
        "no resumed segment yet"
    )


def _ab_run(
    tmp_path: Path,
    stage: str,
    losses: list[float],
    seconds: int,
    *,
    rc: int = 0,
    saved: bool = True,
    mem_mib: int = 50_000,
) -> Path:
    d = tmp_path / stage
    out = d / "output"
    lines = [
        _e(i + 1, seconds * (i + 1), loss=v, tokens=(i + 1) * 100_000)
        for i, v in enumerate(losses)
    ]
    _log(out / "trainer_log.jsonl", lines)
    if saved:
        (out / "checkpoint-4").mkdir()
        (out / "checkpoint-4" / "trainer_state.json").write_text("{}")
    (d / "rc").write_text(f"{rc}\n")
    (d / "mem_peak_mib").write_text(f"{mem_mib - 1000}\n{mem_mib}\n")
    return d


def test_zero_ab_picks_fastest_that_matches(tmp_path: Path) -> None:
    base = [1.20, 1.10, 1.05, 1.00]
    runs = [
        measure_ab("z3", _ab_run(tmp_path, "z3", base, 30)),
        measure_ab("z2", _ab_run(tmp_path, "z2", [1.201, 1.10, 1.06, 1.0], 20)),
        measure_ab("z1", _ab_run(tmp_path, "z1", base, 10, mem_mib=95_000)),
    ]
    choice, judged = choose_zero(runs)
    assert choice == "z2"
    assert any("peak memory" in p for p in judged[2].problems)
    assert judged[0].tokens_per_s == pytest.approx(100_000 / 30)


def test_zero_ab_rejects_loss_mismatch_and_small_speedups(tmp_path: Path) -> None:
    base = [1.20, 1.10, 1.05, 1.00]
    z3 = measure_ab("z3", _ab_run(tmp_path, "z3", base, 30))
    off = measure_ab("z1", _ab_run(tmp_path, "z1", [1.30, 1.1, 1.05, 1.0], 10))
    near = measure_ab("z2", _ab_run(tmp_path, "z2", base, 29))  # 3% faster
    choice, _ = choose_zero([z3, off, near])
    assert choice == "z3"
    assert any("loss at step 1" in p for p in off.problems)


def test_zero_ab_unsaved_or_crashed_never_chosen(tmp_path: Path) -> None:
    base = [1.2, 1.1, 1.0]
    z3 = measure_ab("z3", _ab_run(tmp_path, "z3", base, 30, rc=1))
    z2 = measure_ab("z2", _ab_run(tmp_path, "z2", base, 10, saved=False))
    assert choose_zero([z3, z2])[0] is None
    assert AbRun(stage="x", ok_exit=True, saved=True).problems == []


def test_zero_ab_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = [1.2, 1.1, 1.0, 0.95]
    a = _ab_run(tmp_path, "z3", base, 30)
    b = _ab_run(tmp_path, "z1", base, 12)
    out = tmp_path / "zero_ab.json"
    rc = main(["zero-ab", "--run", f"z3:{a}", "--run", f"z1:{b}", "--out", str(out)])
    assert rc == 0 and capsys.readouterr().out.strip() == "z1"
    assert json.loads(out.read_text())["chosen"] == "z1"


def test_ab_dataset_takes_longest_rows(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    n = 50
    (data / "mas_deepr_sft.jsonl").write_text(
        "".join(json.dumps({"row": i}) + "\n" for i in range(n))
    )
    (data / "mas_deepr_sft.records.jsonl").write_text(
        "".join(json.dumps({"n_tokens": i * 10}) + "\n" for i in range(n))
    )
    (data / "dataset_info.json").write_text(
        json.dumps({"mas_deepr_sft": {"file_name": "mas_deepr_sft.jsonl", "x": 1}})
    )
    info = ab_dataset(data, tmp_path / "ab", n_long=4, n_random=3)
    rows = [
        json.loads(x)["row"]
        for x in (tmp_path / "ab" / "mas_deepr_sft_ab.jsonl").read_text().splitlines()
    ]
    assert rows[:4] == [49, 48, 47, 46] and len(rows) == 7 and len(set(rows)) == 7
    assert info["max_tokens"] == 490
    meta = json.loads((tmp_path / "ab" / "dataset_info.json").read_text())
    assert meta == {"mas_deepr_sft_ab": {"file_name": "mas_deepr_sft_ab.jsonl", "x": 1}}


def _conv(tag: str, turns: int) -> list[dict[str, str]]:
    msgs = [{"from": "system", "value": "sys"}, {"from": "human", "value": f"q{tag}"}]
    for k in range(turns):
        msgs += [
            {"from": "function_call", "value": f"c{tag}{k}"},
            {"from": "observation", "value": f"o{tag}{k}"},
        ]
    return [*msgs, {"from": "gpt", "value": f"a{tag}"}]


def test_ab_dataset_stress_rows_join_tool_conversations(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    rows = [{"conversations": _conv(str(i), 1 + i % 3), "tools": "T"} for i in range(8)]
    rows.append({"conversations": _conv("m", 0), "tools": ""})  # manager: no tools
    rows.append({"conversations": _conv("x", 1), "tools": "OTHER"})  # other tool set
    toks = [5000 + 100 * i for i in range(8)] + [9000, 9500]
    (data / "mas_deepr_sft.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    (data / "mas_deepr_sft.records.jsonl").write_text(
        "".join(json.dumps({"n_tokens": n}) + "\n" for n in toks)
    )
    (data / "dataset_info.json").write_text(
        json.dumps({"mas_deepr_sft": {"file_name": "mas_deepr_sft.jsonl"}})
    )
    info = ab_dataset(
        data, tmp_path / "ab", n_long=2, n_random=2, stress_tokens=20480, n_stress=2
    )
    out = [
        json.loads(x)
        for x in (tmp_path / "ab" / "mas_deepr_sft_ab.jsonl").read_text().splitlines()
    ]
    # 8 "T" rows of 5.0-5.7k: rows 7-4 (22.2k) and 3-0 (20.6k); OTHER/no-tools skipped
    assert info["stress_rows"] == 2
    assert info["rows"] == 6 and len(out) == 6
    assert info["stress_tokens_est"] == [22200, 20600]
    conv = out[0]["conversations"]
    assert out[0]["tools"] == "T"
    roles = [m["from"] for m in conv]
    assert roles[0] == "system" and roles.count("system") == 1
    body = roles[1:]  # LF: human/observation at even, gpt/function_call at odd
    assert all(r in ("human", "observation") for r in body[0::2])
    assert all(r in ("gpt", "function_call") for r in body[1::2])
    assert body[-1] == "gpt" and roles.count("human") == 4


def test_ab_dataset_no_stress_by_default(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    rows = [{"conversations": _conv(str(i), 1), "tools": "T"} for i in range(4)]
    (data / "mas_deepr_sft.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    (data / "mas_deepr_sft.records.jsonl").write_text(
        "".join(json.dumps({"n_tokens": 6000}) + "\n" for _ in rows)
    )
    (data / "dataset_info.json").write_text(json.dumps({"mas_deepr_sft": {}}))
    info = ab_dataset(data, tmp_path / "ab", n_long=2, n_random=2)
    assert info["stress_rows"] == 0 and info["rows"] == 4
