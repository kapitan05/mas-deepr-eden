"""SFT training-job helpers: plan, ZeRO A/B, status, resume check.

Standard library only (runs in the LLaMA-Factory venv or system python3).
Reads LLaMA-Factory's ``trainer_log.jsonl`` (one JSON line per logging step:
``current_steps``, ``total_steps``, ``loss``, ``lr``, ``epoch``,
``elapsed_time`` "H:MM:SS", ``total_tokens``, ...). The file is appended
across resumes; every process restart begins a new *segment* (its elapsed time
restarts from 0), so speeds are measured inside one segment only.

CLI (each prints a short report; JSON files are the audit trail)::

    python -m mas_deepr_eden.sft.train_monitor plan --stats DATA/dataset_stats.json \
        --global-batch 512 --epochs 5          # -> KEY=VALUE lines (train_plan.env)
    python -m mas_deepr_eden.sft.train_monitor ab-data --data-dir DATA --out-dir D
    python -m mas_deepr_eden.sft.train_monitor zero-ab --out zero_ab.json \
        --run z3:LOGDIR --run z2:LOGDIR ...    # -> chosen stage on stdout
    python -m mas_deepr_eden.sft.train_monitor status --log trainer_log.jsonl \
        --out status.json                       # exit 3: loss is NaN/inf
    python -m mas_deepr_eden.sft.train_monitor resume-check --log trainer_log.jsonl \
        --ckpt-step 18 --out resume_test.json   # exit 1: resume broke
"""

import argparse
import json
import math
import random
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

Entry = dict[str, object]

EXIT_NAN = 3


# -- trainer_log.jsonl --------------------------------------------------------


def read_log(path: Path) -> list[Entry]:
    """Entries in file order; a torn last line (job killed mid-write) is skipped."""
    if not path.exists():
        return []
    entries: list[Entry] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            entries.append(item)
    return entries


def elapsed_s(entry: Entry) -> float:
    value = entry.get("elapsed_time")
    if not isinstance(value, str):
        return 0.0
    seconds = 0.0
    for part in value.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def _num(entry: Entry, key: str) -> float | None:
    value = entry.get(key)
    return float(value) if isinstance(value, int | float) else None


def step_of(entry: Entry) -> int:
    value = entry.get("current_steps")
    return int(value) if isinstance(value, int | float) else 0


def segments(entries: Sequence[Entry]) -> list[list[Entry]]:
    """Split where a new process started: elapsed time or step went back."""
    out: list[list[Entry]] = []
    for entry in entries:
        if out:
            last = out[-1][-1]
            if elapsed_s(entry) < elapsed_s(last) or step_of(entry) < step_of(last):
                out.append([entry])
                continue
            out[-1].append(entry)
        else:
            out.append([entry])
    return out


def train_entries(entries: Sequence[Entry]) -> list[Entry]:
    """Logging-step entries (with a training loss), not eval entries."""
    return [e for e in entries if _num(e, "loss") is not None]


def tokens_per_s(segment: Sequence[Entry], last_n: int = 10) -> float | None:
    """Throughput over the last ``last_n`` entries of one segment."""
    points = [e for e in segment if _num(e, "total_tokens") is not None][-last_n:]
    if len(points) < 2:
        return None
    dt = elapsed_s(points[-1]) - elapsed_s(points[0])
    dtok = (_num(points[-1], "total_tokens") or 0.0) - (
        _num(points[0], "total_tokens") or 0.0
    )
    return dtok / dt if dt > 0 else None


def seconds_per_step(segment: Sequence[Entry], last_n: int = 10) -> float | None:
    points = train_entries(segment)[-last_n:]
    if len(points) < 2:
        return None
    steps = step_of(points[-1]) - step_of(points[0])
    dt = elapsed_s(points[-1]) - elapsed_s(points[0])
    return dt / steps if steps > 0 and dt > 0 else None


def bad_losses(entries: Sequence[Entry]) -> list[int]:
    """Steps whose training or eval loss is NaN/inf."""
    bad: list[int] = []
    for e in entries:
        for key in ("loss", "eval_loss"):
            value = _num(e, key)
            if value is not None and not math.isfinite(value):
                bad.append(step_of(e))
    return bad


# -- plan ---------------------------------------------------------------------


@dataclass
class Plan:
    train_rows: int
    global_batch: int
    epochs: float
    steps_per_epoch: int
    total_steps: int
    save_steps: int
    eval_steps: int


def make_plan(
    train_rows: int,
    *,
    global_batch: int,
    epochs: float,
    saves_per_epoch: int = 4,
    evals_per_epoch: int = 2,
    min_save_steps: int = 5,
) -> Plan:
    """Checkpoint every ~1/4 epoch, val loss every ~1/2 (a multiple of saves)."""
    if train_rows <= 0 or global_batch <= 0:
        raise ValueError(f"train_rows={train_rows} global_batch={global_batch}")
    per_epoch = max(1, train_rows // global_batch)  # HF drops the last partial
    save = max(min_save_steps, round(per_epoch / saves_per_epoch))
    save = min(save, per_epoch)
    evals = save * max(1, round(saves_per_epoch / evals_per_epoch))
    return Plan(
        train_rows=train_rows,
        global_batch=global_batch,
        epochs=epochs,
        steps_per_epoch=per_epoch,
        total_steps=math.ceil(per_epoch * epochs),
        save_steps=save,
        eval_steps=evals,
    )


def train_rows_from_stats(stats_path: Path, dataset: str) -> int:
    """Rows written for ``dataset`` (export_llamafactory's dataset_stats.json:
    ``{<dataset>: {"export": {"kept": N, ...}, "records": N, ...}}``)."""
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    part = stats.get(dataset)
    if isinstance(part, dict):
        export = part.get("export")
        if isinstance(export, dict) and isinstance(export.get("kept"), int):
            return int(export["kept"])
        if isinstance(part.get("records"), int):
            return int(part["records"])
    raise ValueError(f"{stats_path}: no row count for {dataset}")


# -- ZeRO A/B -----------------------------------------------------------------


def ab_dataset(
    data_dir: Path,
    out_dir: Path,
    *,
    dataset: str = "mas_deepr_sft",
    n_long: int = 32,
    n_random: int = 32,
    seed: int = 0,
    stress_tokens: int = 0,
    n_stress: int = 2,
) -> dict[str, object]:
    """Small dataset for the A/B: the longest rows (peak memory: the full run
    meets them too) + random ones. Rows and records files are line-aligned.

    ``stress_tokens`` > 0 (data without rows near the cutoff, e.g. a 50-question
    probe): ``n_stress`` extra rows, each real tool-using conversations joined
    end to end (same tools; the later ones without their system turn, so roles
    still alternate) until >= ``stress_tokens``; LLaMA-Factory cuts them to
    cutoff_len, i.e. the A/B measures memory at exactly the worst case."""
    info = json.loads((data_dir / "dataset_info.json").read_text(encoding="utf-8"))
    rows = (data_dir / f"{dataset}.jsonl").read_text(encoding="utf-8").splitlines()
    records = (data_dir / f"{dataset}.records.jsonl").read_text("utf-8").splitlines()
    if len(rows) != len(records):
        raise ValueError(f"{len(rows)} rows vs {len(records)} records: not aligned")
    tokens = [int(json.loads(r).get("n_tokens") or 0) for r in records]
    order = sorted(range(len(rows)), key=lambda i: -tokens[i])
    longest = order[:n_long]
    rest = order[n_long:]
    picked = longest + random.Random(seed).sample(rest, min(n_random, len(rest)))
    lines = [rows[i] for i in picked]
    stress = _stress_rows(rows, tokens, order, stress_tokens, n_stress)
    stress_lines = [line for line, _ in stress]
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{dataset}_ab"
    (out_dir / f"{name}.jsonl").write_text(
        "".join(x + "\n" for x in stress_lines + lines), encoding="utf-8"
    )
    entry = dict(info[dataset])
    entry["file_name"] = f"{name}.jsonl"
    (out_dir / "dataset_info.json").write_text(
        json.dumps({name: entry}, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "dataset": name,
        "rows": len(picked) + len(stress),
        "max_tokens": max(tokens[i] for i in picked),
        "mean_tokens": round(sum(tokens[i] for i in picked) / len(picked), 1),
        "stress_rows": len(stress),
        "stress_tokens_est": [est for _, est in stress],
    }


def _stress_rows(
    rows: list[str], tokens: list[int], order: list[int], target: int, n: int
) -> list[tuple[str, int]]:
    """Up to ``n`` (row, estimated tokens) joined rows of >= ``target`` tokens."""
    if target <= 0 or n <= 0:
        return []
    parsed = {i: json.loads(rows[i]) for i in order}
    tooled = [
        i for i in order if parsed[i].get("tools") and parsed[i].get("conversations")
    ]
    out: list[tuple[str, int]] = []
    used: set[int] = set()
    for head in tooled[:200]:  # bounded: tried heads x tooled rows
        if len(out) >= n:
            break
        if head in used:
            continue
        base = parsed[head]
        conv = list(base["conversations"])
        total, parts = tokens[head], [head]
        for j in tooled:
            if total >= target:
                break
            if j in used or j in parts or parsed[j]["tools"] != base["tools"]:
                continue
            tail = [m for m in parsed[j]["conversations"] if m.get("from") != "system"]
            if (
                not tail
                or tail[0].get("from") != "human"
                or conv[-1].get("from") != "gpt"
            ):
                continue
            conv += tail
            total += tokens[j]
            parts.append(j)
        if total < target:
            continue  # e.g. a tool set no other row shares
        used.update(parts)
        out.append(
            (json.dumps({**base, "conversations": conv}, ensure_ascii=False), total)
        )
    return out


@dataclass
class AbRun:
    stage: str
    ok_exit: bool
    saved: bool
    losses: dict[int, float] = field(default_factory=dict)
    tokens_per_s: float | None = None
    seconds_per_step: float | None = None
    peak_mem_gb: float | None = None
    problems: list[str] = field(default_factory=list)


def measure_ab(stage: str, run_dir: Path) -> AbRun:
    """One A/B candidate's run dir: trainer_log.jsonl, rc, mem_peak_mib,
    output/checkpoint-*/trainer_state.json (save worked)."""
    rc_path, mem_path = run_dir / "rc", run_dir / "mem_peak_mib"
    rc = int(rc_path.read_text().strip()) if rc_path.exists() else -1
    saved = any((run_dir / "output").glob("checkpoint-*/trainer_state.json"))
    entries = read_log(run_dir / "output" / "trainer_log.jsonl")
    run = AbRun(stage=stage, ok_exit=rc == 0, saved=saved)
    for e in train_entries(entries):
        run.losses[step_of(e)] = float(e["loss"])  # type: ignore[arg-type]
    steady = train_entries(entries)[1:]  # step 1 holds start-up costs
    run.tokens_per_s = tokens_per_s(steady)
    run.seconds_per_step = seconds_per_step(steady)
    if mem_path.exists():
        values = [int(v) for v in mem_path.read_text().split() if v.isdigit()]
        run.peak_mem_gb = round(max(values) / 1024, 1) if values else None
    return run


def choose_zero(
    runs: Sequence[AbRun],
    *,
    baseline: str = "z3",
    first_loss_rtol: float = 0.02,
    loss_rtol: float = 0.05,
    mem_limit_gb: float = 88.0,
    min_speedup: float = 1.10,
) -> tuple[str | None, list[AbRun]]:
    """Fastest candidate that ran, saved, fits in memory and matches the
    baseline's losses (first step: same weights, only reduction order
    differs). The baseline (proven memory) wins unless another is
    ``min_speedup`` faster. None: not even the baseline passed."""
    base = next((r for r in runs if r.stage == baseline), None)
    for run in runs:
        if not run.ok_exit:
            run.problems.append("exit code != 0")
        if not run.saved:
            run.problems.append("no complete checkpoint")
        if len(run.losses) < 2 or run.tokens_per_s is None:
            run.problems.append("too few logged steps")
        if any(not math.isfinite(v) for v in run.losses.values()):
            run.problems.append("non-finite loss")
        if run.peak_mem_gb is not None and run.peak_mem_gb > mem_limit_gb:
            run.problems.append(f"peak memory {run.peak_mem_gb} GB > {mem_limit_gb}")
        if base is not None and run is not base and base.losses:
            for step, value in sorted(run.losses.items()):
                ref = base.losses.get(step)
                if ref is None or not math.isfinite(ref):
                    continue
                tol = first_loss_rtol if step == min(base.losses) else loss_rtol
                if abs(value - ref) > tol * abs(ref):
                    run.problems.append(
                        f"loss at step {step} {value:.4f} vs {baseline} {ref:.4f}"
                    )
    passed = [r for r in runs if not r.problems]
    if not passed:
        return None, list(runs)
    best = max(passed, key=lambda r: r.tokens_per_s or 0.0)
    base_ok = base is not None and base in passed
    if base_ok and best is not base:
        assert base is not None
        speedup = (best.tokens_per_s or 0.0) / (base.tokens_per_s or 1.0)
        if speedup < min_speedup:
            best = base
    return best.stage, list(runs)


# -- status -------------------------------------------------------------------


def eval_losses(states: Sequence[Path]) -> tuple[int | None, dict[str, float]]:
    """Newest in-trainer validation losses from trainer_state.json files.

    LLaMA-Factory's trainer_log.jsonl has no per-dataset eval losses
    (eval_<dataset>_loss); trainer_state.json's log_history has them. Of the
    files that parse (one may be mid-write), the one with the highest
    global_step wins. Keys eval_mas_deepr_sft_val_<role>_loss -> <role>.
    """
    best: tuple[int, list[dict[str, object]]] | None = None
    for path in states:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            step = int(data.get("global_step") or 0)
            history = list(data.get("log_history") or [])
        except (OSError, ValueError, TypeError, AttributeError):
            continue
        if best is None or step > best[0]:
            best = (step, history)
    if best is None:
        return None, {}
    last_step: int | None = None
    losses: dict[str, float] = {}
    for entry in best[1]:
        if not isinstance(entry, dict):
            continue
        found = {
            k: v
            for k, v in entry.items()
            if k.startswith("eval_")
            and k.endswith("_loss")
            and isinstance(v, int | float)
            and math.isfinite(v)
        }
        if not found:
            continue
        at = entry.get("step")
        if not isinstance(at, int):
            continue
        if last_step is None or at > last_step:
            last_step, losses = at, {}
        if at == last_step:
            for key, value in found.items():
                name = key[len("eval_") : -len("_loss")] or "loss"
                name = name.removeprefix("mas_deepr_sft_val_")
                losses[name] = round(float(value), 4)
    return last_step, losses


def status(entries: Sequence[Entry], states: Sequence[Path] = ()) -> dict[str, object]:
    segs = segments(entries)
    current = segs[-1] if segs else []
    trains = train_entries(entries)
    last = trains[-1] if trains else {}
    evals = [e for e in entries if _num(e, "eval_loss") is not None]
    step, total = step_of(last), int(_num(last, "total_steps") or 0)
    sps = seconds_per_step(current)
    val_step, val = eval_losses(states)
    return {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "step": step,
        "total_steps": total,
        "epoch": _num(last, "epoch"),
        "loss": _num(last, "loss"),
        "lr": _num(last, "lr"),
        "tokens_per_s": round(v, 1) if (v := tokens_per_s(current)) else None,
        "seconds_per_step": round(sps, 1) if sps else None,
        "eta_hours": round((total - step) * sps / 3600, 2) if sps and total else None,
        "last_eval_loss": _num(evals[-1], "eval_loss") if evals else None,
        "val_step": val_step,
        "val_losses": val,
        "segments": len(segs),
        "bad_loss_steps": bad_losses(entries),
    }


# -- resume check -------------------------------------------------------------


def resume_check(
    entries: Sequence[Entry],
    *,
    ckpt_step: int,
    loss_rtol: float = 0.05,
    lr_rtol: float = 1e-3,
) -> dict[str, object]:
    """After stop + resume from checkpoint-<ckpt_step>: the new segment's first
    logged step must be the next logging step after the checkpoint (not 0),
    with the same learning rate (scheduler restored) and about the same loss
    (same data position) as the run before the stop logged at that step."""
    segs = segments(entries)
    result: dict[str, object] = {"ckpt_step": ckpt_step, "ok": False}
    if len(segs) < 2:
        result["problem"] = "no resumed segment yet"
        return result
    before = {step_of(e): e for e in train_entries([x for s in segs[:-1] for x in s])}
    after = train_entries(segs[-1])
    if not after:
        result["problem"] = "resumed segment has no logged step yet"
        return result
    first = after[0]
    step = step_of(first)
    result["first_resumed_step"] = step
    if step <= ckpt_step:
        result["problem"] = f"resumed at step {step} <= checkpoint {ckpt_step}"
        return result
    ref = before.get(step)
    if ref is None:
        result["problem"] = f"no pre-stop log at step {step} to compare"
        return result
    loss_a, loss_b = _num(ref, "loss"), _num(first, "loss")
    lr_a, lr_b = _num(ref, "lr"), _num(first, "lr")
    result.update(loss_before=loss_a, loss_after=loss_b, lr_before=lr_a, lr_after=lr_b)
    problems: list[str] = []
    if (
        loss_a is None
        or loss_b is None
        or abs(loss_b - loss_a) > loss_rtol * abs(loss_a)
    ):
        problems.append("loss differs")
    if (
        lr_a is None
        or lr_b is None
        or abs(lr_b - lr_a) > lr_rtol * max(abs(lr_a), 1e-12)
    ):
        problems.append("learning rate differs (scheduler not restored)")
    result["ok"] = not problems
    if problems:
        result["problem"] = "; ".join(problems)
    return result


# -- CLI ----------------------------------------------------------------------


def _write_json(path: Path | None, data: object) -> None:
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
        tmp.replace(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--stats", type=Path, required=True)
    p.add_argument("--dataset", default="mas_deepr_sft")
    p.add_argument("--global-batch", type=int, required=True)
    p.add_argument("--epochs", type=float, required=True)
    p.add_argument("--max-samples", type=int, default=None)
    a = sub.add_parser("ab-data")
    a.add_argument("--data-dir", type=Path, required=True)
    a.add_argument("--out-dir", type=Path, required=True)
    a.add_argument("--n-long", type=int, default=32)
    a.add_argument("--n-random", type=int, default=32)
    a.add_argument("--stress-tokens", type=int, default=0)
    a.add_argument("--n-stress", type=int, default=2)
    z = sub.add_parser("zero-ab")
    z.add_argument("--run", action="append", required=True, help="STAGE:RUN_DIR")
    z.add_argument("--out", type=Path, required=True)
    z.add_argument("--mem-limit-gb", type=float, default=88.0)
    s = sub.add_parser("status")
    s.add_argument("--log", type=Path, required=True)
    s.add_argument("--out", type=Path, default=None)
    s.add_argument(
        "--state",
        type=Path,
        action="append",
        default=[],
        help="trainer_state.json (repeatable; newest global_step wins)",
    )
    r = sub.add_parser("resume-check")
    r.add_argument("--log", type=Path, required=True)
    r.add_argument("--ckpt-step", type=int, required=True)
    r.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.command == "plan":
        rows = train_rows_from_stats(args.stats, args.dataset)
        if args.max_samples:
            rows = min(rows, args.max_samples)
        plan = make_plan(rows, global_batch=args.global_batch, epochs=args.epochs)
        for key, value in asdict(plan).items():
            print(f"PLAN_{key.upper()}={value}")
        return 0
    if args.command == "ab-data":
        info = ab_dataset(
            args.data_dir,
            args.out_dir,
            n_long=args.n_long,
            n_random=args.n_random,
            stress_tokens=args.stress_tokens,
            n_stress=args.n_stress,
        )
        print(json.dumps(info))
        return 0
    if args.command == "zero-ab":
        runs = []
        for spec in args.run:
            stage, run_dir = spec.split(":", 1)
            runs.append(measure_ab(stage, Path(run_dir)))
        choice, judged = choose_zero(runs, mem_limit_gb=args.mem_limit_gb)
        _write_json(args.out, {"chosen": choice, "runs": [asdict(r) for r in judged]})
        for run in judged:
            verdict = (
                "OK" if not run.problems else "REJECTED: " + "; ".join(run.problems)
            )
            losses = {k: round(v, 4) for k, v in run.losses.items()}
            print(
                f"zero-ab {run.stage}: tokens/s={run.tokens_per_s} "
                f"s/step={run.seconds_per_step} peak={run.peak_mem_gb}GB "
                f"losses={losses} {verdict}",
                file=sys.stderr,
            )
        print(choice or "")
        return 0 if choice else 1
    if args.command == "status":
        result = status(read_log(args.log), args.state)
        _write_json(args.out, result)
        print(json.dumps(result))
        return EXIT_NAN if result["bad_loss_steps"] else 0
    result = resume_check(read_log(args.log), ckpt_step=args.ckpt_step)
    _write_json(args.out, result)
    print(json.dumps(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
