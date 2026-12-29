"""Thesis tables from run artifacts -> one JSON that dashboards and figures read.

Read-only: it never writes into run directories. Every input is optional; a
missing file leaves its section out (results arrive over days)::

    python -m mas_deepr_eden.thesis.collect --root runs/thesis/cache \
        --out runs/thesis/thesis_data.json

``--root`` mirrors the Eden layout (``jobs/thesis_refresh.sh`` pulls it)::

    gen/v2/{filtered.stats.json, run_stats.json, summary.json, report/*.json}
    data/sft/{dataset_stats.json, report/leakage.json}
    sft/<run>/{trainer_state.json, train_plan.env, zero_ab.json, resume_test.json}
    sft/<run>/evals/step-N/{metrics.json, graded.json, KEEP,
                            gen/<set>/telemetry/tool_calls.jsonl}
    eval_final/<model>/<bench>/{results.json, per_question.jsonl}   (thesis.final)
    grpo/<run>/{step_metrics.jsonl, groups.jsonl, ..., evals/step-N/}   (thesis.grpo)

Defaults are the 8B thinking run (gen/v3-think, data/sft-8b-think,
sft/qwen3-8b-think); the 4B run: ``--run qwen3-4b --gen v2 --data sft``.
"""

import argparse
import csv
import json
import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mas_deepr_eden.thesis.final import final_section
from mas_deepr_eden.thesis.grpo import DEFAULT_RUNS, grpo_section
from mas_deepr_eden.thesis.tracking import tracking_rows

Row = dict[str, Any]
EVAL_SETS = ("indomain", "frames", "research_qa")
ROLES = ("manager", "browser", "synthesizer")
_STEP = re.compile(r"step-(\d+)$")
_VAL_LOSS = re.compile(r"eval_mas_deepr_sft_val_(\w+)_loss$")


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _jsonl(path: Path) -> Iterator[Row]:
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _env(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() and not key.startswith("#"):
                out[key.strip()] = value.strip()
    return out


def _ratio(num: object, den: object) -> float | None:
    if isinstance(num, int | float) and isinstance(den, int | float) and den:
        return float(num) / float(den)
    return None


# -- data ----------------------------------------------------------------------


def source_table(path: Path) -> list[Row]:
    """Kept questions per source and type, with the size of the teacher's runs
    (means per kept question), from ``every-question.csv``."""
    try:
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    except OSError:
        return []
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for r in rows:
        groups.setdefault((r["source"], r["type"]), []).append(r)
    out: list[Row] = []
    for (source, kind), all_rows in sorted(groups.items()):
        kept = [r for r in all_rows if r["kept"] == "True"]
        means = {
            key: _ratio(sum(int(r[key]) for r in kept), len(kept))
            for key in ("tool_calls", "words_written", "words_from_tools")
        }
        out.append(
            {
                "source": source,
                "type": kind,
                "questions": len(all_rows),
                "kept": len(kept),
                **means,
            }
        )
    return out


def data_section(gen_dir: Path, data_dir: Path) -> Row:
    out: Row = {}
    if sources := source_table(gen_dir / "every-question.csv"):
        out["sources"] = sources
    stats = _json(gen_dir / "filtered.stats.json")
    report = _json(gen_dir / "report" / "filter_report.json")
    if stats:
        out["funnel"] = {
            "questions": [stats.get("input_questions"), stats.get("kept_questions")],
            "records": [stats.get("input_records"), stats.get("kept_records")],
            **{
                f"records/{r}": [
                    (stats.get("input_by_role") or {}).get(r),
                    (stats.get("kept_by_role") or {}).get(r),
                ]
                for r in ROLES
            },
        }
        out["judge"] = {
            "calls": stats.get("judge_calls"),
            "grading_errors": stats.get("grading_errors"),
        }
    if report:
        agg = report["aggregate"]
        out["by_source"] = [
            {
                "source": source,
                "questions": d["questions"],
                "kept": d["kept_questions"],
                "yield": _ratio(d["kept_questions"], d["questions"]),
                **{f"reason/{r}": n for r, n in d["reasons"].items()},
            }
            for source, d in agg["by_source"].items()
        ]
        out["reasons"] = agg["reasons"]
        out["record_rejects"] = agg["record_rejects"]
        out["kept_methods"] = agg["kept_methods"]
        out["kept_grounding"] = agg["kept_grounding"]
    ds = _json(data_dir / "dataset_stats.json")
    if ds:
        train = ds.get("mas_deepr_sft") or {}
        out["training_set"] = {
            "rows": train.get("records"),
            "questions": train.get("questions"),
            "by_role": train.get("by_role"),
            "by_source_rows": train.get("by_source"),
            "by_kind_rows": train.get("by_kind"),
            "tokens_total": train.get("tokens_total"),
            "tokens": train.get("tokens"),
            "tokens_by_role": train.get("tokens_by_role"),
            "browser_tool_calls": train.get("browser_tool_calls"),
            "trained_token_share": train.get("trained_char_share"),
            "excluded_questions": ds.get("excluded_questions"),
            "val_rows": {
                k.removeprefix("mas_deepr_sft_val_"): v.get("records")
                for k, v in ds.items()
                if k.startswith("mas_deepr_sft_val_") and isinstance(v, dict)
            },
        }
    leak = _json(data_dir / "report" / "leakage.json")
    if leak:
        out["contamination"] = {
            name: {
                "questions": v["eval_questions"],
                "exact": len(v["exact"]),
                "near": len(v["near"]),
                "near_ge_0.75": sum(1 for r in v["near"] if r["overlap"] >= 0.75),
            }
            for name, v in leak["sets"].items()
        }
    run_stats = _json(gen_dir / "run_stats.json")
    summary = _json(gen_dir / "summary.json")
    teacher: Row = {}
    if summary and summary.get("llm"):
        teacher["by_role"] = {
            role: {
                "calls": d.get("calls"),
                "input_tokens_mean": (d.get("input_tokens") or {}).get("mean"),
                "output_tokens_mean": (d.get("output_tokens") or {}).get("mean"),
                "latency_s_p50": (d.get("latency_s") or {}).get("p50"),
            }
            for role, d in summary["llm"].items()
            if isinstance(d, dict)
        }
    if run_stats:
        ok = run_stats.get("ok") or 0
        teacher["last_job"] = {
            "questions": ok,
            "prompt_tokens_per_q": _ratio(run_stats.get("prompt_tokens"), ok),
            "completion_tokens_per_q": _ratio(run_stats.get("completion_tokens"), ok),
            "llm_calls_per_q": _ratio(run_stats.get("llm_calls"), ok),
            "questions_per_hour": _ratio(ok * 3600, run_stats.get("elapsed_s")),
        }
    if teacher:
        out["teacher"] = teacher
    return out


# -- training --------------------------------------------------------------------


def training_section(sft_dir: Path) -> Row:
    out: Row = {}
    state = _json(sft_dir / "trainer_state.json")
    if state:
        train: list[Row] = []
        val: list[Row] = []
        for entry in state.get("log_history") or []:
            step = entry.get("step")
            if "loss" in entry:
                train.append(
                    {
                        "step": step,
                        "epoch": entry.get("epoch"),
                        "loss": entry.get("loss"),
                        "lr": entry.get("learning_rate"),
                        "grad_norm": entry.get("grad_norm"),
                        "tokens_seen": entry.get("num_input_tokens_seen"),
                    }
                )
            for key, value in entry.items():
                match = _VAL_LOSS.match(key)
                if match:
                    val.append(
                        {
                            "step": step,
                            "epoch": entry.get("epoch"),
                            "role": match.group(1),
                            "loss": value,
                        }
                    )
        out["train_curve"] = train
        out["val_curve"] = val
        out["global_step"] = state.get("global_step")
        out["max_steps"] = state.get("max_steps")
    # trainer_log.jsonl (LLaMA-Factory, synced every minute) is newer than the
    # trainer_state.json copy (per checkpoint): it extends the train curve.
    seen = {p["step"] for p in out.get("train_curve", [])}
    extra = [
        {
            "step": e.get("current_steps"),
            "epoch": e.get("epoch"),
            "loss": e.get("loss"),
            "lr": e.get("lr"),
            "grad_norm": None,
            "tokens_seen": e.get("total_tokens"),
            "tokens_per_s": e.get("throughput"),
        }
        for e in _jsonl(sft_dir / "trainer_log.jsonl")
        if "loss" in e and e.get("current_steps") not in seen
    ]
    if extra:
        out["train_curve"] = sorted(
            out.get("train_curve", []) + extra, key=lambda p: p["step"] or 0
        )
    plan = _env(sft_dir / "train_plan.env")
    if plan:
        out["plan"] = plan
    for name in ("zero_ab.json", "resume_test.json"):
        value = _json(sft_dir / name)
        if value is not None:
            out[name.removesuffix(".json")] = value
    return out


# -- evals -----------------------------------------------------------------------


def _pick(metrics: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = metrics.get(key)
        if isinstance(value, int | float):
            return float(value)
    return None


def tool_mix(step_dir: Path) -> dict[str, dict[str, int]]:
    """Tool calls by tool name per eval set (telemetry)."""
    mix: dict[str, dict[str, int]] = {}
    for name in EVAL_SETS:
        path = step_dir / "gen" / name / "telemetry" / "tool_calls.jsonl"
        counts = Counter(str(r.get("tool_name")) for r in _jsonl(path))
        if counts:
            mix[name] = dict(counts.most_common())
    return mix


def step_label(step: int, epoch: float | None, keep: bool) -> str:
    if step == 0:
        return "base"
    if epoch is not None:
        return f"step {step} (ep {epoch:.2f})"
    return f"step {step}" + (" *" if keep else "")


def eval_section(sft_dir: Path, epochs_by_step: Mapping[int, float]) -> list[Row]:
    rows: list[Row] = []
    evals = sft_dir / "evals"
    if not evals.is_dir():
        return rows
    steps = sorted(
        (int(m.group(1)), d)
        for d in evals.iterdir()
        if d.is_dir() and (m := _STEP.search(d.name))
    )
    for step, d in steps:
        metrics: Row = _json(d / "metrics.json") or {}
        graded: Row = _json(d / "graded.json") or {}
        if not metrics and not graded:
            continue
        both = {**metrics, **graded}
        row: Row = {
            "step": step,
            "epoch": epochs_by_step.get(step, 0.0 if step == 0 else None),
            "label": step_label(step, epochs_by_step.get(step), (d / "KEEP").exists()),
            "graded": bool(graded),
            "frames_acc": _pick(
                both, "graded/frames/short/acc", "eval/frames/short/acc"
            ),
            "rqa_score": _pick(both, "graded/research_qa/long/score"),
            "rqa_cited": _pick(both, "eval/research_qa/long/answered_cited"),
            "indomain_short_acc": _pick(
                both, "graded/indomain/short/acc", "eval/indomain/short/acc"
            ),
            "indomain_long": _pick(both, "graded/indomain/long/score"),
            "overall": _pick(both, "progress/graded", "progress/interim"),
        }
        for name in EVAL_SETS:
            n = _pick(both, f"eval/{name}/n")
            row[f"{name}/tool_calls_per_q"] = _ratio(
                _pick(both, f"eval/{name}/tools/calls"), n
            )
            row[f"{name}/completion_tokens_per_q"] = _ratio(
                _pick(both, f"eval/{name}/run/completion_tokens"), n
            )
            row[f"{name}/prompt_tokens_per_q"] = _ratio(
                _pick(both, f"eval/{name}/run/prompt_tokens"), n
            )
            row[f"{name}/llm_calls_per_q"] = _ratio(
                _pick(both, f"eval/{name}/run/llm_calls"), n
            )
            row[f"{name}/structure_ok"] = _pick(both, f"eval/{name}/structure_ok")
            row[f"{name}/transport_failed"] = _pick(
                both, f"eval/{name}/tools/transport_failed"
            )
        row["probe"] = {k: v for k, v in both.items() if k.startswith("probe/")}
        row["tool_mix"] = tool_mix(d)
        rows.append(row)
    return rows


def collect(
    root: Path,
    run: str = "qwen3-8b-think",
    gen: str = "v3-think",
    data: str = "sft-8b-think",
    base: str = "base-qwen3-8b-think",
    grpo_runs: Sequence[str] = DEFAULT_RUNS,
) -> Row:
    sft_dir = root / "sft" / run
    training = training_section(sft_dir)
    epochs: dict[int, float] = {}
    for point in training.get("train_curve", []) + training.get("val_curve", []):
        if isinstance(point.get("step"), int) and point.get("epoch") is not None:
            epochs[point["step"]] = float(point["epoch"])
    evals = eval_section(sft_dir, epochs)
    base_dir = root / "eval_final" / base
    tracking = tracking_rows(sft_dir, base_dir, epochs)
    grpo = grpo_section(root / "grpo", grpo_runs)
    for entry in grpo:
        run_dir = root / "grpo" / entry["run"]
        entry["evals"] = eval_section(run_dir, {})
        entry["tracking"] = [
            r for r in tracking_rows(run_dir, base_dir, {}) if r["step"] > 0
        ]
    # GRPO starts from this SFT checkpoint: its tracking eval is GRPO step 0
    chosen = (_json(sft_dir / "FINAL_MODEL.json") or {}).get("step")
    start = [e for e in evals if chosen is not None and e["step"] == chosen]
    start_tracking = [r for r in tracking if chosen is not None and r["step"] == chosen]
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "run": run,
        "data": data_section(root / "gen" / gen, root / "data" / data),
        "training": training,
        "evals": evals,
        "tracking": tracking,
        "grpo": {
            "start_eval": start[0] if start else None,
            "start_tracking": start_tracking[0] if start_tracking else None,
            "runs": grpo,
        },
        "final": final_section(root / "eval_final", base),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", default="qwen3-8b-think")
    parser.add_argument("--gen", default="v3-think", help="gen/<GEN> under --root")
    parser.add_argument("--data", default="sft-8b-think", help="data/<DATA>")
    parser.add_argument(
        "--base", default="base-qwen3-8b-think", help="eval_final label"
    )
    parser.add_argument(
        "--grpo",
        default=",".join(DEFAULT_RUNS),
        help="grpo/<RUN>s in training order, comma-separated",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    grpo_runs = [r for r in args.grpo.split(",") if r]
    result = collect(args.root, args.run, args.gen, args.data, args.base, grpo_runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(
        json.dumps(
            {
                "data": sorted(result["data"]),
                "training": sorted(result["training"]),
                "evals": [r["label"] for r in result["evals"]],
                "final": sorted(result["final"]["models"]),
                "grpo": {
                    r["run"]: r["summary"]["steps"] for r in result["grpo"]["runs"]
                },
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
