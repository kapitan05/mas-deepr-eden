"""Shared utilities for the 3-engine 8B GRPO spikes (Milestone 2.3-2.5).

1. ``gen-dataset``: creates deterministic, verifiable long-context synthetic
   prompts (default ~10k prompt tokens, exercising real 16k learner VRAM) in
   the exact schema expected by ``trl``, ``open_instruct``, or ``verl``.
2. ``parse-gpu-csv``: parses ``nvidia-smi`` CSV logs into per-GPU peak GiB and
   mean GPU utilization.
3. ``write-summary``: aggregates spike results and evaluates the Gate A bar
   (learner peak VRAM <= 78 GiB/GPU, weight sync ``REPLICAS_MATCH`` where
   applicable, checkpoint save+resume verified).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import socket
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

DatasetFormat = Literal["trl", "open_instruct", "verl"]

_FILLER_SENTENCES = (
    "Research note {k}: archival catalog entry {a} reports baseline metric {b} "
    "across multi-hop evidence documents without contradicting primary records.",
    "Evidence log {k}: cross-referenced citation block {a} summarizes annual "
    "benchmark audit {b} from peer-reviewed repositories and public indexes.",
    "Context digest {k}: retrieved passage {a} preserves chronological ordering "
    "for record {b} so synthesis remains grounded in verifiable facts.",
)


def make_long_math_prompt(
    index: int,
    *,
    target_prompt_tokens: int = 8192,
    seed: int = 0,
) -> tuple[str, str]:
    """Build a deterministic long-context arithmetic prompt + integer answer.

    Targets roughly ``target_prompt_tokens`` (~4 chars/token) of realistic
    evidence-digest context followed by an exact verifiable sum so all three
    GRPO engines experience the same 16k-class attention/activation footprint
    without needing external dataset downloads or LLM judges.
    """
    rng = random.Random(seed * 10000 + index)
    x = rng.randint(17, 499)
    y = rng.randint(13, 499)
    answer = str(x + y)

    header = (
        f"You are analyzing research dossier #{index + 1}. "
        "Read the retrieved notes below, think step by step, and give the exact "
        "numeric answer to the final question.\n\n"
    )
    question = (
        f"\nFinal question: In dossier #{index + 1}, "
        f"count A is {x} and count B is {y}. "
        "What is A + B? Give your final integer answer in the form: #### <number>"
    )
    target_chars = max(0, target_prompt_tokens * 4 - len(header) - len(question))
    chunks: list[str] = []
    cur = 0
    k = 0
    while cur < target_chars:
        tpl = _FILLER_SENTENCES[k % len(_FILLER_SENTENCES)]
        line = tpl.format(
            k=k + 1,
            a=rng.randint(1000, 9999),
            b=rng.randint(10, 999),
        )
        chunks.append(line)
        cur += len(line) + 1
        k += 1

    body = "\n".join(chunks)
    prompt = f"{header}{body}{question}" if body else f"{header}{question}"
    return prompt, answer


def generate_spike_dataset(
    *,
    fmt: DatasetFormat,
    out_path: Path,
    n_samples: int = 64,
    target_prompt_tokens: int = 8192,
    seed: int = 0,
) -> dict[str, Any]:
    """Write a synthetic dataset in ``trl``, ``open_instruct``, or ``verl`` format."""
    rows: list[dict[str, Any]] = []
    char_lens: list[int] = []
    for idx in range(n_samples):
        prompt, answer = make_long_math_prompt(
            idx, target_prompt_tokens=target_prompt_tokens, seed=seed
        )
        char_lens.append(len(prompt))
        if fmt == "trl":
            rows.append(
                {
                    "id": f"spike-{idx:04d}",
                    "prompt": prompt,
                    "answer": answer,
                    "source": "spike_math",
                }
            )
        elif fmt == "open_instruct":
            rows.append(
                {
                    "id": f"spike-{idx:04d}",
                    "dataset": "gsm8k",
                    "messages": [{"role": "user", "content": prompt}],
                    "ground_truth": answer,
                }
            )
        elif fmt == "verl":
            rows.append(
                {
                    "data_source": "openai/gsm8k",
                    "prompt": [{"role": "user", "content": prompt}],
                    "ability": "math",
                    "reward_model": {"style": "rule", "ground_truth": answer},
                    "extra_info": {"split": "train", "index": idx, "answer": answer},
                }
            )
        else:
            raise ValueError(f"unsupported format: {fmt}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "verl" or out_path.suffix == ".parquet":
        import pyarrow as pa  # type: ignore[import-untyped]
        import pyarrow.parquet as pq  # type: ignore[import-untyped]

        table = pa.Table.from_pylist(rows)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        pq.write_table(table, tmp)
        tmp.replace(out_path)
    else:
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp.replace(out_path)

    return {
        "format": fmt,
        "path": str(out_path),
        "n_samples": len(rows),
        "target_prompt_tokens": target_prompt_tokens,
        "mean_prompt_chars": round(sum(char_lens) / len(char_lens), 1)
        if char_lens
        else 0.0,
    }


def parse_gpu_csv(path: Path) -> dict[str, Any]:
    """Parse ``nvidia-smi`` CSV (ts, idx, util%, mem MiB) or (idx, mem MiB)."""
    if not path.is_file():
        return {"gpus": {}, "peak_mib": 0.0, "peak_gib": 0.0}
    peaks: dict[str, float] = defaultdict(float)
    util_sum: dict[str, float] = defaultdict(float)
    util_n: dict[str, int] = defaultdict(int)

    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) < 2:
            continue
        try:
            if len(parts) >= 4:
                gpu = parts[1]
                util = float(parts[2].replace("%", "").strip())
                mem = float(parts[3].replace("MiB", "").strip())
                util_sum[gpu] += util
                util_n[gpu] += 1
            else:
                gpu = parts[0]
                mem = float(parts[1].replace("MiB", "").strip())
        except ValueError:
            continue
        if mem > peaks[gpu]:
            peaks[gpu] = mem

    gpus: dict[str, dict[str, float]] = {}
    for gpu in sorted(peaks):
        entry: dict[str, float] = {
            "peak_mib": round(peaks[gpu], 1),
            "peak_gib": round(peaks[gpu] / 1024.0, 2),
        }
        if util_n[gpu]:
            entry["mean_util_pct"] = round(util_sum[gpu] / util_n[gpu], 1)
        gpus[f"gpu{gpu}"] = entry

    overall_mib = max(peaks.values(), default=0.0)
    return {
        "gpus": gpus,
        "peak_mib": round(overall_mib, 1),
        "peak_gib": round(overall_mib / 1024.0, 2),
    }


def evaluate_gate_a(
    *,
    train_ok: bool,
    resume_ok: bool,
    learner_peak_gib: float,
    sync_status: str = "SKIPPED",
    vram_limit_gib: float = 78.0,
) -> dict[str, Any]:
    """Evaluate Gate A acceptance criteria from docs/plan/grpo-8b-plan.md."""
    reasons: list[str] = []
    if not train_ok:
        reasons.append("train_failed")
    if not resume_ok:
        reasons.append("resume_failed")
    if learner_peak_gib <= 0:
        reasons.append("missing_vram_telemetry")
    elif learner_peak_gib > vram_limit_gib:
        reasons.append(f"learner_peak_gib={learner_peak_gib:.2f}>{vram_limit_gib:.1f}")
    if sync_status == "REPLICAS_MISMATCH":
        reasons.append("weight_sync_mismatch")
    return {
        "gate_a_pass": len(reasons) == 0,
        "reasons": reasons,
        "vram_limit_gib": vram_limit_gib,
    }


def build_spike_summary(
    *,
    engine: str,
    model: str,
    mode: str,
    train_ok: bool,
    resume_ok: bool,
    sync_status: str = "SKIPPED",
    sync_seconds: float | None = None,
    wall_seconds: float | None = None,
    node0_gpu_csv: Path | None = None,
    node1_gpu_csv: Path | None = None,
    learner_node: Literal["node0", "node1", "both"] = "node1",
    extra: dict[str, Any] | None = None,
    vram_limit_gib: float = 78.0,
) -> dict[str, Any]:
    node0: dict[str, Any] = (
        parse_gpu_csv(node0_gpu_csv) if node0_gpu_csv else {"gpus": {}, "peak_gib": 0.0}
    )
    node1: dict[str, Any] = (
        parse_gpu_csv(node1_gpu_csv) if node1_gpu_csv else {"gpus": {}, "peak_gib": 0.0}
    )
    if learner_node == "node0":
        learner_peak = float(node0["peak_gib"])
    elif learner_node == "both":
        learner_peak = max(float(node0["peak_gib"]), float(node1["peak_gib"]))
    else:
        learner_peak = float(node1["peak_gib"]) or float(node0["peak_gib"])

    gate = evaluate_gate_a(
        train_ok=train_ok,
        resume_ok=resume_ok,
        learner_peak_gib=learner_peak,
        sync_status=sync_status,
        vram_limit_gib=vram_limit_gib,
    )
    summary: dict[str, Any] = {
        "engine": engine,
        "model": model,
        "mode": mode,
        "train_ok": train_ok,
        "resume_ok": resume_ok,
        "sync_status": sync_status,
        "sync_seconds": round(sync_seconds, 2) if sync_seconds is not None else None,
        "wall_seconds": round(wall_seconds, 1) if wall_seconds is not None else None,
        "learner_peak_gib": round(learner_peak, 2),
        "node0_gpu": node0,
        "node1_gpu": node1,
        "gate_a": gate,
        "provenance": {
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "task_id": os.environ.get("TASK_ID"),
            "code_sha": os.environ.get("CODE_SHA"),
            "host": socket.gethostname().split(".")[0],
        },
    }
    if extra:
        summary["extra"] = extra
    return summary


def _flatten_metrics(data: dict[str, Any], prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten_metrics(value, f"{name}/"))
        elif isinstance(value, int | float):
            out[name] = float(value)
    return out


def push_spike_to_wandb(
    summary: dict[str, Any],
    *,
    project: str,
    name: str,
    group: str | None = None,
    job_type: str = "grpo-spike",
) -> bool:
    """Best-effort W&B upload of spike Gate A summary & per-GPU peaks."""
    if not os.environ.get("WANDB_API_KEY") or os.environ.get("OBS_WANDB") == "0":
        return False
    try:
        import wandb

        run = wandb.init(
            project=project,
            name=name,
            group=group or os.environ.get("SLURM_JOB_ID"),
            job_type=job_type,
            config={
                "engine": summary.get("engine"),
                "model": summary.get("model"),
                "mode": summary.get("mode"),
                "sync_status": summary.get("sync_status"),
                "provenance": summary.get("provenance"),
                "extra": summary.get("extra"),
            },
            reinit=True,
        )
        run.summary.update(_flatten_metrics(summary))
        run.finish()
        return True
    except Exception as exc:
        logger.warning("spike W&B upload failed (%s); continuing", exc)
        return False


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser(
        "gen-dataset", help="Generate synthetic long-context dataset"
    )
    p_gen.add_argument(
        "--format", choices=["trl", "open_instruct", "verl"], required=True
    )
    p_gen.add_argument("--out", type=Path, required=True)
    p_gen.add_argument("--n-samples", type=int, default=64)
    p_gen.add_argument("--target-prompt-tokens", type=int, default=8192)
    p_gen.add_argument("--seed", type=int, default=0)

    p_gpu = sub.add_parser("parse-gpu-csv", help="Parse nvidia-smi CSV telemetry")
    p_gpu.add_argument("csv_path", type=Path)

    p_sum = sub.add_parser("write-summary", help="Write Gate A spike summary JSON")
    p_sum.add_argument("--engine", required=True)
    p_sum.add_argument("--model", required=True)
    p_sum.add_argument("--mode", required=True)
    p_sum.add_argument("--train-ok", action="store_true")
    p_sum.add_argument("--resume-ok", action="store_true")
    p_sum.add_argument("--sync-status", default="SKIPPED")
    p_sum.add_argument("--sync-seconds", type=float, default=None)
    p_sum.add_argument("--wall-seconds", type=float, default=None)
    p_sum.add_argument("--node0-gpu-csv", type=Path, default=None)
    p_sum.add_argument("--node1-gpu-csv", type=Path, default=None)
    p_sum.add_argument(
        "--learner-node", choices=["node0", "node1", "both"], default="node1"
    )
    p_sum.add_argument("--vram-limit-gib", type=float, default=78.0)
    p_sum.add_argument("--extra-json", type=Path, default=None)
    p_sum.add_argument("--out", type=Path, required=True)
    p_sum.add_argument("--wandb-project", default=None)
    p_sum.add_argument("--wandb-name", default=None)
    p_sum.add_argument("--wandb-group", default=None)
    p_sum.add_argument("--job-type", default="grpo-spike")

    args = parser.parse_args(argv)
    if args.cmd == "gen-dataset":
        info = generate_spike_dataset(
            fmt=args.format,
            out_path=args.out,
            n_samples=args.n_samples,
            target_prompt_tokens=args.target_prompt_tokens,
            seed=args.seed,
        )
        print(json.dumps(info))
        return 0

    if args.cmd == "parse-gpu-csv":
        print(json.dumps(parse_gpu_csv(args.csv_path)))
        return 0

    extra = (
        json.loads(args.extra_json.read_text(encoding="utf-8"))
        if args.extra_json and args.extra_json.is_file()
        else None
    )
    summary = build_spike_summary(
        engine=args.engine,
        model=args.model,
        mode=args.mode,
        train_ok=args.train_ok,
        resume_ok=args.resume_ok,
        sync_status=args.sync_status,
        sync_seconds=args.sync_seconds,
        wall_seconds=args.wall_seconds,
        node0_gpu_csv=args.node0_gpu_csv,
        node1_gpu_csv=args.node1_gpu_csv,
        learner_node=args.learner_node,
        extra=extra,
        vram_limit_gib=args.vram_limit_gib,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    if args.wandb_project:
        push_spike_to_wandb(
            summary,
            project=args.wandb_project,
            name=args.wandb_name or f"spike-{args.engine}-{args.mode}",
            group=args.wandb_group,
            job_type=args.job_type,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
