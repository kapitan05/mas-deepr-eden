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
import re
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


_RAY_ACTOR_IP_RE = re.compile(
    r"\(([A-Za-z0-9_.:-]+)\s+pid=\d+(?:,\s*ip=([0-9A-Za-z._:-]+))?\)"
)
_LEARNER_ACTOR_TOKENS = (
    "policytrainerraygroup",
    "actorrolloutrefworker",
    "workerdict",
    "actorworker",
    "learner",
)
_VLLM_ACTOR_TOKENS = (
    "llmrayactor",
    "vllm",
    "enginecore",
    "asyncllm",
)
_SYNC_TIME_PATTERNS = (
    re.compile(
        r"(?:perf/weight_sync_time|time/broadcast_weights|broadcast_weights_time|"
        r"timing_s/update_weights|timing_s/sync_weights|weight_sync_time|"
        r"sync_weights_time|SPIKE_SYNC[^\n]*?sync_s)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
        re.IGNORECASE,
    ),
)


def detect_learner_gpus(
    log_text: str,
    *,
    node0_hosts: Sequence[str],
    node1_hosts: Sequence[str],
    ngpus_per_node: int = 2,
) -> list[str] | None:
    """Identify learner GPU IDs (e.g. ``['node1:0', 'node1:1']``) from Ray logs.

    Matches Ray actor prefixes ``(ActorName pid=..., ip=...)`` against Node 0 /
    Node 1 IPs/hostnames so disaggregated 2+2 spikes measure ONLY learner GPUs
    and never include vLLM's memory reservation.
    """
    n0 = {h.strip() for h in node0_hosts if h.strip()}
    n1 = {h.strip() for h in node1_hosts if h.strip()}
    learner_nodes: set[str] = set()
    vllm_nodes: set[str] = set()

    for m in _RAY_ACTOR_IP_RE.finditer(log_text):
        actor = m.group(1).lower()
        ip = (m.group(2) or "").strip()
        node: str | None = None
        if ip:
            if ip in n0:
                node = "node0"
            elif ip in n1:
                node = "node1"
        else:
            # Ray omits ip= for actors running on the head node (node0).
            node = "node0"
        if node is None:
            continue
        if any(tok in actor for tok in _VLLM_ACTOR_TOKENS):
            vllm_nodes.add(node)
        elif any(tok in actor for tok in _LEARNER_ACTOR_TOKENS):
            learner_nodes.add(node)

    # Disaggregated fallback: if only vLLM's node was logged, learner is on the other.
    if not learner_nodes and len(vllm_nodes) == 1 and n0 and n1:
        other = "node1" if "node0" in vllm_nodes else "node0"
        learner_nodes.add(other)

    if not learner_nodes:
        return None
    out: list[str] = []
    for node in sorted(learner_nodes):
        for g in range(ngpus_per_node):
            out.append(f"{node}:{g}")
    return out


def parse_sync_seconds(log_text: str) -> float | None:
    """Extract max measured weight-sync duration (seconds) from engine logs."""
    vals: list[float] = []
    for pat in _SYNC_TIME_PATTERNS:
        for m in pat.finditer(log_text):
            try:
                v = float(m.group(1))
            except ValueError:
                continue
            if v >= 0.0:
                vals.append(v)
    return round(max(vals), 3) if vals else None


def evaluate_gate_a(
    *,
    train_ok: bool,
    resume_ok: bool,
    learner_peak_gib: float,
    sync_status: str = "SKIPPED",
    sync_seconds: float | None = None,
    vram_limit_gib: float = 78.0,
    max_sync_seconds: float = 15.0,
) -> dict[str, Any]:
    """Evaluate Gate A acceptance criteria from docs/plan/grpo-8b-plan.md.

    Requires a measured weight-sync parity match (``REPLICAS_MATCH``);
    ``SKIPPED``, ``FAILED``, and unverified ``INTERNAL_*`` statuses fail Gate A.
    """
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
    elif sync_status != "REPLICAS_MATCH":
        reasons.append(f"sync_not_verified:{sync_status}")
    if sync_seconds is not None and sync_seconds > max_sync_seconds:
        reasons.append(f"sync_seconds={sync_seconds:.2f}>{max_sync_seconds:.1f}")
    return {
        "gate_a_pass": len(reasons) == 0,
        "reasons": reasons,
        "vram_limit_gib": vram_limit_gib,
        "max_sync_seconds": max_sync_seconds,
    }


def _gpu_peaks_by_id(node0: dict[str, Any], node1: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for node_name, data in (("node0", node0), ("node1", node1)):
        for gkey, gval in (data.get("gpus") or {}).items():
            idx = gkey.removeprefix("gpu")
            out[f"{node_name}:{idx}"] = float(gval.get("peak_gib", 0.0))
    return out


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
    learner_gpus: Sequence[str] | None = None,
    extra: dict[str, Any] | None = None,
    vram_limit_gib: float = 78.0,
    max_sync_seconds: float = 15.0,
) -> dict[str, Any]:
    node0: dict[str, Any] = (
        parse_gpu_csv(node0_gpu_csv) if node0_gpu_csv else {"gpus": {}, "peak_gib": 0.0}
    )
    node1: dict[str, Any] = (
        parse_gpu_csv(node1_gpu_csv) if node1_gpu_csv else {"gpus": {}, "peak_gib": 0.0}
    )
    selected_gpus = [g.strip() for g in (learner_gpus or []) if g.strip()]
    if selected_gpus:
        peaks = _gpu_peaks_by_id(node0, node1)
        learner_peak = max((peaks.get(g, 0.0) for g in selected_gpus), default=0.0)
        rollout_peak = max(
            (v for k, v in peaks.items() if k not in set(selected_gpus)), default=0.0
        )
    elif learner_node == "node0":
        learner_peak = float(node0["peak_gib"])
        rollout_peak = float(node1["peak_gib"])
    elif learner_node == "both":
        learner_peak = max(float(node0["peak_gib"]), float(node1["peak_gib"]))
        rollout_peak = 0.0
    else:
        # Never fall back to node0 (vLLM) when node1 learner telemetry is missing.
        learner_peak = float(node1["peak_gib"])
        rollout_peak = float(node0["peak_gib"])

    gate = evaluate_gate_a(
        train_ok=train_ok,
        resume_ok=resume_ok,
        learner_peak_gib=learner_peak,
        sync_status=sync_status,
        sync_seconds=sync_seconds,
        vram_limit_gib=vram_limit_gib,
        max_sync_seconds=max_sync_seconds,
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
        "rollout_peak_gib": round(rollout_peak, 2),
        "learner_gpus": selected_gpus or None,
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

    p_det = sub.add_parser(
        "detect-learner-gpus",
        help="Detect learner GPU IDs (nodeX:Y) from Ray engine logs",
    )
    p_det.add_argument("--log", type=Path, required=True)
    p_det.add_argument("--node0-hosts", nargs="*", default=[])
    p_det.add_argument("--node1-hosts", nargs="*", default=[])
    p_det.add_argument("--ngpus-per-node", type=int, default=2)

    p_sync = sub.add_parser(
        "parse-sync-seconds",
        help="Parse measured weight-sync duration (seconds) from engine logs",
    )
    p_sync.add_argument("--log", type=Path, required=True)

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
    p_sum.add_argument(
        "--learner-gpus",
        default=None,
        help="Comma-separated learner GPU IDs (e.g. node1:0,node1:1)",
    )
    p_sum.add_argument("--vram-limit-gib", type=float, default=78.0)
    p_sum.add_argument("--max-sync-seconds", type=float, default=15.0)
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

    if args.cmd == "detect-learner-gpus":
        text = (
            args.log.read_text(encoding="utf-8", errors="replace")
            if args.log.is_file()
            else ""
        )
        gpus = detect_learner_gpus(
            text,
            node0_hosts=args.node0_hosts,
            node1_hosts=args.node1_hosts,
            ngpus_per_node=args.ngpus_per_node,
        )
        if gpus:
            print(",".join(gpus))
        return 0

    if args.cmd == "parse-sync-seconds":
        text = (
            args.log.read_text(encoding="utf-8", errors="replace")
            if args.log.is_file()
            else ""
        )
        sec = parse_sync_seconds(text)
        if sec is not None:
            print(sec)
        return 0

    extra = (
        json.loads(args.extra_json.read_text(encoding="utf-8"))
        if args.extra_json and args.extra_json.is_file()
        else None
    )
    learner_gpus = (
        [g.strip() for g in args.learner_gpus.split(",") if g.strip()]
        if args.learner_gpus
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
        learner_gpus=learner_gpus,
        extra=extra,
        vram_limit_gib=args.vram_limit_gib,
        max_sync_seconds=args.max_sync_seconds,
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
