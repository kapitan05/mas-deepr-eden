"""Learner-only memory + speed probe of the production GRPO learner (full weights).

Builds TRL's AsyncGRPOTrainer exactly as ``trl_train.main`` does (same
``RunnerConfig`` from ``GRPO_*`` env, same AsyncGRPOConfig kwargs, same FSDP2
parallelism, launched by the same accelerate arguments), but runs it with no
vLLM server and no rollouts: synthetic RolloutSamples (random token ids, the
profile's top_k candidate sets, PPO-clip inputs) go straight into the trainer's
rollout queue. Forward, backward, optimizer step, the per-parameter gather a
weight sync does, and checkpoint save/resume are TRL's own code.

  --phase fresh   steps 1..max_steps. The first --worst-steps optimizer steps
                  fill every micro-batch row with ONE sample of token_budget
                  tokens (activation worst case); later samples mix role-like
                  lengths. Saves at save_steps (production checkpoint path).
  --phase resume  from the newest checkpoint in out_dir: weight + optimizer
                  fingerprints (sums of every rank's shard) must equal the
                  ones taken right after that checkpoint was saved.

Rows (one JSON per event, per rank) -> <out>/probe.rank<R>.jsonl:
  step  wall s, torch peak allocated/reserved GiB, process RSS + job cgroup
        anonymous memory peaks (host), samples/tokens of the step
  sync  gather time of every parameter (the weight-sync cost without NCCL to vLLM)
  save  checkpoint fingerprint; resume_check: match or not
Exit: 0 ok, 2 fingerprint mismatch after resume, 3 CUDA OOM.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from datasets import Dataset
from transformers import TrainerCallback
from trl import AsyncGRPOConfig
from trl.trainer.async_grpo_trainer import _TrainBeginCallback

from mas_deepr_eden.grpo.mem_probe_data import Feeder
from mas_deepr_eden.grpo.runner_core import (
    MasReward,
    RunnerConfig,
    async_grpo_kwargs,
    load_rows,
    resumable_checkpoints,
    write_json_atomic,
)
from mas_deepr_eden.grpo.trl_train import JsonlLogCallback, MasGRPOTrainer, _parallelism
from mas_deepr_eden.profiles import load_profile

EXIT_MISMATCH = 2
EXIT_OOM = 3
GIB = 2**30

# -- host memory ------------------------------------------------------------------


def _cgroup_dir() -> Path | None:
    """The Slurm job's cgroup (v2): the highest ancestor of this process with a
    finite memory.max (Eden: slurmstepd.scope/<job>/, 200 GiB for a W2 job)."""
    try:
        rel = (
            Path("/proc/self/cgroup")
            .read_text()
            .strip()
            .splitlines()[-1]
            .split("::", 1)[1]
        )
    except (OSError, IndexError):
        return None
    d, best = Path("/sys/fs/cgroup" + rel), None
    while d != Path("/sys/fs/cgroup") and d != d.parent:
        try:
            if (d / "memory.max").read_text().strip() != "max":
                best = d
        except OSError:
            pass
        d = d.parent
    return best


def _read_int(p: Path) -> int | None:
    try:
        return int(p.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _cg_anon(cg: Path) -> int:
    """Non-reclaimable (anonymous) memory of the cgroup: page cache from
    reading weights/checkpoints also counts in memory.current, but is reclaimed
    before the limit kills anything."""
    try:
        for line in (cg / "memory.stat").read_text().splitlines():
            if line.startswith("anon "):
                return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return 0


def _rss() -> int:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _oom_kills(cg: Path | None) -> int | None:
    if cg is None:
        return None
    try:
        for line in (cg / "memory.events").read_text().splitlines():
            k, v = line.split()
            if k == "oom_kill":
                return int(v)
    except (OSError, ValueError):
        return None
    return None


class HostMonitor(threading.Thread):
    """Samples process RSS and the job cgroup's anonymous memory every 0.5 s
    (peaks since the last take())."""

    def __init__(self) -> None:
        super().__init__(daemon=True, name="probe-host-monitor")
        self.cg = _cgroup_dir()
        self.lock = threading.Lock()
        self.rss_peak = 0
        self.cg_peak = 0
        self.halt = threading.Event()

    def run(self) -> None:
        while not self.halt.wait(0.5):
            rss = _rss()
            cg = _cg_anon(self.cg) if self.cg else 0
            with self.lock:
                self.rss_peak = max(self.rss_peak, rss)
                self.cg_peak = max(self.cg_peak, cg)

    def take(self) -> dict[str, float | None]:
        with self.lock:
            out = {
                "rss_peak_gib": round(self.rss_peak / GIB, 2),
                "job_anon_peak_gib": round(self.cg_peak / GIB, 2) if self.cg else None,
            }
            self.rss_peak = _rss()
            self.cg_peak = _cg_anon(self.cg) if self.cg else 0
        return out


# -- fingerprints (checkpoint/resume check) ----------------------------------------


def _local(t: torch.Tensor) -> torch.Tensor:
    to_local = getattr(t, "to_local", None)
    return to_local() if callable(to_local) else t


def fingerprint(trainer: Any) -> dict[str, float]:
    """Sums of every rank's shard of a few weights and their optimizer state.
    Collective: call on all ranks at the same point."""
    model = trainer.model
    named = sorted((n, p) for n, p in model.named_parameters())
    names = {named[0][0], named[len(named) // 2][0], named[-1][0]}
    names |= {
        n for n, _ in named if "embed_tokens" in n or n.endswith("lm_head.weight")
    }
    opt = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    vals: list[tuple[str, torch.Tensor]] = []
    for n, p in named:
        if n not in names:
            continue
        vals.append((f"w:{n}", _local(p.detach()).double().sum()))
        st = opt.state.get(p, {}) if opt is not None else {}
        for k in sorted(st):
            v = st[k]
            if isinstance(v, torch.Tensor) and v.numel() > 1:
                vals.append((f"o:{n}:{k}", _local(v).double().sum()))
    dev = torch.device("cuda", torch.cuda.current_device())
    flat = (
        torch.stack([v.to(dev) for _, v in vals])
        if vals
        else torch.zeros(0, device=dev)
    )
    if dist.is_initialized() and flat.numel():
        dist.all_reduce(flat)
    return {k: float(x) for (k, _), x in zip(vals, flat.tolist(), strict=True)}


def fp_match(a: dict[str, float], b: dict[str, float]) -> tuple[bool, list[str]]:
    bad = [
        k
        for k in sorted(set(a) | set(b))
        if k not in a
        or k not in b
        or not math.isclose(a[k], b[k], rel_tol=1e-9, abs_tol=1e-6)
    ]
    return (not bad and bool(a)), bad


# -- trainer + callbacks ------------------------------------------------------------


class ProbeTrainer(MasGRPOTrainer):
    """MasGRPOTrainer with no vLLM: no cold sync, no rollout process; the
    weight sync only gathers every parameter (timed); queue fed in-process."""

    def __init__(
        self, *a: Any, probe_rows: list[dict[str, Any]], max_q: int, **kw: Any
    ) -> None:
        super().__init__(*a, **kw)
        self.remove_callback(_TrainBeginCallback)
        self.probe_rows = probe_rows
        if self.accelerator.is_main_process:
            self.rollout_queue: queue.Queue[Any] = queue.Queue(maxsize=max_q * 2)
            self.rollout_worker.check_health = lambda *_a, **_k: None
            self.weight_transfer = None

    def _sync_weight(self) -> None:
        acc = self.accelerator
        t0 = time.time()
        if acc.is_main_process:
            self.model_version += 1
        torch.cuda.reset_peak_memory_stats()
        acc.wait_for_everyone()
        t1 = time.time()
        n = 0
        for _name, full in self._streaming_iter():
            n += full.numel()
            if full.dtype != torch.bfloat16:
                full.to(torch.bfloat16)  # the transfer client's compute_dtype cast
        torch.cuda.synchronize()
        t2 = time.time()
        acc.wait_for_everyone()
        self._metrics["train"]["perf/weight_sync_s"].append(time.time() - t0)
        self.probe_rows.append(
            {
                "event": "sync",
                "step": int(self.state.global_step),
                "gather_s": round(t2 - t1, 2),
                "total_s": round(time.time() - t0, 2),
                "numel": n,
                "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / GIB, 2),
            }
        )


class ProbeLog(TrainerCallback):
    def __init__(
        self, ref: list[Any], out: Path, rank: int, phase: str, mon: HostMonitor
    ) -> None:
        self.ref, self.rank, self.phase, self.mon = ref, rank, phase, mon
        self.path = out / f"probe.rank{rank}.jsonl"
        self.rows: list[dict[str, Any]] = []
        self.first = True
        self.t_step = 0.0
        self.t_end = 0.0
        self.resume_fp: dict[str, float] | None = None
        self.save_fp: dict[str, dict[str, float]] = {}
        self.last_log: dict[str, Any] = {}

    def flush(self) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            for r in self.rows:
                fh.write(
                    json.dumps({"rank": self.rank, "phase": self.phase, **r}) + "\n"
                )
        self.rows.clear()

    def on_step_begin(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        if self.first:
            self.first = False
            fp = fingerprint(self.ref[0])
            self.resume_fp = fp
            self.rows.append(
                {
                    "event": "first_step",
                    "global_step": int(state.global_step),
                    "fp": fp,
                    "t": round(time.time(), 1),
                }
            )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.mon.take()
        self.t_step = time.time()

    def on_step_end(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        torch.cuda.synchronize()
        self.t_end = time.time()
        self.rows.append(
            {
                "event": "step",
                "step": int(state.global_step),
                "step_s": round(self.t_end - self.t_step, 2),
                "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / GIB, 2),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GIB, 2),
                **self.mon.take(),
            }
        )
        self.flush()

    def on_log(
        self, args: Any, state: Any, control: Any, logs: Any = None, **_: Any
    ) -> None:
        if logs and self.rank == 0:
            keep = {
                k: v
                for k, v in logs.items()
                if isinstance(v, (int, float))
                and (
                    k.startswith(("perf/", "batch/", "sample/"))
                    or k in ("loss", "grad_norm")
                )
            }
            self.rows.append({"event": "log", "step": int(state.global_step), **keep})

    def on_save(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        save_s = time.time() - self.t_end
        fp = fingerprint(self.ref[0])
        self.save_fp[str(state.global_step)] = fp
        self.rows.append(
            {
                "event": "save",
                "step": int(state.global_step),
                "save_s": round(save_s, 1),
                "fp": fp,
                **self.mon.take(),
            }
        )
        self.flush()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("fresh", "resume"), required=True)
    ap.add_argument("--worst-steps", type=int, default=2)
    ap.add_argument("--max-q", type=int, default=16)
    a = ap.parse_args()

    cfg = RunnerConfig.from_env()
    profile = load_profile(cfg.profile)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get("RANK", "0"))
    if cfg.token_budget is None:
        raise SystemExit("set GRPO_TOKEN_BUDGET (the probe never asks a vLLM server)")
    if cfg.memory_mode == "lora":
        raise SystemExit("the probe measures full-weight modes")

    kwargs = async_grpo_kwargs(
        cfg, profile, {f.name for f in dataclasses.fields(AsyncGRPOConfig)}
    )
    parallel = _parallelism(cfg)
    if parallel is not None:
        kwargs["parallelism_config"] = parallel
    args = AsyncGRPOConfig(**kwargs)
    reward = MasReward(
        stage=cfg.stage,
        state_dir=cfg.out_dir,
        cut_policy=cfg.cut_policy,
        judge_model=cfg.judge_model,
        judge_base_url=cfg.judge_base_url,
        judge_api_key_env=cfg.judge_api_key_env,
    )
    mon = HostMonitor()
    mon.start()
    ref: list[Any] = []
    log_cb = ProbeLog(ref, cfg.out_dir, rank, a.phase, mon)
    rows = load_rows(cfg.prompts, limit=cfg.prompt_limit)
    t_load = time.time()
    trainer = ProbeTrainer(
        model=cfg.model,
        reward_funcs=[reward],
        args=args,
        train_dataset=Dataset.from_list(rows),
        callbacks=[log_cb, JsonlLogCallback(cfg.out_dir, cfg.max_steps)],
        probe_rows=log_cb.rows,
        max_q=a.max_q,
    )
    ref.append(trainer)
    load_s = time.time() - t_load
    n_proc = trainer.accelerator.num_processes
    s = cfg.sampling(profile)
    worst = a.worst_steps * cfg.gradient_accumulation_steps * n_proc
    resume = None
    if a.phase == "resume":
        ck = resumable_checkpoints(cfg.out_dir)
        if not ck:
            raise SystemExit(f"no checkpoint in {cfg.out_dir}")
        resume = str(ck[0])
    head = {
        "event": "start",
        "mode": cfg.memory_mode,
        "token_budget": cfg.token_budget,
        "dtype": cfg.model_dtype(),
        "n_proc": n_proc,
        "grad_accum": cfg.gradient_accumulation_steps,
        "max_steps": cfg.max_steps,
        "save_steps": cfg.save_steps,
        "top_k": s["top_k"],
        "worst_samples": worst,
        "resume": resume,
        "load_s": round(load_s, 1),
        "job_mem_max_gib": round((_read_int(mon.cg / "memory.max") or 0) / GIB, 1)
        if mon.cg
        else None,
        "gpu": torch.cuda.get_device_name(),
        "after_load_alloc_gib": round(torch.cuda.memory_allocated() / GIB, 2),
        **mon.take(),
    }
    log_cb.rows.append(head)
    log_cb.flush()
    feeder = None
    if trainer.accelerator.is_main_process:
        vocab = int(trainer.model.config.vocab_size)
        feeder = Feeder(
            trainer,
            trainer.rollout_queue,
            budget=int(cfg.token_budget),
            worst_samples=worst,
            vocab=vocab,
            top_k=int(s["top_k"] or 0),
            max_q=a.max_q,
            seed=cfg.seed + (1 if resume else 0),
        )
        feeder.start()
    t0 = time.time()
    try:
        trainer.train(resume_from_checkpoint=resume)
    except torch.OutOfMemoryError as exc:
        log_cb.rows.append(
            {
                "event": "oom",
                "step": int(trainer.state.global_step),
                "msg": str(exc)[:600],
                "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / GIB, 2),
            }
        )
        log_cb.flush()
        os._exit(EXIT_OOM)
    finally:
        if feeder is not None:
            feeder.halt.set()
    rc = 0
    end: dict[str, Any] = {
        "event": "end",
        "train_s": round(time.time() - t0, 1),
        "global_step": int(trainer.state.global_step),
        "oom_kills": _oom_kills(mon.cg),
    }
    marker = cfg.out_dir / "probe_save_fp.json"
    if a.phase == "fresh" and log_cb.save_fp and rank == 0:
        write_json_atomic(marker, log_cb.save_fp)
    if a.phase == "resume":
        saved = json.loads(marker.read_text()) if marker.exists() else {}
        step = Path(str(resume)).name.split("-")[-1]
        ok, bad = fp_match(saved.get(step, {}), log_cb.resume_fp or {})
        end.update(
            {
                "resume_check": "match" if ok else "MISMATCH",
                "resume_from": step,
                "mismatch_keys": bad[:10],
            }
        )
        rc = 0 if ok else EXIT_MISMATCH
    log_cb.rows.append(end)
    log_cb.flush()
    mon.halt.set()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
