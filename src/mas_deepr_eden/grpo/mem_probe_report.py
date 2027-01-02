"""Summarize jobs/grpo/mem_probe.sh results: one TSV row per case and phase.

    python -m mas_deepr_eden.grpo.mem_probe_report runs/grpo/mem-probe > RESULTS.tsv

Reads <root>/<case>/{probe.rank*.jsonl, rc.txt, fresh.log, resume.log,
gpu.csv, ckpt_du.txt}. No torch/TRL import (runs anywhere).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from statistics import mean
from typing import Any

COLUMNS = (
    "case",
    "phase",
    "status",
    "load_s",
    "after_load_gib",
    "peak_alloc_gib",
    "peak_reserved_gib",
    "nvsmi_max_gib",
    "worst_step_s",
    "mixed_step_s",
    "gather_s",
    "save_s",
    "ckpt_size",
    "rss_peak_gib",
    "job_anon_peak_gib",
    "job_mem_max_gib",
    "steps_done",
    "resume_check",
    "note",
)
OOM_RE = re.compile(r"OutOfMemoryError|CUDA out of memory")
KILL_RE = re.compile(r"Signals?\.SIGKILL|exitcode\s*:\s*-9|\bKilled\b")


def _rows(case_dir: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for f in sorted(case_dir.glob("probe.rank*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _rc(case_dir: Path) -> dict[str, str]:
    p = case_dir / "rc.txt"
    if not p.exists():
        return {}
    return dict(kv.split("=", 1) for kv in p.read_text().split() if "=" in kv)


def _fmt(x: float | None, nd: int = 1) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def _max(vals: list[Any]) -> float | None:
    v = [float(x) for x in vals if isinstance(x, (int, float))]
    return max(v) if v else None


def _mean(vals: list[Any]) -> float | None:
    v = [float(x) for x in vals if isinstance(x, (int, float))]
    return mean(v) if v else None


def _nvsmi_max(case_dir: Path) -> str:
    """Peak memory.used per GPU over the case (both phases), GiB."""
    p = case_dir / "gpu.csv"
    peaks: dict[str, float] = {}
    if p.exists():
        for line in p.read_text().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 3:
                continue
            m = re.match(r"(\d+)", parts[2])
            if m:
                peaks[parts[1]] = max(peaks.get(parts[1], 0.0), int(m.group(1)) / 1024)
    return "/".join(f"{peaks[k]:.1f}" for k in sorted(peaks)) or "-"


def _status(
    phase_rows: list[dict[str, Any]], rc: str | None, log: Path
) -> tuple[str, str]:
    text = log.read_text(errors="replace") if log.exists() else ""
    oom = [r for r in phase_rows if r.get("event") == "oom"]
    if oom:
        return "OOM", str(oom[0].get("msg", ""))[:120].replace("\t", " ")
    if rc in (None, "-"):
        return "not_run", ""
    if rc == "0":
        return "ok", ""
    if rc == "2":
        return "MISMATCH", ""
    if OOM_RE.search(text):
        return "OOM", "CUDA OOM (log)"
    if rc == "124":
        return "timeout", ""
    if KILL_RE.search(text) or rc in ("137", "-9"):
        return "killed", "SIGKILL: host memory (job cgroup) likely"
    err = [ln for ln in text.splitlines() if "Error" in ln or "error:" in ln]
    return f"fail(rc={rc})", (err[-1][:160] if err else "").replace("\t", " ")


def case_rows(case_dir: Path) -> list[dict[str, str]]:
    rows = _rows(case_dir)
    rcs = _rc(case_dir)
    du = case_dir / "ckpt_du.txt"
    ckpt = du.read_text().split()[0] if du.exists() and du.read_text().strip() else "-"
    out = []
    for phase in ("fresh", "resume"):
        pr = [r for r in rows if r.get("phase") == phase]
        rc = rcs.get(f"{phase}_rc")
        if not pr and rc in (None, "-"):
            continue
        start = [r for r in pr if r.get("event") == "start"]
        steps = [r for r in pr if r.get("event") == "step"]
        worst_n = 2 if phase == "fresh" else 1
        first_step = min((int(r["step"]) for r in steps), default=1)
        worst = [r["step_s"] for r in steps if int(r["step"]) < first_step + worst_n]
        mixed = [r["step_s"] for r in steps if int(r["step"]) >= first_step + worst_n]
        saves = [r for r in pr if r.get("event") == "save"]
        end = [r for r in pr if r.get("event") == "end"]
        status, note = _status(pr, rc, case_dir / f"{phase}.log")
        out.append(
            {
                "case": case_dir.name,
                "phase": phase,
                "status": status,
                "load_s": _fmt(_max([r.get("load_s") for r in start]), 0),
                "after_load_gib": _fmt(
                    _max([r.get("after_load_alloc_gib") for r in start])
                ),
                "peak_alloc_gib": _fmt(_max([r.get("peak_alloc_gib") for r in steps])),
                "peak_reserved_gib": _fmt(
                    _max([r.get("peak_reserved_gib") for r in steps])
                ),
                "nvsmi_max_gib": _nvsmi_max(case_dir) if phase == "fresh" else "",
                "worst_step_s": _fmt(_mean(worst)),
                "mixed_step_s": _fmt(_mean(mixed)),
                "gather_s": _fmt(
                    _mean([r.get("gather_s") for r in pr if r.get("event") == "sync"])
                ),
                "save_s": _fmt(_max([r.get("save_s") for r in saves]), 0),
                "ckpt_size": ckpt if phase == "fresh" else "",
                "rss_peak_gib": _fmt(
                    _max([r.get("rss_peak_gib") for r in steps + saves])
                ),
                "job_anon_peak_gib": _fmt(
                    _max([r.get("job_anon_peak_gib") for r in steps + saves])
                ),
                "job_mem_max_gib": _fmt(
                    _max([r.get("job_mem_max_gib") for r in start]), 0
                ),
                "steps_done": str(len({r["step"] for r in steps})),
                "resume_check": next(
                    (str(r.get("resume_check")) for r in end if "resume_check" in r),
                    "-",
                ),
                "note": note,
            }
        )
    return out


def main(argv: list[str]) -> int:
    root = Path(argv[1])
    print("\t".join(COLUMNS))
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        for r in case_rows(d):
            print("\t".join(r[c] for c in COLUMNS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
