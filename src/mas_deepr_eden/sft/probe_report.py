"""Thinking-probe dataset builder and Gate B / R1-Zero feasibility reporter.

Used by:
- ``jobs/sft/probe_8b_think.sh``   (W1: base Qwen3-8B thinking probe on 50 Qs)
- ``jobs/sft/probe_teacher_think.sh`` (W2: Qwen3-235B-Thinking-AWQ probe on 50 Qs)

Stdout prints structured JSON numbers only (never raw prompt or answer text).

CLI:
    python -m mas_deepr_eden.sft.probe_report slice \
        --frames runs/data/eval/frames.jsonl \
        --research-qa runs/data/eval/research_qa.jsonl \
        --n-frames 25 --n-research-qa 25 --out runs/probes/8b-think/prompts50.jsonl

    python -m mas_deepr_eden.sft.probe_report summarize \
        --run-dir runs/probes/8b-think --mode base_8b_think \
        --prompts runs/probes/8b-think/prompts50.jsonl \
        --context-json runs/probes/8b-think/context.json \
        --tokenizer Qwen/Qwen3-8B --elapsed-s 1800 \
        --out runs/probes/8b-think/probe_report.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

from mas_deepr_eden.sft.schema import PromptItem, SFTRecord
from mas_deepr_eden.thinking import split_thinking

logger = logging.getLogger(__name__)

ProbeMode = Literal["base_8b_think", "teacher_think"]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _quantiles(values: Sequence[int | float]) -> dict[str, float | int]:
    if not values:
        return {"n": 0, "mean": 0.0, "p50": 0, "p90": 0, "p99": 0, "max": 0}
    ordered = sorted(values)
    n = len(ordered)

    def _q(q: float) -> int | float:
        return ordered[min(n - 1, int(q * n))]

    return {
        "n": n,
        "mean": round(sum(ordered) / n, 2),
        "p50": _q(0.50),
        "p90": _q(0.90),
        "p99": _q(0.99),
        "max": ordered[-1],
    }


def build_probe_slice(
    *,
    frames_path: Path | None,
    research_qa_path: Path | None,
    fallback_prompts: Path | None = None,
    n_frames: int = 25,
    n_research_qa: int = 25,
    seed: int = 0,
    out_path: Path,
) -> dict[str, int]:
    """Create a deterministic mixed FRAMES + ResearchQA probe JSONL.

    If either source file is missing, falls back to sampling from
    ``fallback_prompts`` so the probe never blocks on missing eval splits.
    """
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    counts: dict[str, int] = defaultdict(int)

    def _sample(path: Path | None, k: int, label: str) -> None:
        if k <= 0 or path is None or not path.is_file():
            return
        rows = _read_jsonl(path)
        if len(rows) > k:
            rows = rng.sample(rows, k)
        for row in rows:
            qid = str(row.get("question_id") or "")
            if qid and qid in seen_ids:
                continue
            if qid:
                seen_ids.add(qid)
            selected.append(row)
            counts[label] += 1

    _sample(frames_path, n_frames, "frames")
    _sample(research_qa_path, n_research_qa, "research_qa")

    target_total = n_frames + n_research_qa
    if len(selected) < target_total and fallback_prompts and fallback_prompts.is_file():
        need = target_total - len(selected)
        pool = [
            row
            for row in _read_jsonl(fallback_prompts)
            if str(row.get("question_id") or "") not in seen_ids
        ]
        if len(pool) > need:
            pool = rng.sample(pool, need)
        for row in pool:
            qid = str(row.get("question_id") or "")
            if qid:
                seen_ids.add(qid)
            selected.append(row)
            counts[str(row.get("source") or "fallback")] += 1

    if not selected:
        raise FileNotFoundError(
            "No probe questions available from frames, research_qa, or fallback_prompts"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(out_path)
    return {"total": len(selected), **dict(sorted(counts.items()))}


def _load_records(run_dir: Path) -> list[SFTRecord]:
    files = sorted(run_dir.glob("records-*.jsonl"))
    records: list[SFTRecord] = []
    for path in files:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(SFTRecord.model_validate_json(line))
    return records


def _extract_reasoning(response: dict[str, Any]) -> str:
    rc = response.get("reasoning_content")
    if isinstance(rc, str) and rc.strip():
        return rc.strip()
    content = response.get("content")
    if isinstance(content, str) and "<think>" in content:
        thought, _ = split_thinking(content)
        if thought:
            return thought
    return ""


def _make_token_counter(tokenizer_name: str | None) -> Any:
    if tokenizer_name:
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(tokenizer_name)
            return lambda text: len(tok.encode(text, add_special_tokens=False))
        except Exception:
            pass
    # Fallback heuristic (~4 chars/token) when tokenizer isn't locally available.
    return lambda text: max(1, (len(text) + 3) // 4) if text else 0


def _score_short_records(
    records: Iterable[SFTRecord],
    prompts: dict[str, PromptItem],
) -> dict[str, Any]:
    """Score final synthesizer answers against gold answers where available."""
    from mas_deepr.evals.graders import best_f1, exact_match, extract_final_answer

    synth_by_q: dict[str, SFTRecord] = {}
    for rec in records:
        if rec.role == "synthesizer":
            synth_by_q[rec.question_id] = rec

    by_source: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"em": [], "f1": [], "has_final": []}
    )
    all_has_final: list[float] = []

    for qid, rec in synth_by_q.items():
        last_asst = next(
            (m.content or "" for m in reversed(rec.messages) if m.role == "assistant"),
            "",
        )
        extracted = extract_final_answer(last_asst)
        has_final = float(bool(extracted and "FINAL ANSWER:" in last_asst.upper()))
        all_has_final.append(has_final)
        item = prompts.get(qid)
        src = item.source if item else rec.source
        by_source[src]["has_final"].append(has_final)
        if item and item.answer:
            by_source[src]["em"].append(
                float(exact_match(extracted, item.answer, item.answer_aliases))
            )
            by_source[src]["f1"].append(
                float(best_f1(extracted, item.answer, item.answer_aliases))
            )

    out: dict[str, Any] = {
        "synthesizer_questions": len(synth_by_q),
        "final_answer_present_pct": round(
            100.0 * sum(all_has_final) / len(all_has_final), 2
        )
        if all_has_final
        else 0.0,
        "by_source": {},
    }
    for src, metrics in sorted(by_source.items()):
        entry: dict[str, Any] = {
            "n": len(metrics["has_final"]),
            "final_answer_present_pct": round(
                100.0 * sum(metrics["has_final"]) / len(metrics["has_final"]), 2
            ),
        }
        if metrics["em"]:
            entry["scored_n"] = len(metrics["em"])
            entry["em_pct"] = round(100.0 * sum(metrics["em"]) / len(metrics["em"]), 2)
            entry["f1_pct"] = round(100.0 * sum(metrics["f1"]) / len(metrics["f1"]), 2)
        out["by_source"][src] = entry
    return out


def summarize_think_probe(
    *,
    run_dir: Path,
    mode: ProbeMode,
    prompts_path: Path | None = None,
    context_json: Path | None = None,
    tokenizer_name: str | None = None,
    elapsed_s: float | None = None,
) -> dict[str, Any]:
    """Build Gate B / R1-Zero feasibility report from a completed probe dir."""
    from mas_deepr_eden.sft.assemble import identify_role

    count_tokens = _make_token_counter(tokenizer_name)
    prompts: dict[str, PromptItem] = {}
    if prompts_path and prompts_path.is_file():
        for row in _read_jsonl(prompts_path):
            if "kind" not in row:
                row = {
                    **row,
                    "kind": "short_form" if row.get("answer") else "long_form",
                }
            item = PromptItem.model_validate(row)
            prompts[item.question_id] = item

    done_rows = _read_jsonl(run_dir / "done.jsonl")
    failed_rows = _read_jsonl(run_dir / "failed.jsonl")
    records = _load_records(run_dir)
    exchanges = _read_jsonl(run_dir / "exchanges.jsonl")

    total_calls = 0
    invalid_calls = 0
    think_tokens_all: list[int] = []
    think_present_all = 0
    role_think_tokens: dict[str, list[int]] = defaultdict(list)
    role_requests: dict[str, int] = defaultdict(int)
    role_think_present: dict[str, int] = defaultdict(int)
    role_calls: dict[str, int] = defaultdict(int)
    role_invalid_calls: dict[str, int] = defaultdict(int)
    role_prompt_tokens: dict[str, list[int]] = defaultdict(list)
    role_completion_tokens: dict[str, list[int]] = defaultdict(list)
    browser_calls_by_q: dict[str, int] = defaultdict(int)

    for ex in exchanges:
        messages = ex.get("request_messages") or []
        offered = {str(t["function"].get("name")) for t in ex.get("tools") or []}
        system = (messages[0].get("content") or "") if messages else ""
        identified = identify_role(system, sorted(offered))
        role: str = identified[0] if identified else "unknown"
        role_requests[role] += 1
        role_prompt_tokens[role].append(int(ex.get("prompt_tokens") or 0))
        role_completion_tokens[role].append(int(ex.get("completion_tokens") or 0))

        resp = ex.get("response") or {}
        called = [
            str(c.get("function", {}).get("name") or "")
            for c in (resp.get("tool_calls") or [])
        ]
        bad = [name for name in called if name not in offered]
        total_calls += len(called)
        invalid_calls += len(bad)
        role_calls[role] += len(called)
        role_invalid_calls[role] += len(bad)

        qid = str(ex.get("question_id") or "")
        if role == "browser" and qid:
            browser_calls_by_q[qid] += len(called)

        thought = _extract_reasoning(resp)
        if thought:
            toks = count_tokens(thought)
            think_present_all += 1
            role_think_present[role] += 1
            think_tokens_all.append(toks)
            role_think_tokens[role].append(toks)

    # Include 0-call questions in browser_calls_per_question denominator.
    done_qids = {
        str(r.get("question_id") or "") for r in done_rows if r.get("question_id")
    } or {r.question_id for r in records}
    browser_calls_per_q = [browser_calls_by_q.get(qid, 0) for qid in sorted(done_qids)]

    subq_per_q: dict[str, int] = defaultdict(int)
    for rec in records:
        if rec.role == "browser":
            subq_per_q[rec.question_id] += 1
    browsers_per_q = [subq_per_q.get(qid, 0) for qid in sorted(done_qids)]

    valid_tool_call_pct = (
        round(100.0 * (total_calls - invalid_calls) / total_calls, 2)
        if total_calls
        else 100.0
    )
    think_presence_pct = (
        round(100.0 * think_present_all / len(exchanges), 2) if exchanges else 0.0
    )

    per_role: dict[str, Any] = {}
    for role in sorted(role_requests):
        n_req = role_requests[role]
        rcalls = role_calls[role]
        rbad = role_invalid_calls[role]
        per_role[role] = {
            "requests": n_req,
            "think_present_pct": round(100.0 * role_think_present[role] / n_req, 2),
            "think_tokens": _quantiles(role_think_tokens[role]),
            "prompt_tokens": _quantiles(role_prompt_tokens[role]),
            "completion_tokens": _quantiles(role_completion_tokens[role]),
            "tool_calls": rcalls,
            "valid_tool_call_pct": round(100.0 * (rcalls - rbad) / rcalls, 2)
            if rcalls
            else 100.0,
        }

    # Optional context_report.json metrics.
    ctx_summary: dict[str, Any] = {}
    if context_json and context_json.is_file():
        ctx = json.loads(context_json.read_text(encoding="utf-8"))
        runs = ctx.get("runs") or {}
        run_entry: dict[str, Any] = next(iter(runs.values()), {}) if runs else {}
        all_row = (run_entry.get("sft_rows") or {}).get("all|all") or {}
        browser_row = (run_entry.get("sft_rows") or {}).get("browser|all") or {}
        ctx_summary = {
            "all_rows": all_row,
            "browser_rows": browser_row,
            "recommendation": run_entry.get("recommendation") or {},
            "components": run_entry.get("components") or {},
        }

    # Optional filter stats (teacher probe with FILTER=1).
    filter_stats: dict[str, Any] = {}
    filter_path = run_dir / "filtered.stats.json"
    if filter_path.is_file():
        filter_stats = json.loads(filter_path.read_text(encoding="utf-8"))

    # Throughput.
    n_done = len(done_rows) or len(done_qids)
    q_per_hour = (
        round(3600.0 * n_done / elapsed_s, 1)
        if elapsed_s and elapsed_s > 0 and n_done > 0
        else None
    )

    short_scores = _score_short_records(records, prompts)

    # Gate verdict.
    all_lost = (ctx_summary.get("all_rows") or {}).get("lost_pct") or {}
    over_16k = float(all_lost.get("16384", 0.0))
    over_20k = float(all_lost.get("20480", 0.0))
    over_24k = float(all_lost.get("24576", 0.0))

    blockers: list[str] = []
    if valid_tool_call_pct < 95.0:
        blockers.append(f"valid_tool_call_pct={valid_tool_call_pct}<95")
    if think_presence_pct < 80.0:
        blockers.append(f"think_presence_pct={think_presence_pct}<80")
    if mode == "base_8b_think":
        if short_scores["final_answer_present_pct"] < 80.0:
            blockers.append(
                f"final_answer_present_pct={short_scores['final_answer_present_pct']}<80"
            )
        if over_24k > 10.0:
            blockers.append(f"rows_over_24k_pct={over_24k}>10")
        verdict = {
            "r1_zero_feasible": len(blockers) == 0,
            "blockers": blockers,
            "recommended_cutoff_len": (
                16384 if over_16k <= 2.0 else 20480 if over_20k <= 2.0 else 24576
            ),
        }
    else:
        if q_per_hour is not None and q_per_hour < 150.0:
            blockers.append(f"q_per_hour={q_per_hour}<150")
        if over_24k > 15.0:
            blockers.append(f"rows_over_24k_pct={over_24k}>15")
        verdict = {
            "regen_5k_recommended": len(blockers) == 0,
            "blockers": blockers,
            "recommended_cutoff_len": (
                16384 if over_16k <= 2.0 else 20480 if over_20k <= 2.0 else 24576
            ),
        }

    return {
        "mode": mode,
        "run_dir": str(run_dir),
        "questions_done": n_done,
        "questions_failed": len(failed_rows),
        "records": len(records),
        "exchanges": len(exchanges),
        "elapsed_s": round(elapsed_s, 1) if elapsed_s is not None else None,
        "q_per_hour": q_per_hour,
        "total_tool_calls": total_calls,
        "invalid_tool_calls": invalid_calls,
        "valid_tool_call_pct": valid_tool_call_pct,
        "think_presence_pct": think_presence_pct,
        "think_tokens": _quantiles(think_tokens_all),
        "browser_calls_per_q": _quantiles(browser_calls_per_q),
        "browsers_per_q": _quantiles(browsers_per_q),
        "per_role": per_role,
        "short_scores": short_scores,
        "context": ctx_summary,
        "filter_stats": filter_stats,
        "verdict": verdict,
    }


def _flatten_metrics(data: dict[str, Any], prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten_metrics(value, f"{name}/"))
        elif isinstance(value, int | float):  # bool included
            out[name] = float(value)
    return out


def push_probe_to_wandb(
    report: dict[str, Any],
    *,
    project: str,
    name: str,
    traces_html: Path | None = None,
) -> bool:
    """Best-effort W&B upload of probe metrics + optional offline traces HTML."""
    if not os.environ.get("WANDB_API_KEY") or os.environ.get("OBS_WANDB") == "0":
        return False
    try:
        import wandb

        job = os.environ.get("SLURM_JOB_ID")
        run = wandb.init(
            project=project,
            name=name,
            group=job,
            job_type="probe",
            config={
                "mode": report.get("mode"),
                "run_dir": report.get("run_dir"),
                "slurm_job_id": job,
                "code_sha": os.environ.get("CODE_SHA"),
                "verdict": report.get("verdict"),
            },
            reinit=True,
        )
        run.summary.update(_flatten_metrics(report))
        if traces_html and traces_html.is_file():
            run.log(
                {"traces_html": wandb.Html(traces_html.read_text(encoding="utf-8"))}
            )
        run.finish()
        return True
    except Exception as exc:
        logger.warning("probe W&B upload failed (%s); continuing", exc)
        return False


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_slice = sub.add_parser("slice", help="Build a deterministic mixed probe JSONL")
    p_slice.add_argument("--frames", type=Path, default=None)
    p_slice.add_argument("--research-qa", type=Path, default=None)
    p_slice.add_argument("--fallback", type=Path, default=None)
    p_slice.add_argument("--n-frames", type=int, default=25)
    p_slice.add_argument("--n-research-qa", type=int, default=25)
    p_slice.add_argument("--seed", type=int, default=0)
    p_slice.add_argument("--out", type=Path, required=True)

    p_sum = sub.add_parser("summarize", help="Summarize a completed thinking probe")
    p_sum.add_argument("--run-dir", type=Path, required=True)
    p_sum.add_argument(
        "--mode", choices=["base_8b_think", "teacher_think"], required=True
    )
    p_sum.add_argument("--prompts", type=Path, default=None)
    p_sum.add_argument("--context-json", type=Path, default=None)
    p_sum.add_argument("--tokenizer", default=None)
    p_sum.add_argument("--elapsed-s", type=float, default=None)
    p_sum.add_argument("--out", type=Path, default=None)
    p_sum.add_argument("--wandb-project", default=None)
    p_sum.add_argument("--wandb-name", default=None)
    p_sum.add_argument("--traces-html", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "slice":
        counts = build_probe_slice(
            frames_path=args.frames,
            research_qa_path=args.research_qa,
            fallback_prompts=args.fallback,
            n_frames=args.n_frames,
            n_research_qa=args.n_research_qa,
            seed=args.seed,
            out_path=args.out,
        )
        print(json.dumps(counts))
        return 0

    report = summarize_think_probe(
        run_dir=args.run_dir,
        mode=args.mode,
        prompts_path=args.prompts,
        context_json=args.context_json,
        tokenizer_name=args.tokenizer,
        elapsed_s=args.elapsed_s,
    )
    text = json.dumps(report, indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    if args.wandb_project:
        push_probe_to_wandb(
            report,
            project=args.wandb_project,
            name=args.wandb_name or f"{args.mode}-report",
            traces_html=args.traces_html,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
