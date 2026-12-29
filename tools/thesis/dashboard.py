# /// script
# requires-python = ">=3.12"
# dependencies = ["wandb>=0.19", "wandb-workspaces>=0.5", "pillow>=10"]
# ///
"""W&B thesis dashboard from thesis_data.json + the rendered figures.

    uv run tools/thesis/dashboard.py runs/thesis/thesis_data.json docs/thesis/figures

Writes only to W&B, never to a training or eval run:
  1. run ``thesis-data`` (job_type thesis, resumed on every refresh): the
     figures as images and the thesis tables.
  2. report "MAS-DeepR SFT: thesis dashboard": live panels over the SFT run
     and its eval run (curves fill in while training runs) + the figures and
     tables of (1). Created once; its URL is kept in runs/thesis/report.json
     and later refreshes rewrite the same report.
Own environment (PEP 723 inline deps): nothing in the project lock or on Eden
changes. Credentials: the usual W&B login (~/.netrc or WANDB_API_KEY).
"""

import json
import os
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import wandb_workspaces.reports.v2 as wr

import wandb

Row = dict[str, Any]
PROJECT = os.environ.get("WANDB_PROJECT", "mas-deepr-eden")
STATE = Path("runs/thesis/report.json")
FIGURES = [
    ("data_filter_by_source", "Filter verdict per question, by source"),
    ("data_record_rejects", "Record-level rejects"),
    ("data_tokens_by_role", "Training-row length by role"),
    ("train_loss", "Training and validation loss"),
    ("eval_by_checkpoint", "Tracking eval per checkpoint (subsets)"),
    ("eval_usage", "Tool calls and generated tokens per question (subsets)"),
    ("eval_tool_mix", "Tool mix per eval set (subsets)"),
    ("grpo_reward", "GRPO: mean reward by step"),
    ("grpo_rubrics", "GRPO stage 2: fixed and new rubrics"),
    ("grpo_health", "GRPO: learning signal, lost answers, model calls"),
    ("grpo_eval", "GRPO: tracking eval per checkpoint (subsets)"),
]
SETS = ("indomain", "frames", "research_qa")


def _table(rows: Sequence[Row]) -> wandb.Table | None:
    if not rows:
        return None
    cols = list(dict.fromkeys(k for r in rows for k in r))
    table = wandb.Table(columns=list[str | int](cols))
    for r in rows:
        table.add_data(*(r.get(c) for c in cols))
    return table


def tables(d: Row) -> dict[str, list[Row]]:
    data = d.get("data", {})
    out: dict[str, list[Row]] = {
        "tables/by_source": list(data.get("by_source", [])),
        "tables/reasons": [
            {"reason": k, "trajectories": v} for k, v in data.get("reasons", {}).items()
        ],
        "tables/record_rejects": [
            {"reason": r, **c} for r, c in data.get("record_rejects", {}).items()
        ],
        "tables/contamination": [
            {"eval_set": k, **v} for k, v in data.get("contamination", {}).items()
        ],
        "tables/funnel": [
            {"what": k, "input": v[0], "kept": v[1]}
            for k, v in data.get("funnel", {}).items()
        ],
    }
    ts = data.get("training_set") or {}
    out["tables/training_set_roles"] = (
        [
            {
                "role": role,
                "rows": (ts.get("by_role") or {}).get(role),
                **{
                    f"tokens_{q}": (ts.get("tokens_by_role") or {}).get(role, {}).get(q)
                    for q in ("mean", "p50", "p90", "p99", "max")
                },
            }
            for role in ("manager", "browser", "synthesizer")
        ]
        if ts
        else []
    )
    ev = d.get("evals", [])
    out["tables/checkpoints"] = [
        {
            k: e.get(k)
            for k in (
                "step",
                "label",
                "graded",
                "frames_acc",
                "rqa_score",
                "rqa_cited",
                "indomain_short_acc",
                "indomain_long",
                "overall",
            )
        }
        for e in ev
    ]
    out["tables/usage"] = [
        {
            "step": e["step"],
            "label": e["label"],
            "set": s,
            **{
                m: e.get(f"{s}/{m}")
                for m in (
                    "tool_calls_per_q",
                    "llm_calls_per_q",
                    "completion_tokens_per_q",
                    "prompt_tokens_per_q",
                    "structure_ok",
                    "transport_failed",
                )
            },
        }
        for e in ev
        for s in SETS
    ]
    out["tables/tool_mix"] = [
        {"step": e["step"], "label": e["label"], "set": s, "tool": t, "calls": n}
        for e in ev
        for s, mix in (e.get("tool_mix") or {}).items()
        for t, n in mix.items()
    ]
    return {k: v for k, v in out.items() if v}


def log_thesis_run(d: Row, fig_dir: Path) -> list[str]:
    run = wandb.init(
        project=PROJECT,
        id="thesis-data",
        name="thesis-data",
        job_type="thesis",
        resume="allow",
    )
    payload: dict[str, Any] = {}
    images = []
    for name, caption in FIGURES:
        png = fig_dir / f"{name}.png"
        if png.is_file():
            payload[f"figures/{name}"] = wandb.Image(str(png), caption=caption)
            images.append(f"figures/{name}")
    table_keys = []
    for key, rows in tables(d).items():
        t = _table(rows)
        if t is not None:
            payload[key] = t
            table_keys.append(key)
    run.log(payload)
    run.summary["generated_at"] = d.get("generated_at")
    run.finish()
    return images + table_keys


def _p(text: str) -> wr.P:
    return wr.P(text=text)


def key_numbers(d: Row) -> list[str]:
    data = d.get("data", {})
    lines = []
    f = data.get("funnel", {})
    if f.get("questions"):
        qi, qk = f["questions"]
        ri, rk = f.get("records", [None, None])
        lines.append(
            f"Filter: {qk:,} of {qi:,} questions kept ({qk / qi:.1%}); "
            f"{rk:,} of {ri:,} records."
        )
    ts = data.get("training_set") or {}
    if ts.get("rows"):
        lines.append(
            f"Training set: {ts['rows']:,} rows from "
            f"{ts.get('questions', 0):,} questions, "
            f"{ts.get('tokens_total', 0) / 1e6:.1f}M tokens per epoch."
        )
    c = data.get("contamination") or {}
    if c:
        worst = sum(v["exact"] + v["near_ge_0.75"] for v in c.values())
        lines.append(
            f"Contamination: {worst} exact or >=0.75 near-duplicates across "
            f"{', '.join(c)}."
        )
    plan = d.get("training", {}).get("plan", {})
    if plan:
        lines.append(
            f"Plan: {plan.get('PLAN_TOTAL_STEPS')} steps "
            f"({plan.get('PLAN_STEPS_PER_EPOCH')}/epoch, "
            f"batch {plan.get('PLAN_GLOBAL_BATCH')} rows, "
            f"{plan.get('PLAN_EPOCHS')} epochs)."
        )
    return lines


def build_report(d: Row, entity: str, logged: list[str]) -> str:
    run = d.get("run", "qwen3-4b")
    sft = wr.Runset(
        entity=entity,
        project=PROJECT,
        name="SFT run + its eval run",
        query=f"sft-{run}",
    )
    thesis = wr.Runset(
        entity=entity, project=PROJECT, name="thesis-data", query="thesis-data"
    )
    step = "train/global_step"
    val: list[Any] = [
        f"eval/mas_deepr_sft_val_{r}_loss"
        for r in ("manager", "browser", "synthesizer")
    ]
    blocks: list[Any] = [
        wr.H1(text=f"MAS-DeepR SFT ({run}): thesis dashboard"),
        _p(
            f"Refreshed {d.get('generated_at')} by jobs/thesis_refresh.sh. "
            "Curves in sections 1-2 are live W&B panels; section 3 is a "
            "snapshot of the thesis figures and tables "
            "(docs/thesis/figures, same files)."
        ),
        *[_p(line) for line in key_numbers(d)],
        wr.TableOfContents(),
        wr.H2(text="1. Training (live)"),
        _p(
            "x = optimizer step. Validation loss is per role on held-out questions "
            "(DR-Tulu reports no SFT curves; these are ours)."
        ),
        wr.PanelGrid(
            runsets=[sft],
            panels=[
                wr.LinePlot(title="Training loss", x=step, y=["train/loss"]),
                wr.LinePlot(title="Validation loss by role", x=step, y=val),
                wr.LinePlot(title="Learning rate", x=step, y=["train/learning_rate"]),
                wr.LinePlot(title="Gradient norm", x=step, y=["train/grad_norm"]),
                wr.LinePlot(
                    title="Tokens seen", x=step, y=["train/num_input_tokens_seen"]
                ),
            ],
        ),
        wr.H2(
            text="2. Tracking eval per checkpoint (live; subsets, not final results)"
        ),
        _p(
            "For training tracking and the epoch 3 vs 5 choice only. Final results "
            "are full benchmark runs (base, SFT, GRPO, teacher), reported separately. "
            "Judge-graded (graded/*) where finished, else interim (eval/*). "
            "Same 400 questions for every checkpoint: in-domain 200, FRAMES 100, "
            "ResearchQA 100. Step 0 = base model."
        ),
        wr.PanelGrid(
            runsets=[sft],
            panels=[
                wr.LinePlot(
                    title="FRAMES accuracy", x=step, y=["graded/frames/short/acc"]
                ),
                wr.LinePlot(
                    title="ResearchQA rubric score",
                    x=step,
                    y=["graded/research_qa/long/score"],
                ),
                wr.LinePlot(
                    title="In-domain short accuracy",
                    x=step,
                    y=["graded/indomain/short/acc"],
                ),
                wr.LinePlot(
                    title="Overall (selection score)",
                    x=step,
                    y=["progress/graded", "progress/interim"],
                ),
                wr.LinePlot(
                    title="Tool calls per eval set",
                    x=step,
                    y=[f"eval/{s}/tools/calls" for s in SETS],
                ),
                wr.LinePlot(
                    title="Answers citing a source",
                    x=step,
                    y=[
                        "eval/research_qa/long/answered_cited",
                        "eval/frames/short/answered_cited",
                    ],
                ),
            ],
        ),
        wr.H2(text="3. Thesis figures and tables (snapshot)"),
        wr.PanelGrid(
            runsets=[thesis],
            panels=[  # type: ignore[arg-type]
                wr.MediaBrowser(
                    title=caption, media_keys=[f"figures/{name}"], num_columns=1
                )
                for name, caption in FIGURES
                if f"figures/{name}" in logged
            ]
            + [
                wr.WeavePanelSummaryTable(table_name=key)
                for key in logged
                if key.startswith("tables/")
            ],
        ),
    ]
    state = json.loads(STATE.read_text()) if STATE.is_file() else {}
    report: Any
    if state.get("url"):
        report = wr.Report.from_url(state["url"])
        report.blocks = blocks
    else:
        report = wr.Report(
            project=PROJECT,
            entity=entity,
            title=f"MAS-DeepR SFT ({run}): thesis dashboard",
            description="Training, evaluation and data figures for the thesis.",
            blocks=blocks,
        )
    report.save()
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(
        json.dumps({"url": report.url, "saved": datetime.now().isoformat()}) + "\n"
    )
    return str(report.url)


def main(argv: Sequence[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    d = json.loads(Path(argv[0]).read_text())
    entity = os.environ.get("WANDB_ENTITY") or wandb.Api().default_entity
    if not entity:
        raise SystemExit("no W&B entity: log in or set WANDB_ENTITY")
    logged = log_thesis_run(d, Path(argv[1]))
    url = build_report(d, entity, logged)
    print(json.dumps({"thesis_run_keys": len(logged), "report": url}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
