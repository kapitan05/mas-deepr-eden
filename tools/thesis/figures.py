# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib>=3.9"]
# ///
"""Thesis figures (PDF + PNG) and tables (Markdown) from thesis_data.json.

    uv run tools/thesis/figures.py runs/thesis/thesis_data.json docs/thesis/figures

Own environment (PEP 723 inline deps): nothing in the project environment, the
lockfile or any Eden job changes. Figures whose data has not arrived yet are
skipped and listed. Palette: the validated default categorical order
(dataviz skill); labels carry identity, never color alone.
"""

import json
import math
import random
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

Row = dict[str, Any]
Point = tuple[float, float]

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
OTHER = "#b3b3b3"
EXAMPLES = "examples"  # subfolder for plots that wait for their data
SFT_LIGHT = "#fbc4a4"  # a model saved in the middle of SFT: lighter SFT color
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ROLE_COLOR = {"manager": SLOTS[0], "browser": SLOTS[1], "synthesizer": SLOTS[2]}
SET_COLOR = {"indomain": SLOTS[0], "frames": SLOTS[1], "research_qa": SLOTS[2]}
SET_NAME = {
    "indomain": "In-domain 200",
    "frames": "FRAMES 100",
    "research_qa": "ResearchQA 100",
}
REASONS = [
    "kept",
    "below_threshold",
    "tainted_trajectory",
    "ungrounded_answer",
    "uncited_answer",
]
REASON_NAME = {
    "kept": "kept",
    "below_threshold": "wrong answer",
    "tainted_trajectory": "tool/citation error",
    "ungrounded_answer": "answer not in evidence",
    "uncited_answer": "long answer w/o sources",
    "other": "other",
}

SOURCE_NAME = {
    "dr_tulu_sft/openscholar": "OpenScholar (long)",
    "dr_tulu_sft/popqa_tydiqa_en": "PopQA, TyDi QA",
    "bioasq": "BioASQ",
    "2wiki": "2WikiMultihopQA",
    "musique": "MuSiQue",
}
REJECT_NAME = {  # sft.filter record reasons, in plain words
    "unsupported_number": "finding: number not in the sources",
    "synthesizer:repeats_flagged": "final answer repeats a bad number or link",
    "manager:repeats_flagged": "plan repeats a bad number or link",
    "unseen_url": "link the agent never saw",
    "made_up_number": "final answer: made-up number (judge)",
    "uncited_finding": "finding without a source",
    "fetch_failed": "page could not be opened",
    "removed_invalid_calls": "wrong tool call",
    "mcp_call_failed": "tool did not answer",
    "browser_no_tool_calls": "no search done",
    "raw_tool_call_text": "tool call written as text",
    "too_many_tokens": "too long",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK2,
        "axes.titlesize": 10,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def _save(fig: Figure, out: Path, name: str) -> None:
    if out.name == EXAMPLES:  # made-up numbers: say so in the picture, no PDF
        fig.text(
            0.5,
            0.5,
            "EXAMPLE, MADE-UP NUMBERS",
            ha="center",
            va="center",
            rotation=12,
            fontsize=22,
            fontweight="bold",
            color="#c0392b",
            alpha=0.45,
            zorder=10,
        )
        fig.savefig(out / f"{name}.png")
        plt.close(fig)
        return
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)


def _end_labels(
    ax: Axes, series: Sequence[tuple[str, list[float], list[float], str]]
) -> None:
    """Direct labels at line ends, nudged apart so they never overlap."""
    ends = sorted((ys[-1], name, xs[-1]) for name, xs, ys, _c in series if ys)
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.07
    last: float | None = None
    for y, name, x in ends:
        y_lab = y if last is None else max(y, last + gap)
        last = y_lab
        ax.annotate(
            name,
            xy=(x, y_lab),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=INK,
            fontsize=8,
            annotation_clip=False,
        )


def _step_axis(ax: Axes, d: Row, steps: Sequence[int]) -> None:
    """x axis spans the whole planned run (not just the steps evaluated so far)."""
    total = int(d.get("training", {}).get("plan", {}).get("PLAN_TOTAL_STEPS", 0) or 0)
    hi = max([total, *steps, 1])
    ax.set_xlim(-0.04 * hi, hi * 1.22)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=6))


# -- data --------------------------------------------------------------------


def fig_filter_by_source(d: Row, out: Path) -> bool:
    rows = d.get("data", {}).get("by_source")
    if not rows:
        return False
    rows = sorted(rows, key=lambda r: r["yield"] or 0)
    fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(rows) + 1.4))
    used = [k for k in REASONS if any(r.get(f"reason/{k}") for r in rows)]
    keys = [*used, "other"]
    left = [0.0] * len(rows)
    for key in keys:
        vals = []
        for r in rows:
            n = r["questions"] or 1
            if key == "other":
                known = sum(r.get(f"reason/{k}", 0) for k in REASONS)
                vals.append((n - known) / n)
            else:
                vals.append(r.get(f"reason/{key}", 0) / n)
        color = SLOTS[REASONS.index(key)] if key != "other" else OTHER
        ax.barh(
            [SOURCE_NAME.get(r["source"], r["source"]) for r in rows],
            vals,
            left=left,
            color=color,
            edgecolor="white",
            linewidth=1.5,
            height=0.62,
            label=REASON_NAME[key],
        )
        for j, v in enumerate(vals):
            if v >= 0.07:
                ink = "#0b0b0b" if color in (SLOTS[3], OTHER) else "white"
                ax.text(
                    left[j] + v / 2,
                    j,
                    f"{v:.0%}",
                    ha="center",
                    va="center",
                    color=ink,
                    fontsize=7.5,
                )
        left = [a + b for a, b in zip(left, vals, strict=True)]
    for j, r in enumerate(rows):
        ax.text(
            1.01,
            j,
            f"n={r['questions']:,}",
            va="center",
            color=INK2,
            fontsize=8,
            transform=ax.get_yaxis_transform(),
        )
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", visible=False)
    ax.set_title("Filter result per question, by source")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.12), fontsize=8)
    _save(fig, out, "data_filter_by_source")
    return True


def fig_record_rejects(d: Row, out: Path) -> bool:
    rr = d.get("data", {}).get("record_rejects")
    if not rr:
        return False
    items = sorted(rr.items(), key=lambda kv: sum(kv[1].values()))
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(items) + 1.2))
    left = [0] * len(items)
    for role in ("manager", "browser", "synthesizer"):
        vals = [c.get(role, 0) for _, c in items]
        ax.barh(
            [REJECT_NAME.get(k, k) for k, _ in items],
            vals,
            left=left,
            color=ROLE_COLOR[role],
            edgecolor="white",
            linewidth=1.2,
            height=0.6,
            label=role,
        )
        left = [a + b for a, b in zip(left, vals, strict=True)]
    for j, total in enumerate(left):
        ax.text(total, j, f" {total:,}", va="center", color=INK, fontsize=7.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("training rows")
    ax.set_title("Why rows were dropped (a row can have several reasons)")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, out, "data_record_rejects")
    return True


def fig_tokens_by_role(d: Row, out: Path) -> bool:
    tbr = d.get("data", {}).get("training_set", {}).get("tokens_by_role")
    if not tbr:
        return False
    roles = [r for r in ("manager", "synthesizer", "browser") if r in tbr]
    fig, ax = plt.subplots(figsize=(6.4, 1.9))
    for j, role in enumerate(roles):
        q = tbr[role]
        c = ROLE_COLOR[role]
        ax.plot(
            [q["p50"], q["p99"]], [j, j], color=c, linewidth=2, solid_capstyle="round"
        )
        ax.plot([q["p90"]], [j], marker="|", markersize=12, color=c, markeredgewidth=2)
        ax.plot(
            [q["p50"]],
            [j],
            marker="o",
            markersize=7,
            color=c,
            markeredgecolor="white",
            markeredgewidth=1.5,
        )
        ax.text(
            q["p99"],
            j,
            f"  half below {q['p50']:,.0f}, 90% below {q['p90']:,.0f}, "
            f"longest {q['max']:,.0f}",
            va="center",
            color=INK2,
            fontsize=7.5,
        )
    ax.set_yticks(range(len(roles)), roles)
    ax.set_xlim(0, max(tbr[r]["p99"] for r in roles) * 2.1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("tokens per row (dot: half of the rows, tick: 90%, line end: 99%)")
    ax.set_title("Length of the training rows by agent")
    _save(fig, out, "data_tokens_by_role")
    return True


# -- training ----------------------------------------------------------------


def fig_loss(d: Row, out: Path) -> bool:
    t = d.get("training", {})
    train = [p for p in t.get("train_curve", []) if p.get("loss") is not None]
    if not train:
        return False
    val = t.get("val_curve", [])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 2.8), sharey=False)
    xs = [p["step"] for p in train]
    a1.plot(
        xs,
        [p["loss"] for p in train],
        color=SLOTS[0],
        linewidth=1.5,
        marker="o" if len(xs) < 30 else None,
        markersize=3,
    )
    a1.set_title("Training loss (all roles)")
    a1.set_xlabel("optimizer step")
    series = []
    for role in ("manager", "browser", "synthesizer"):
        pts = sorted((p["step"], p["loss"]) for p in val if p["role"] == role)
        if pts:
            vx, vy = [p[0] for p in pts], [p[1] for p in pts]
            a2.plot(
                vx, vy, color=ROLE_COLOR[role], linewidth=1.5, marker="o", markersize=3
            )
            series.append((role, vx, vy, ROLE_COLOR[role]))
    a2.set_title("Validation loss by role (held-out questions)")
    a2.set_xlabel("optimizer step")
    steps = xs + [p["step"] for p in val]
    for ax in (a1, a2):
        _step_axis(ax, d, steps)
    if series:
        _end_labels(a2, series)
    else:
        a2.set_yticks([])
        a2.text(
            0.5,
            0.5,
            "no validation point yet",
            transform=a2.transAxes,
            ha="center",
            va="center",
            color=INK2,
            fontsize=8,
        )
    plan = t.get("plan", {})
    spe = plan.get("PLAN_STEPS_PER_EPOCH")
    total = int(t.get("max_steps") or plan.get("PLAN_TOTAL_STEPS", 0) or max(steps))
    if t.get("max_steps"):  # the trainer rounds each epoch up (53, plan: 52)
        spe = total / float(plan.get("PLAN_EPOCHS", 5))
    if spe:
        for ax in (a1, a2):
            for e in range(1, int(float(plan.get("PLAN_EPOCHS", 5))) + 1):
                x = e * float(spe)
                if x <= total * 1.05:
                    ax.axvline(x, color=GRID, linewidth=1, zorder=0)
                    ax.text(
                        x,
                        1.0,
                        f" ep{e}",
                        transform=ax.get_xaxis_transform(),
                        color=INK2,
                        fontsize=7,
                        va="top",
                    )
    _save(fig, out, "train_loss")
    return True


# -- evals -------------------------------------------------------------------


EVAL_PANELS = [
    ("frames_acc", "FRAMES 100: accuracy"),
    ("rqa_score", "ResearchQA 100: rubric score"),
    ("indomain_short_acc", "In-domain short: accuracy"),
]


def _tracking_panels(points: Sequence[tuple[int, Row]]) -> tuple[Figure, list[Axes]]:
    """One panel per benchmark: score of each saved model with its 95% interval."""
    fig, axes = plt.subplots(1, len(FINAL_BENCHES), figsize=(9.6, 2.7), sharey=True)
    hi = max(x for x, _b in points)
    for ax, bench in zip(axes, FINAL_BENCHES, strict=True):
        got = [(x, b[bench]) for x, b in points if bench in b]
        if got:
            xs, ys = [x for x, _ in got], [100 * r["score"] for _, r in got]
            for x, r in got:
                if r.get("ci95"):
                    lo, up = (100 * v for v in r["ci95"])
                    ax.plot([x, x], [lo, up], color=INK2, linewidth=1, zorder=1)
            ax.plot(
                xs,
                ys,
                color=SLOTS[0],
                linewidth=2,
                marker="o",
                markersize=6,
                markeredgecolor="white",
                markeredgewidth=1.2,
            )
            for (x, r), y in zip(got, ys, strict=True):
                ax.annotate(
                    f"{y:.0f}",
                    (x, 100 * (r.get("ci95") or [0, r["score"]])[1]),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.5,
                    color=INK,
                )
        ax.set_xlim(-0.08 * hi, 1.18 * hi)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=4))
        ax.set_title(bench_name(bench), fontsize=9)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("score (0-100)")
    return fig, list(axes)


def _tracking_note(fig: Figure) -> None:
    fig.text(
        0.01,
        0.01,
        "100 questions per benchmark, line = 95% interval. Not the final results.",
        color=INK2,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))


def fig_tracking(d: Row, out: Path) -> bool:
    """The small tests of the saved SFT models, step 0 = base model."""
    rows = d.get("tracking") or []
    if not any(r["step"] > 0 for r in rows):
        return False
    fig, axes = _tracking_panels([(r["step"], r["benches"]) for r in rows])
    for ax in axes:
        ax.set_xlabel("SFT step (0 = base)")
    _tracking_note(fig)
    _save(fig, out, "eval_by_checkpoint")
    return True


def fig_eval(d: Row, out: Path) -> bool:
    if d.get("tracking"):
        return fig_tracking(d, out)
    ev = d.get("evals", [])
    if not ev:
        return False
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.6))
    for ax, (key, title) in zip(axes, EVAL_PANELS, strict=True):
        pts = [(e["step"], e[key], e["label"]) for e in ev if e.get(key) is not None]
        if pts:
            ax.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                color=SLOTS[0],
                linewidth=1.5,
                marker="o",
                markersize=5,
                markeredgecolor="white",
                markeredgewidth=1.2,
            )
            for x, y, _lab in pts:
                ax.annotate(
                    f"{y:.2f}",
                    (x, y),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.5,
                    color=INK,
                )
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("optimizer step (0 = base)")
        ax.set_ylim(0, 1)
        _step_axis(ax, d, [e["step"] for e in ev])
    fig.suptitle(
        "Tracking eval per checkpoint (fixed subsets; not final results)",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=10,
    )
    fig.tight_layout()
    _save(fig, out, "eval_by_checkpoint")
    return True


def fig_usage(d: Row, out: Path) -> bool:
    ev = d.get("evals", [])
    if not ev:
        return False
    metrics = [
        ("tool_calls_per_q", "Tool calls per question"),
        ("completion_tokens_per_q", "Generated tokens per question"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.6))
    for ax, (m, title) in zip(axes, metrics, strict=True):
        series = []
        for name in ("indomain", "frames", "research_qa"):
            pts = [(e["step"], e.get(f"{name}/{m}")) for e in ev]
            pts = [(x, y) for x, y in pts if y is not None]
            if pts:
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                ax.plot(
                    xs,
                    ys,
                    color=SET_COLOR[name],
                    linewidth=1.5,
                    marker="o",
                    markersize=4,
                )
                series.append((SET_NAME[name], xs, ys, SET_COLOR[name]))
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("optimizer step (0 = base)")
        _step_axis(ax, d, [e["step"] for e in ev])
        if series:
            ax.set_ylim(0, None)
            _end_labels(ax, series)
    fig.tight_layout()
    _save(fig, out, "eval_usage")
    return True


def fig_tool_mix(d: Row, out: Path) -> bool:
    ev = [e for e in d.get("evals", []) if e.get("tool_mix")]
    if not ev:
        return False
    picks = [ev[0]] + ([ev[-1]] if len(ev) > 1 else [])
    tools = sorted(
        {t for e in picks for m in e["tool_mix"].values() for t in m},
        key=lambda t: (
            -sum(
                e["tool_mix"].get(s, {}).get(t, 0) for e in picks for s in e["tool_mix"]
            )
        ),
    )
    main, rest = tools[:5], tools[5:]
    labels, shares = [], []
    for e in picks:
        for s in ("indomain", "frames", "research_qa"):
            mix = e["tool_mix"].get(s)
            if not mix:
                continue
            n = sum(mix.values())
            labels.append(f"{SET_NAME[s]} · {e['label']}")
            shares.append(
                [mix.get(t, 0) / n for t in main]
                + [sum(mix.get(t, 0) for t in rest) / n]
            )
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(labels) + 1.3))
    left = [0.0] * len(labels)
    for i, name in enumerate([*main, "other"]):
        vals = [s[i] for s in shares]
        color = SLOTS[i] if name != "other" else OTHER
        ax.barh(
            labels,
            vals,
            left=left,
            color=color,
            edgecolor="white",
            linewidth=1.5,
            height=0.62,
            label=name,
        )
        for j, v in enumerate(vals):
            if v >= 0.08:
                ink = "#0b0b0b" if color in (SLOTS[3], OTHER) else "white"
                ax.text(
                    left[j] + v / 2,
                    j,
                    f"{v:.0%}",
                    ha="center",
                    va="center",
                    color=ink,
                    fontsize=7.5,
                )
        left = [a + b for a, b in zip(left, vals, strict=True)]
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", visible=False)
    ax.set_title("Which tools the agents call (tracking subsets, share of calls)")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.12), fontsize=8)
    _save(fig, out, "eval_tool_mix")
    return True


# -- tables ------------------------------------------------------------------


def _f(v: object, fmt: str = "{:.3f}") -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return fmt.format(v)
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def _ci(ci: Sequence[float] | None, sign: bool = False) -> str:
    if not ci:
        return "-"
    fmt = "{:+.1f}" if sign else "{:.1f}"
    return f"{fmt.format(100 * ci[0])} to {fmt.format(100 * ci[1])}"


def _md(cells: Sequence[object]) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def tables_md(d: Row) -> str:
    out = [
        f"# Thesis tables (generated {d.get('generated_at')}, run `{d.get('run')}`)",
        "",
        "Generated by `tools/thesis/figures.py` from `thesis_data.json`; do not edit.",
        "",
    ]
    out += final_tables_md(d)
    out += usage_table_md(d.get("final", {}).get("models") or {})
    out += tracking_tables_md(d)
    out += grpo_tables_md(d)
    data = d.get("data", {})
    if data.get("funnel"):
        out += [
            "## SFT data before and after the filter",
            "",
            "| | before | after | stays |",
            "|---|---|---|---|",
        ]
        for key, name in (
            ("questions", "questions"),
            ("records/manager", "Manager rows"),
            ("records/browser", "Browser rows"),
            ("records/synthesizer", "Synthesizer rows (final answers)"),
            ("records", "all rows"),
        ):
            before, after = data["funnel"].get(key) or [None, None]
            if before and after is not None:
                share = f"{after / before:.0%}"
                out.append(_md([name, f"{before:,}", f"{after:,}", share]))
        out.append("")
    if data.get("sources"):
        out += [
            "## SFT data by source",
            "",
            "Tool calls and words: mean per kept question, all three agents of the "
            "teacher together. Written words include the thinking.",
            "",
            "| source | answer | questions | kept | stays | tool calls "
            "| words written | words from tools |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in data["sources"]:
            key = r["source"]
            if key == "dr_tulu_sft":
                sub = "openscholar" if r["type"] == "long" else "popqa_tydiqa_en"
                key = f"{key}/{sub}"
            name = SOURCE_NAME.get(key, key).removesuffix(" (long)")
            out.append(
                _md(
                    [
                        name,
                        r["type"],
                        f"{r['questions']:,}",
                        f"{r['kept']:,}",
                        f"{r['kept'] / r['questions']:.0%}",
                        _f(r["tool_calls"], "{:.1f}"),
                        _f(r["words_written"], "{:,.0f}"),
                        _f(r["words_from_tools"], "{:,.0f}"),
                    ]
                )
            )
        out.append("")
    elif data.get("by_source"):
        out += [
            "## SFT data by source",
            "",
            "| source | questions | kept | yield |",
            "|---|---|---|---|",
        ]
        for r in data["by_source"]:
            out.append(
                _md(
                    [
                        r["source"],
                        f"{r['questions']:,}",
                        f"{r['kept']:,}",
                        f"{r['yield']:.1%}",
                    ]
                )
            )
        out.append("")
    ts = data.get("training_set")
    if ts:
        out += [
            "## Training set",
            "",
            f"- rows {_f(ts.get('rows'))}, questions {_f(ts.get('questions'))}, "
            f"tokens/epoch {_f(ts.get('tokens_total'))}, trained-token share "
            f"{_f(ts.get('trained_token_share'))}",
            f"- rows by role: {ts.get('by_role')}",
            f"- validation rows by role: {ts.get('val_rows')}",
            f"- Browser tool calls per row: {ts.get('browser_tool_calls')}",
            "",
        ]
    if data.get("contamination"):
        out += [
            "## Contamination (training questions vs. eval questions)",
            "",
            "| eval set | questions | exact | near (>=0.5) | near (>=0.75) |",
            "|---|---|---|---|---|",
        ]
        for k, v in data["contamination"].items():
            out.append(
                _md([k, v["questions"], v["exact"], v["near"], v["near_ge_0.75"]])
            )
        out.append("")
    ev = d.get("evals", [])
    if ev:
        out += [
            "## Tracking eval per checkpoint (subsets; final = full benchmarks)",
            "",
            _md(
                [
                    "checkpoint",
                    "graded",
                    "FRAMES acc",
                    "ResearchQA rubric",
                    "RQA cited",
                    "in-domain short acc",
                    "overall",
                ]
            ),
            "|---|---|---|---|---|---|---|",
        ]
        for e in ev:
            out.append(
                _md(
                    [
                        e["label"],
                        "yes" if e["graded"] else "interim",
                        *(
                            _f(e[k])
                            for k in (
                                "frames_acc",
                                "rqa_score",
                                "rqa_cited",
                                "indomain_short_acc",
                                "overall",
                            )
                        ),
                    ]
                )
            )
        out += [
            "",
            "## Usage per question, tracking subsets",
            "",
            _md(
                [
                    "checkpoint",
                    "set",
                    "tool calls",
                    "LLM calls",
                    "generated tokens",
                    "prompt tokens",
                ]
            ),
            "|---|---|---|---|---|---|",
        ]
        for e in ev:
            for s in ("indomain", "frames", "research_qa"):
                fmts = [
                    ("tool_calls_per_q", "{:.2f}"),
                    ("llm_calls_per_q", "{:.1f}"),
                    ("completion_tokens_per_q", "{:,.0f}"),
                    ("prompt_tokens_per_q", "{:,.0f}"),
                ]
                out.append(
                    _md(
                        [
                            e["label"],
                            SET_NAME[s],
                            *(_f(e.get(f"{s}/{m}"), f) for m, f in fmts),
                        ]
                    )
                )
        out.append("")
    return "\n".join(out) + "\n"


# -- final benchmarks (thesis.final) ------------------------------------------

BENCH_NAME = {
    "frames": "FRAMES (824) - accuracy",
    "research_qa": "ResearchQA (776) - rubric coverage",
    "healthbench": "HealthBench (1,000) - score",
    "simpleqa": "SimpleQA (1,000) - correct",
    "sqav2": "SQAv2 (100) - AstaBench score",
}
BENCH_TITLE = {  # two lines: fits four panels side by side
    "frames": "FRAMES (824)\naccuracy",
    "research_qa": "ResearchQA (776)\nrubric coverage",
    "healthbench": "HealthBench (1,000)\nscore",
    "simpleqa": "SimpleQA (1,000)\ncorrect",
    "sqav2": "SQAv2 (100)\nAstaBench score",
}
FINAL_BENCHES = ["frames", "research_qa", "healthbench", "simpleqa", "sqav2"]
DRTULU_LABEL = "dr-tulu-8b-published"
DRTULU_DISPLAY_NAME = "DR-Tulu-8B (published answers)"
DRTULU_NOTE = "other tools (Google + Jina), single agent"
UNAVAILABLE_BENCHES: dict[str, frozenset[str]] = {
    DRTULU_LABEL: frozenset({"frames"}),
}


def bench_name(bench: str) -> str:
    return BENCH_NAME[bench].split(" (")[0]


def _score100(value: float | None, fmt: str = "{:.1f}") -> str:
    """A 0-1 score on the 0-100 scale."""
    return "-" if value is None else fmt.format(100 * value)


def _missing_cell(label: str, bench: str) -> str:
    return "n/a" if bench in UNAVAILABLE_BENCHES.get(label, frozenset()) else "pending"


def between(label: str) -> bool:
    """A model saved in the middle of SFT (sft-...-e1), not the final one."""
    return label.startswith("sft-") and re.search(r"-e\d+$", label) is not None


def model_order(labels: Sequence[str]) -> list[str]:
    """base, SFT (epoch 1 before the final one), GRPO, (others), DR-Tulu
    published, teacher -- thesis order."""
    rank = {"base": 0, "sft": 1, "grpo": 2, "teacher": 9}
    return sorted(
        labels,
        key=lambda m: (
            8 if m == DRTULU_LABEL else rank.get(m.split("-")[0], 5),
            not between(m),
            m,
        ),
    )


def model_name(label: str) -> str:
    if label == DRTULU_LABEL:
        return DRTULU_DISPLAY_NAME
    if between(label):
        label, _, epoch = label.rpartition("-e")
        return f"{model_name(label)}, epoch {epoch}"
    kind, _, rest = label.partition("-")
    names = {"base": "Base", "sft": "SFT", "grpo": "GRPO", "teacher": "Teacher"}
    if kind not in names:
        return label
    pretty = rest.replace("qwen3", "Qwen3").replace("-think", "")
    pretty = pretty.replace("b", "B") if pretty.startswith("Qwen3-") else pretty
    return f"{names[kind]} {pretty}".strip()


def model_color(label: str) -> str:
    if label == DRTULU_LABEL:
        return SLOTS[3]
    if between(label):
        return SFT_LIGHT
    kind = label.split("-")[0]
    return {"base": SLOTS[0], "sft": SLOTS[1], "grpo": SLOTS[2]}.get(kind, OTHER)


def fig_final_headline(d: Row, out: Path) -> bool:
    models = d.get("final", {}).get("models") or {}
    if not models:
        return False
    order = model_order(list(models))
    has_drtulu = DRTULU_LABEL in order
    fig, axes = plt.subplots(
        1,
        len(FINAL_BENCHES),
        figsize=(
            2.55 * len(FINAL_BENCHES) + 0.5,
            0.42 * len(order) + (1.85 if has_drtulu else 1.6),
        ),
        sharey=True,
    )
    for ax, bench in zip(axes, FINAL_BENCHES, strict=True):
        vals = [models[m].get(bench, {}).get("headline") for m in order]
        y = list(range(len(order)))
        ax.barh(
            y,
            [v or 0.0 for v in vals],
            color=[model_color(m) for m in order],
            height=0.6,
            edgecolor="white",
            linewidth=1.5,
        )
        for j, (m, v) in enumerate(zip(order, vals, strict=True)):
            txt = _missing_cell(m, bench) if v is None else f"{100 * v:.1f}"
            ax.text(
                (v or 0.0) + 0.01,
                j,
                txt,
                va="center",
                color=INK2 if v is None else INK,
                fontsize=8,
            )
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="y", visible=False)
        ax.set_title(BENCH_TITLE[bench], fontsize=8.5)
    axes[0].set_yticks(range(len(order)), [model_name(m) for m in order])
    axes[0].invert_yaxis()
    fig.suptitle(
        "Final benchmarks (single run, judge gpt-oss-120b)",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=10,
    )
    if has_drtulu:
        fig.text(
            0.01,
            0.01,
            f"Note: {DRTULU_DISPLAY_NAME} -- {DRTULU_NOTE}; FRAMES not published.",
            color=INK2,
            fontsize=8,
        )
        fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    else:
        fig.tight_layout()
    _save(fig, out, "final_headline")
    return True


def fig_final_short_outcomes(d: Row, out: Path) -> bool:
    models = d.get("final", {}).get("models") or {}
    rows = [
        (m, b)
        for b in ("frames", "simpleqa")
        for m in model_order(list(models))
        if models[m].get(b, {}).get("breakdown", {}).get("n")
    ]
    if not rows:
        return False
    parts = [
        ("correct", "correct", SLOTS[0]),
        ("incorrect", "incorrect", SLOTS[1]),
        ("not_attempted", "not attempted / no answer", OTHER),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(rows) + 1.4))
    left = [0.0] * len(rows)
    labels = [
        f"{'FRAMES' if b == 'frames' else 'SimpleQA'} - {model_name(m)}"
        for m, b in rows
    ]
    for key, name, color in parts:
        vals = [models[m][b]["breakdown"].get(key) or 0.0 for m, b in rows]
        ax.barh(
            labels,
            vals,
            left=left,
            color=color,
            edgecolor="white",
            linewidth=1.5,
            height=0.62,
            label=name,
        )
        for j, v in enumerate(vals):
            if v >= 0.07:
                ink = "#0b0b0b" if color == OTHER else "white"
                ax.text(
                    left[j] + v / 2,
                    j,
                    f"{v:.0%}",
                    ha="center",
                    va="center",
                    color=ink,
                    fontsize=7.5,
                )
        left = [a + b for a, b in zip(left, vals, strict=True)]
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", visible=False)
    ax.set_title("Short-form outcomes (simple-evals grader)")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.12), fontsize=8)
    if any(m == DRTULU_LABEL for m, _ in rows):
        fig.text(
            0.01,
            -0.14,
            f"Note: {DRTULU_DISPLAY_NAME} -- {DRTULU_NOTE}.",
            color=INK2,
            fontsize=8,
        )
    _save(fig, out, "final_short_outcomes")
    return True


def final_tables_md(d: Row) -> list[str]:
    f = d.get("final") or {}
    models = f.get("models") or {}
    if not models:
        return []
    order = model_order(list(models))
    out = [
        "## Final benchmarks",
        "",
        _md(["model", *(BENCH_NAME[b] for b in FINAL_BENCHES)]),
        _md(["---"] * (1 + len(FINAL_BENCHES))),
    ]
    for m in order:
        cells = []
        for b in FINAL_BENCHES:
            v = models[m].get(b, {}).get("headline")
            cells.append(_missing_cell(m, b) if v is None else f"{100 * v:.1f}")
        out.append(_md([model_name(m), *cells]))
    if DRTULU_LABEL in order:
        out += [
            "",
            f"Note: **{DRTULU_DISPLAY_NAME}** — {DRTULU_NOTE}; re-graded from "
            "`rl-research/DR-Tulu-8B-results` with our `gpt-oss-120b` judge "
            "(FRAMES not published in that repo).",
        ]
    out += [
        "",
        "### 95% intervals (scores 0-100)",
        "",
        "Bootstrap over the questions (2,000 resamples). It shows how much the "
        "score depends on the questions, not on a second run.",
        "",
        _md(["model", *(BENCH_NAME[b].split(" - ")[0] for b in FINAL_BENCHES)]),
        _md(["---"] * (1 + len(FINAL_BENCHES))),
    ]
    for m in order:
        cis = [
            (b, (models[m].get(b, {}).get("breakdown") or {}).get("ci95"))
            for b in FINAL_BENCHES
        ]
        cells = [_ci(ci) if ci else _missing_cell(m, b) for b, ci in cis]
        out.append(_md([model_name(m), *cells]))
    out += [
        "",
        "### Failure breakdown",
        "",
        "Short-form columns: simple-evals grader on the FINAL ANSWER line (the",
        "headline accuracy uses the tracking rule: EM/F1 >= 0.9, else judge majority).",
        "",
        _md(
            [
                "model",
                "bench",
                "n",
                "grader correct",
                "grader incorrect",
                "not attempted",
                "tool calls (median)",
                "no tool call",
                "HB negative",
            ]
        ),
        _md(["---"] * 9),
    ]
    for m in order:
        for b in FINAL_BENCHES:
            bd = models[m].get(b, {}).get("breakdown") or {}
            if not bd.get("n"):
                continue
            out.append(
                _md(
                    [
                        model_name(m),
                        b,
                        bd["n"],
                        _f(bd.get("correct")),
                        _f(bd.get("incorrect")),
                        _f(bd.get("not_attempted")),
                        _f(bd.get("tool_calls_median"), "{:.0f}"),
                        _f(bd.get("no_tool_calls")),
                        _f(bd.get("negative")),
                    ]
                )
            )
    sq = [
        (m, models[m]["sqav2"]["breakdown"])
        for m in order
        if models[m].get("sqav2", {}).get("breakdown", {}).get("n")
    ]
    if sq:
        out += [
            "",
            "### SQAv2 components (AstaBench scorer, judge gpt-oss-120b)",
            "",
            _md(
                [
                    "model",
                    "n",
                    "score",
                    "ingredient recall",
                    "answer precision",
                    "citation precision",
                    "citation recall",
                    "citations / answer",
                    "cited URLs seen by agent",
                ]
            ),
            _md(["---"] * 9),
        ]
        for m, bd in sq:
            out.append(
                _md(
                    [
                        model_name(m),
                        bd["n"],
                        _f(bd.get("score_mean")),
                        _f(bd.get("ingredient_recall")),
                        _f(bd.get("answer_precision")),
                        _f(bd.get("citation_precision")),
                        _f(bd.get("citation_recall")),
                        _f(bd.get("citations_mean"), "{:.1f}"),
                        _f(bd.get("cited_urls_seen")),
                    ]
                )
            )
        if any(m == DRTULU_LABEL for m, _ in sq):
            out += [
                "",
                f"Note: **{DRTULU_DISPLAY_NAME}** — {DRTULU_NOTE}; "
                "`<cite id>` citations converted to AstaBench sections from "
                "published `full_traces` snippets.",
            ]
    agreements = f.get("judge_agreement") or {}
    agree_rows = [
        (m, b, agreements[m][b])
        for m in model_order(list(agreements))
        for b in FINAL_BENCHES
        if isinstance(agreements.get(m, {}).get(b), dict) and agreements[m][b].get("n")
    ]
    if agree_rows:
        out += [
            "",
            "### Judge agreement (our gpt-oss-120b vs published judge)",
            "",
            "Per-question comparison on the same published answers. "
            "`agreement` = exact binary match for SimpleQA (with Cohen's "
            "kappa when available), within +/-0.10 for HealthBench and "
            "ResearchQA. Means, diff and MAE are in points (0-100).",
            "",
            _md(
                [
                    "model",
                    "bench",
                    "n",
                    "our mean",
                    "published mean",
                    "diff",
                    "MAE",
                    "Pearson r",
                    "Spearman rho",
                    "agreement",
                ]
            ),
            _md(["---"] * 10),
        ]
        for m, b, ag in agree_rows:
            agree_txt = _score100(ag.get("agreement"), "{:.1f}%")
            if ag.get("cohen_kappa") is not None:
                agree_txt = f"{agree_txt} (kappa={_f(ag.get('cohen_kappa'))})"
            out.append(
                _md(
                    [
                        model_name(m),
                        bench_name(b),
                        ag["n"],
                        _score100(
                            models.get(m, {})
                            .get(b, {})
                            .get("headline", ag.get("our_mean"))
                        ),
                        _score100(ag.get("their_mean")),
                        _score100(ag.get("mean_diff"), "{:+.1f}"),
                        _score100(ag.get("mae")),
                        _f(ag.get("pearson_r")),
                        _f(ag.get("spearman_rho")),
                        agree_txt,
                    ]
                )
            )
    pairs = f.get("paired") or {}
    if pairs:
        out += [
            "",
            f"### Paired vs {model_name(f.get('base', ''))} (same questions)",
            "",
            _md(
                [
                    "model",
                    "bench",
                    "n",
                    "model",
                    "base",
                    "diff",
                    "95% interval of diff (points)",
                    "wins: only model / only base (short); "
                    "better / worse by 0.05 (long)",
                ]
            ),
            _md(["---"] * 8),
        ]
        for m in order:
            for b in FINAL_BENCHES:
                p = pairs.get(m, {}).get(b)
                if not p or not p.get("n"):
                    continue
                wl = (
                    f"{p['only_model']} / {p['only_base']}"
                    if "only_model" in p
                    else f"{p['model_better']} / {p['base_better']}"
                )
                out.append(
                    _md(
                        [
                            model_name(m),
                            bench_name(b),
                            p["n"],
                            _score100(p["model_mean"]),
                            _score100(p["base_mean"]),
                            _score100(p["diff"], "{:+.1f}"),
                            _ci(p.get("diff_ci95"), sign=True),
                            wl,
                        ]
                    )
                )
    out.append("")
    return out


# -- GRPO (thesis.grpo) --------------------------------------------------------

STAGE_TITLE = {
    "stage1": "Stage 1: short questions",
    "stage2": "Stage 2: short and long questions",
}
SMOOTH = 20  # steps in the moving average


def _grpo_runs(d: Row) -> list[Row]:
    return [r for r in (d.get("grpo") or {}).get("runs") or [] if r.get("steps")]


def _stage_title(run: Row) -> str:
    return STAGE_TITLE.get(str(run.get("stage")), str(run["run"]))


def _points(steps: Sequence[Row], key: str, offset: int = 0) -> list[Point]:
    return [(s["step"] + offset, s[key]) for s in steps if s.get(key) is not None]


def _smooth(points: Sequence[Point], k: int = SMOOTH) -> list[Point]:
    """Mean of the last k points; starts once a quarter of them is there."""
    out: list[Point] = []
    for i, (x, _y) in enumerate(points):
        if i + 1 < k // 4:
            continue
        window = [y for _, y in points[max(0, i - k + 1) : i + 1]]
        out.append((x, sum(window) / len(window)))
    return out


def _trend(ax: Axes, points: Sequence[Point], color: str) -> list[Point]:
    """Single steps faint, moving average strong; a short run: the raw line."""
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    if len(points) < SMOOTH:
        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=2,
            marker="o",
            markersize=5,
            markeredgecolor="white",
        )
        return list(points)
    ax.plot(xs, ys, linestyle="none", marker="o", markersize=2, color=color, alpha=0.3)
    line = _smooth(points)
    ax.plot([p[0] for p in line], [p[1] for p in line], color=color, linewidth=2)
    return line


def _trend_panel(
    ax: Axes, steps: Sequence[Row], parts: Sequence[tuple[str, str, str]]
) -> bool:
    """Lines for (key, name, color); names at the line ends when there are 2+."""
    series = []
    for key, name, color in parts:
        points = _points(steps, key)
        if points:
            line = _trend(ax, points, color)
            series.append((name, [p[0] for p in line], [p[1] for p in line], color))
    if len(series) > 1:
        _end_labels(ax, series)
        handles = [
            Line2D([], [], color=color, linewidth=2, label=name)
            for name, _xs, _ys, color in series
        ]
        ax.legend(handles=handles, loc="upper left", fontsize=8, ncol=len(series))
    return bool(series)


def _run_axis(ax: Axes, run: Row, labels: bool) -> None:
    hi = max(int(run.get("max_steps") or 0), run["steps"][-1]["step"])
    ax.set_xlim(0, hi * (1.22 if labels else 1.04))
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=6))
    ax.set_xlabel("GRPO step")


def _smooth_note(fig: Figure, runs: Sequence[Row]) -> None:
    if any(len(r["steps"]) >= SMOOTH for r in runs):
        fig.text(
            0.01,
            -0.03,
            f"Dots: single steps. Line: mean of the last {SMOOTH} steps.",
            color=INK2,
            fontsize=8,
        )


def fig_grpo_reward(d: Row, out: Path) -> bool:
    """Mean reward per step, one panel per stage (their rewards differ)."""
    runs = _grpo_runs(d)
    if not runs:
        return False
    fig, axes = plt.subplots(
        1, len(runs), figsize=(4.4 * len(runs) + 0.6, 3.0), sharey=True, squeeze=False
    )
    parts = [
        ("reward_short", "short", SLOTS[0]),
        ("reward_long", "long", SLOTS[1]),
    ]
    lows = [0.0]
    for ax, run in zip(axes[0], runs, strict=True):
        used = [p for p in parts if _points(run["steps"], p[0])]
        lows += [y for key, _n, _c in used for _x, y in _points(run["steps"], key)]
        ax.set_ylim(min(lows), 1.12)
        _run_axis(ax, run, labels=len(used) > 1)
        _trend_panel(ax, run["steps"], used)
        ax.set_title(_stage_title(run))
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0][0].set_ylabel("mean reward")
    fig.tight_layout()
    _smooth_note(fig, runs)
    _save(fig, out, "grpo_reward")
    return True


def fig_grpo_rubrics(d: Row, out: Path) -> bool:
    """Long answers: score on the fixed rubrics and on the new ones."""
    runs = [r for r in _grpo_runs(d) if _points(r["steps"], "rubrics_fixed")]
    if not runs:
        return False
    run = runs[-1]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    _run_axis(ax, run, labels=True)
    _trend_panel(
        ax,
        run["steps"],
        [
            ("rubrics_fixed", "fixed rubrics", SLOTS[0]),
            ("rubrics_new", "new rubrics", SLOTS[1]),
        ],
    )
    ax.set_title("Long answers: rubric score by step")
    ax.set_ylabel("mean score")
    fig.tight_layout()
    _smooth_note(fig, [run])
    _save(fig, out, "grpo_rubrics")
    return True


HEALTH_PANELS = [
    ("no_signal", "Questions with equal rewards", True),
    ("lost", "Answers not used (failed or cut)", True),
    ("turns", "Model calls per answer", False),
]


def _stage_starts(runs: Sequence[Row]) -> list[int]:
    """Step offset of each run when the stages are drawn one after another."""
    starts, total = [], 0
    for run in runs:
        starts.append(total)
        total += run["steps"][-1]["step"]
    return starts


def _mark_stages(ax: Axes, starts: Sequence[int]) -> None:
    for i, x in enumerate(starts[1:], start=2):
        ax.axvline(x, color=INK2, linewidth=1, linestyle=(0, (6, 4)), zorder=1)
        ax.text(
            x,
            1.0,
            f" stage {i}",
            transform=ax.get_xaxis_transform(),
            color=INK2,
            fontsize=7.5,
            va="top",
        )


def fig_grpo_health(d: Row, out: Path) -> bool:
    """Is the run healthy: learning signal, lost answers, length of a run."""
    runs = _grpo_runs(d)
    if not runs:
        return False
    starts = _stage_starts(runs)
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.6))
    for ax, (key, title, share) in zip(axes, HEALTH_PANELS, strict=True):
        top = 0.0
        for run, start in zip(runs, starts, strict=True):
            points = _points(run["steps"], key, start)
            if points:
                _trend(ax, points, SLOTS[0])
                top = max(top, *(y for _x, y in points))
        if share:
            ax.set_ylim(0, min(1.0, max(0.1, top * 1.15)))
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        else:
            ax.set_ylim(0, top * 1.15 or 1)
        ax.set_xlim(0, (starts[-1] + runs[-1]["steps"][-1]["step"]) * 1.04)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=6))
        _mark_stages(ax, starts)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("GRPO step")
    fig.tight_layout()
    _smooth_note(fig, runs)
    _save(fig, out, "grpo_health")
    return True


def grpo_eval_rows(d: Row) -> list[tuple[int, str, Row]]:
    """(step over both stages, name, tracking eval); step 0 = the SFT model."""
    rows: list[tuple[int, str, Row]] = []
    start = (d.get("grpo") or {}).get("start_eval")
    if start:
        rows.append((0, "SFT", start))
    runs = _grpo_runs(d)
    for i, (run, offset) in enumerate(zip(runs, _stage_starts(runs), strict=True)):
        for e in run.get("evals") or []:
            rows.append((offset + e["step"], f"stage {i + 1}, step {e['step']}", e))
    return rows


def grpo_tracking(d: Row) -> list[tuple[int, str, Row]]:
    """(step over both stages, name, scores); step 0 = the SFT model."""
    start = (d.get("grpo") or {}).get("start_tracking")
    rows = [(0, "SFT", start["benches"])] if start else []
    runs = _grpo_runs(d)
    for i, (run, offset) in enumerate(zip(runs, _stage_starts(runs), strict=True)):
        for r in run.get("tracking") or []:
            name = f"GRPO stage {i + 1}, step {r['step']}"
            rows.append((offset + r["step"], name, r["benches"]))
    return rows


def fig_grpo_eval(d: Row, out: Path) -> bool:
    """The small test sets during GRPO, from the SFT model on."""
    tracked = grpo_tracking(d)
    if any(x > 0 for x, _n, _b in tracked):
        fig, panels = _tracking_panels([(x, b) for x, _n, b in tracked])
        for ax in panels:
            _mark_stages(ax, _stage_starts(_grpo_runs(d)))
            ax.set_xlabel("GRPO step (0 = SFT)")
        _tracking_note(fig)
        _save(fig, out, "grpo_eval")
        return True
    rows = grpo_eval_rows(d)
    if not any(x > 0 for x, _n, _e in rows):
        return False
    starts = _stage_starts(_grpo_runs(d))
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.6))
    hi = max(x for x, _n, _e in rows)
    for ax, (key, title) in zip(axes, EVAL_PANELS, strict=True):
        points = [(x, e[key]) for x, _n, e in rows if e.get(key) is not None]
        if points:
            ax.plot(
                [p[0] for p in points],
                [p[1] for p in points],
                color=SLOTS[0],
                linewidth=2,
                marker="o",
                markersize=6,
                markeredgecolor="white",
                markeredgewidth=1.2,
            )
            for x, y in dict.fromkeys((points[0], points[-1])):
                ax.annotate(
                    f"{y:.2f}",
                    (x, y),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.5,
                    color=INK,
                )
        ax.set_ylim(0, 1)
        ax.set_xlim(-0.06 * hi, hi * 1.08)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=6))
        _mark_stages(ax, starts)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("GRPO step (0 = SFT model)")
    fig.tight_layout()
    _save(fig, out, "grpo_eval")
    return True


# DR-Tulu paper, Table 1 and Table 2 (their judges, their search tools):
# Qwen3-8B + their search, DR-Tulu-8B (SFT), DR-Tulu-8B (RL).
DRTULU_PAPER: dict[str, tuple[float, float, float]] = {
    "sqav2": (57.2, 72.3, 88.3),
    "healthbench": (5.9, 38.1, 52.8),
    "research_qa": (46.3, 68.5, 75.7),
    "simpleqa": (70.5, 75.5, 75.9),
}
GROWTH_ORDER = ["healthbench", "research_qa", "sqav2", "simpleqa", "frames"]


def our_steps(models: Row) -> list[str | None]:
    """Our base, SFT and final GRPO labels (the last GRPO label = last stage)."""
    out: list[str | None] = []
    for kind in ("base", "sft", "grpo"):
        labels = sorted(m for m in models if m.split("-")[0] == kind and not between(m))
        out.append(labels[-1] if labels else None)
    return out


def fig_growth(d: Row, out: Path) -> bool:
    """Points gained since the base model, ours next to DR-Tulu's. Gains, not
    scores: judge, tools and starting points differ between the two systems."""
    models = d.get("final", {}).get("models") or {}
    steps = our_steps(models)
    if steps[0] is None:
        return False
    fig, axes = plt.subplots(1, len(GROWTH_ORDER), figsize=(8.4, 2.7), sharey=True)
    ours_color, theirs_color = INK, SLOTS[3]
    pending = False
    for ax, bench in zip(axes, GROWTH_ORDER, strict=True):
        ax.axhline(0, color=INK2, linewidth=0.8)
        paper = DRTULU_PAPER.get(bench)
        if paper:
            ys = [v - paper[0] for v in paper]
            ax.plot(range(3), ys, color=theirs_color, linewidth=2, marker="o", ms=5)
            for x, y in list(enumerate(ys))[1:]:
                ax.annotate(
                    f"+{y:.0f}",
                    (x, y),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.5,
                    color=INK2,
                )
        got = [
            (x, 100 * models[m][bench]["headline"])
            for x, m in enumerate(steps)
            if m and (models[m].get(bench) or {}).get("headline") is not None
        ]
        if got and got[0][0] == 0:
            base = got[0][1]
            xs, ys = [x for x, _ in got], [y - base for _, y in got]
            ax.plot(xs, ys, color=ours_color, linewidth=2, marker="s", ms=5)
            for x, y in list(zip(xs, ys, strict=True))[1:]:
                ax.annotate(
                    f"{y:+.0f}",
                    (x, y),
                    xytext=(0, -13),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.5,
                    color=INK,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4},
                )
            pending = pending or len(got) < 3
        ax.set_xlim(-0.3, 2.35)
        ax.set_xticks(range(3), ["base", "SFT", "RL"])
        ax.grid(axis="x", visible=False)
        title = BENCH_NAME[bench].split(" (")[0]
        ax.set_title(title if paper else f"{title}\n(only ours)")
    axes[0].set_ylabel("points gained since base")
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(min(lo, -6), hi + 6)
    ours_name = "ours (three agents)" + (": SFT / RL pending" if pending else "")
    fig.legend(
        handles=[
            Line2D([], [], color=ours_color, marker="s", linewidth=2, label=ours_name),
            Line2D(
                [],
                [],
                color=theirs_color,
                marker="o",
                linewidth=2,
                label="DR-Tulu-8B (one agent), numbers from their paper",
            ),
        ],
        loc="lower left",
        bbox_to_anchor=(0.04, -0.1),
        ncol=2,
        fontsize=8,
    )
    fig.tight_layout()
    _save(fig, out, "final_growth")
    return True


TOOL_NAME = {
    "wikipedia_search": "Wikipedia",
    "semantic_scholar_search": "Semantic Scholar",
    "pubmed_search": "PubMed",
    "fetch_page": "open a page",
}


def fig_final_tool_mix(d: Row, out: Path) -> bool:
    """Which tools each of our models uses on each benchmark (cf. DR-Tulu Fig. 30)."""
    models = d.get("final", {}).get("models") or {}
    order = model_order(list(models))
    rows: list[tuple[float, str, str, Row]] = []
    ticks: list[tuple[float, str]] = []
    y = 0.0
    for bench in FINAL_BENCHES:
        have = [
            (m, tools)
            for m in order
            if (tools := ((models[m].get(bench) or {}).get("usage") or {}).get("tools"))
        ]
        for m, tools in have:
            rows.append((y, m, bench, tools))
            name = BENCH_NAME[bench].split(" (")[0]
            ticks.append((y, f"{name} - {model_name(m)}"))
            y += 1.0
        y += 0.5 if have else 0.0  # a gap between the benchmarks
    if not rows:
        return False
    fig, ax = plt.subplots(figsize=(8.4, 0.34 * y + 1.2))
    left = dict.fromkeys((r[0] for r in rows), 0.0)
    for i, (tool, name) in enumerate(TOOL_NAME.items()):
        shares = [t.get(tool, 0) / sum(t.values()) for *_, t in rows]
        ys = [r[0] for r in rows]
        ax.barh(
            ys,
            shares,
            left=[left[v] for v in ys],
            color=SLOTS[i],
            edgecolor="white",
            linewidth=1.5,
            height=0.72,
            label=name,
        )
        for v, share in zip(ys, shares, strict=True):
            if share >= 0.05:
                ax.text(
                    left[v] + share / 2,
                    v,
                    f"{share:.0%}",
                    ha="center",
                    va="center",
                    color="#0b0b0b" if SLOTS[i] == SLOTS[3] else "white",
                    fontsize=7.5,
                )
            left[v] += share
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", visible=False)
    ax.set_title("Which tools the Browser uses (share of all tool calls)")
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.08), fontsize=8)
    _save(fig, out, "final_tool_mix")
    return True


def usage_table_md(models: Row) -> list[str]:
    """Tool calls, tokens and answer length per question (cf. DR-Tulu Table 12)."""
    rows = []
    for bench in FINAL_BENCHES:
        for m in model_order(list(models)):
            cell = models[m].get(bench) or {}
            u = cell.get("usage") or {}
            if not u:
                continue
            links = (cell.get("breakdown") or {}).get("citations_mean")
            rows.append(
                _md(
                    [
                        BENCH_NAME[bench].split(" (")[0],
                        model_name(m),
                        _f(u.get("tool_calls"), "{:.1f}"),
                        _f(u.get("model_calls"), "{:.1f}"),
                        _f(u.get("tokens_written"), "{:,.0f}"),
                        _f(u.get("tokens_read"), "{:,.0f}"),
                        _f(u.get("answer_chars"), "{:,.0f}"),
                        _f(links, "{:.1f}"),
                    ]
                )
            )
    if not rows:
        return []
    head = [
        "benchmark",
        "model",
        "tool calls",
        "model calls",
        "tokens written",
        "tokens read",
        "answer, characters",
        "citations",
    ]
    return [
        "### Tool calls, tokens and answer length",
        "",
        "Mean per question. Written tokens include the thinking. DR-Tulu did not "
        "publish tokens; its answers are counted with their citation tags. "
        "Citations: counted only on SQAv2.",
        "",
        _md(head),
        _md(["---"] * len(head)),
        *rows,
        "",
    ]


RQA_RAMP = {  # ordinal: one hue, light to dark
    "Not at all": "#84b9f3",
    "Barely": "#519ced",
    "Moderately": "#257de0",
    "Mostly": "#1b64be",
    "Completely": "#0e3d7e",
}


def fig_final_long_details(d: Row, out: Path) -> bool:
    """The long-answer benchmarks in detail (short ones: fig_final_short_outcomes)."""
    models = d.get("final", {}).get("models") or {}

    def part(model: str, bench: str) -> Row:
        return (models[model].get(bench) or {}).get("breakdown") or {}

    order = model_order(list(models))
    rqa = [m for m in order if part(m, "research_qa").get("rubric_levels")]
    if not rqa:
        return False
    fig, grid = plt.subplot_mosaic(  # page width: the text stays readable in print
        [["rqa", "rqa"], ["hb", "sqa"]],
        figsize=(8.4, 5.4),
        gridspec_kw={"height_ratios": [1, 1.35]},
    )
    axes = [grid["rqa"], grid["hb"], grid["sqa"]]
    ax = axes[0]
    left = [0.0] * len(rqa)
    for level, color in RQA_RAMP.items():
        vals = [part(m, "research_qa")["rubric_levels"].get(level) or 0.0 for m in rqa]
        ax.barh(
            [model_name(m).replace(" (published answers)", "") for m in rqa],
            vals,
            left=left,
            color=color,
            edgecolor="white",
            linewidth=1.5,
            height=0.6,
            label=level.lower(),
        )
        for j, v in enumerate(vals):
            if v >= 0.04:
                ink = INK if level in ("Not at all", "Barely") else "white"
                x = left[j] + v / 2
                ax.text(x, j, f"{v:.0%}", ha="center", va="center", color=ink, size=7.5)
        left = [a + b for a, b in zip(left, vals, strict=True)]
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_title("ResearchQA: how well each rubric is covered")
    ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(-0.01, -0.16), fontsize=8)
    panels = [
        (
            axes[1],
            "healthbench",
            "HealthBench: criteria met",
            [
                ("wanted_met", "wanted\n(higher = better)"),
                ("unwanted_met", "unwanted\n(lower = better)"),
            ],
        ),
        (
            axes[2],
            "sqav2",
            "SQAv2: the four parts",
            [
                ("ingredient_recall", "content"),
                ("answer_precision", "precision"),
                ("citation_precision", "citation\nprecision"),
                ("citation_recall", "citation\nrecall"),
            ],
        ),
    ]
    shown: list[str] = []
    for ax, bench, title, keys in panels:
        have = [m for m in order if part(m, bench).get(keys[0][0]) is not None]
        shown += [m for m in have if m not in shown]
        height = 0.8 / max(len(have), 1)
        for i, m in enumerate(have):
            y = [j + (i - (len(have) - 1) / 2) * height for j in range(len(keys))]
            vals = [part(m, bench).get(k) or 0.0 for k, _ in keys]
            ax.barh(
                y,
                vals,
                height=height,
                color=model_color(m),
                edgecolor="white",
                linewidth=1.5,
            )
            for yy, v in zip(y, vals, strict=True):
                ax.text(v + 0.01, yy, f"{v:.0%}", va="center", color=INK, fontsize=7.5)
        ax.set_yticks(range(len(keys)), [name for _, name in keys])
        ax.set_xlim(0, 1.1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.invert_yaxis()
        ax.set_title(title)
    for ax in axes:
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="y", visible=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=2)
    fig.legend(
        handles=[
            Line2D([], [], color=model_color(m), linewidth=6, label=model_name(m))
            for m in order
            if m in shown
        ],
        ncol=4,
        loc="lower left",
        bbox_to_anchor=(0.02, 0.0),
        fontsize=8,
    )
    _save(fig, out, "final_long_details")
    return True


def grpo_tables_md(d: Row) -> list[str]:
    runs = _grpo_runs(d)
    if not runs:
        return []
    out = [
        "## GRPO training",
        "",
        "Reward: mean of the first tenth of the steps -> mean of the last tenth. "
        "Hours: update steps only, without start-up and waiting for a job.",
        "",
        _md(
            [
                "run",
                "steps",
                "questions",
                "answers",
                "reward, short",
                "reward, long",
                "equal rewards",
                "not used",
                "s / step (median)",
                "hours",
                "judge, USD",
            ]
        ),
        _md(["---"] * 11),
    ]

    def change(pair: Sequence[float | None]) -> str:
        return "-" if pair[0] is None else f"{_f(pair[0])} -> {_f(pair[1])}"

    for run in runs:
        s = run["summary"]
        out.append(
            _md(
                [
                    run["run"],
                    f"{s['steps']} / {run.get('max_steps') or '?'}",
                    _f(s["questions"]),
                    _f(s["answers"]),
                    change(s["reward_short"]),
                    change(s["reward_long"]),
                    _f(s["no_signal"], "{:.1%}"),
                    _f(s["lost"], "{:.1%}"),
                    _f(s["step_s_median"], "{:.0f}"),
                    _f(s["hours"], "{:.1f}"),
                    _f(s["judge_usd"], "{:.2f}"),
                ]
            )
        )
    out.append("")
    rows = grpo_eval_rows(d)
    if any(x > 0 for x, _n, _e in rows):
        out += [
            "### Small test sets during GRPO (not final results)",
            "",
            _md(["model", "FRAMES 100", "ResearchQA 100", "in-domain short"]),
            _md(["---"] * 4),
        ]
        for _x, name, e in rows:
            out.append(_md([name, *(_f(e.get(k)) for k, _t in EVAL_PANELS)]))
        out.append("")
    return out


def tracking_tables_md(d: Row) -> list[str]:
    rows = []
    for r in d.get("tracking") or []:
        epoch = "" if r.get("epoch") is None else f", epoch {r['epoch']:.0f}"
        name = "Base" if r["step"] == 0 else f"SFT step {r['step']}{epoch}"
        rows.append((name, r["benches"]))
    rows += [(name, b) for x, name, b in grpo_tracking(d) if x > 0]
    if not rows:
        return []
    out = [
        "## Small tests during training",
        "",
        "100 questions per benchmark, the same for every model. Not the final results.",
        "",
        _md(["model", *(bench_name(b) for b in FINAL_BENCHES), "mean"]),
        _md(["---"] * (len(FINAL_BENCHES) + 2)),
    ]
    for name, benches in rows:
        scores = [(benches.get(b) or {}).get("score") for b in FINAL_BENCHES]
        done = [s for s in scores if s is not None]
        mean = sum(done) / len(done) if len(done) == len(scores) else None
        out.append(_md([name, *(_score100(s) for s in scores), _score100(mean)]))
    return [*out, ""]


WITH_EXAMPLE = {
    "eval_by_checkpoint",
    "grpo_reward",
    "grpo_rubrics",
    "grpo_health",
    "grpo_eval",
}
FIGURES: list[tuple[str, Callable[[Row, Path], bool]]] = [
    ("data_filter_by_source", fig_filter_by_source),
    ("data_record_rejects", fig_record_rejects),
    ("data_tokens_by_role", fig_tokens_by_role),
    ("train_loss", fig_loss),
    ("eval_by_checkpoint", fig_eval),
    ("eval_usage", fig_usage),
    ("eval_tool_mix", fig_tool_mix),
    ("grpo_reward", fig_grpo_reward),
    ("grpo_rubrics", fig_grpo_rubrics),
    ("grpo_health", fig_grpo_health),
    ("grpo_eval", fig_grpo_eval),
    ("final_headline", fig_final_headline),
    ("final_short_outcomes", fig_final_short_outcomes),
    ("final_long_details", fig_final_long_details),
    ("final_tool_mix", fig_final_tool_mix),
    ("final_growth", fig_growth),
]


def example_data() -> Row:
    """Made-up numbers in the shape of the real ones: how the plots of the GRPO
    runs and of the small tests will look. The same curve in every panel."""
    rng = random.Random(0)

    def tests(steps: Sequence[int], scores: Sequence[float]) -> list[Row]:
        rows = []
        for step, y in zip(steps, scores, strict=True):
            one = {"score": y, "n": 100, "ci95": [y - 0.08, y + 0.08]}
            benches = dict.fromkeys(FINAL_BENCHES, one)
            rows.append({"step": step, "epoch": None, "benches": benches})
        return rows

    def run(name: str, stage: str, n: int, kinds: Sequence[str]) -> Row:
        steps = []
        for i in range(1, n + 1):
            up = 0.3 + 0.35 * (1 - math.exp(-3 * i / n))
            row: Row = {"no_signal": 0.35 - 0.15 * i / n, "lost": 0.05}
            row["turns"] = 6 + i / n
            for shift, kind in enumerate(kinds):
                row[kind] = up - 0.1 * shift
            noisy = {k: v + rng.gauss(0, 0.05 * v) for k, v in row.items()}
            steps.append({**noisy, "step": i})
        return {"run": name, "stage": stage, "max_steps": n, "steps": steps}

    first = run("stage 1", "stage1", 100, ["reward_short"])
    long = ["reward_short", "reward_long", "rubrics_fixed", "rubrics_new"]
    second = run("stage 2", "stage2", 500, long)
    first["tracking"] = tests([100], [0.5])
    second["tracking"] = tests([250, 500], [0.55, 0.6])
    start = tests([0], [0.45])[0]
    return {
        "tracking": tests([0, 53, 159, 265], [0.3, 0.38, 0.43, 0.45]),
        "grpo": {"start_tracking": start, "runs": [first, second]},
    }


def draw_examples(missing: Sequence[str], out: Path) -> list[str]:
    """Example plots for figures without data; the real plot replaces its example."""
    folder = out / EXAMPLES
    folder.mkdir(exist_ok=True)
    data = example_data()
    drawn = []
    for name, fn in FIGURES:
        if name not in WITH_EXAMPLE:
            continue
        if name in missing and fn(data, folder):
            drawn.append(name)
        else:
            (folder / f"{name}.png").unlink(missing_ok=True)
    return drawn


def main(argv: Sequence[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    data = json.loads(Path(argv[0]).read_text())
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    made: list[str] = []
    skipped: list[str] = []
    for name, fn in FIGURES:
        (made if fn(data, out) else skipped).append(name)
    examples = draw_examples(skipped, out)
    (out / "tables.md").write_text(tables_md(data))
    summary = {"made": made, "skipped_no_data_yet": skipped, "examples": examples}
    print(json.dumps({**summary, "out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
