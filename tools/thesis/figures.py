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
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

Row = dict[str, Any]

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
OTHER = "#b3b3b3"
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
    keys = [*REASONS, "other"]
    left = [0.0] * len(rows)
    for i, key in enumerate(keys):
        vals = []
        for r in rows:
            n = r["questions"] or 1
            if key == "other":
                known = sum(r.get(f"reason/{k}", 0) for k in REASONS)
                vals.append((n - known) / n)
            else:
                vals.append(r.get(f"reason/{key}", 0) / n)
        color = SLOTS[i] if key != "other" else OTHER
        ax.barh(
            [r["source"] for r in rows],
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
    ax.set_title("Filter verdict per question, by source")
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
    for role in ("browser", "synthesizer"):
        vals = [c.get(role, 0) for _, c in items]
        ax.barh(
            [k for k, _ in items],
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
    ax.set_xlabel("records")
    ax.set_title("Record-level rejects (counts)")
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
            f"  p50 {q['p50']:,.0f} · p90 {q['p90']:,.0f} · p99 {q['p99']:,.0f} · "
            f"max {q['max']:,.0f}",
            va="center",
            color=INK2,
            fontsize=7.5,
        )
    ax.set_yticks(range(len(roles)), roles)
    ax.set_xlim(0, max(tbr[r]["p99"] for r in roles) * 2.1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("tokens per training row (dot p50, tick p90, line to p99)")
    ax.set_title("Training-row length by role")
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
    if spe:
        for ax in (a1, a2):
            for e in range(1, int(float(plan.get("PLAN_EPOCHS", 5))) + 1):
                x = e * int(spe)
                if x <= int(plan.get("PLAN_TOTAL_STEPS", 0) or max(steps)) * 1.05:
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


def fig_eval(d: Row, out: Path) -> bool:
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
    data = d.get("data", {})
    if data.get("by_source"):
        out += [
            "## SFT data by source (cf. DR-Tulu Table 8)",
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


def _missing_cell(label: str, bench: str) -> str:
    return "n/a" if bench in UNAVAILABLE_BENCHES.get(label, frozenset()) else "pending"


def model_order(labels: Sequence[str]) -> list[str]:
    """base, SFT, GRPO, (others), DR-Tulu published, teacher -- thesis order."""
    rank = {"base": 0, "sft": 1, "grpo": 2, "teacher": 9}
    return sorted(
        labels,
        key=lambda m: (8 if m == DRTULU_LABEL else rank.get(m.split("-")[0], 5), m),
    )


def model_name(label: str) -> str:
    if label == DRTULU_LABEL:
        return DRTULU_DISPLAY_NAME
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
            -0.06,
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
            "ResearchQA.",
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
            agree_txt = _f(ag.get("agreement"))
            if ag.get("cohen_kappa") is not None:
                agree_txt = f"{agree_txt} (kappa={_f(ag.get('cohen_kappa'))})"
            out.append(
                _md(
                    [
                        model_name(m),
                        b,
                        ag["n"],
                        _f(ag.get("our_mean")),
                        _f(ag.get("their_mean")),
                        _f(ag.get("mean_diff"), "{:+.4f}"),
                        _f(ag.get("mae")),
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
                    "wins: only model / only base (short); "
                    "better / worse by 0.05 (long)",
                ]
            ),
            _md(["---"] * 7),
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
                            b,
                            p["n"],
                            _f(p["model_mean"]),
                            _f(p["base_mean"]),
                            _f(p["diff"], "{:+.3f}"),
                            wl,
                        ]
                    )
                )
    out.append("")
    return out


FIGURES: list[tuple[str, Callable[[Row, Path], bool]]] = [
    ("data_filter_by_source", fig_filter_by_source),
    ("data_record_rejects", fig_record_rejects),
    ("data_tokens_by_role", fig_tokens_by_role),
    ("train_loss", fig_loss),
    ("eval_by_checkpoint", fig_eval),
    ("eval_usage", fig_usage),
    ("eval_tool_mix", fig_tool_mix),
    ("final_headline", fig_final_headline),
    ("final_short_outcomes", fig_final_short_outcomes),
]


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
    (out / "tables.md").write_text(tables_md(data))
    print(json.dumps({"made": made, "skipped_no_data_yet": skipped, "out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
