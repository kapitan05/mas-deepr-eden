# /// script
# requires-python = ">=3.12"
# dependencies = ["markdown>=3.7"]
# ///
"""The list of all thesis figures and tables, with the figures and tables inside
and links to the raw data. Writes the same content twice:

    figure-plan.md    for GitHub and editors
    figure-plan.html  one file, open it in a browser (images are inside)

    uv run tools/thesis/figure_plan.py runs/thesis/thesis_data-X.json \
        docs/thesis/figures/X docs/thesis/oleksii

Tables with numbers are copied from tables.md and the notes, never typed here.
"""

import base64
import hashlib
import json
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import markdown  # type: ignore[import-untyped]

Row = dict[str, Any]
Link = tuple[str, str]

HF = "https://huggingface.co/datasets/razantsaumaksim/mas-deepr-eden-runs"
WANDB = "https://wandb.ai/kapitanushka05-warsaw-university-of-technology/mas-deepr-eden"
DRTULU_HF = "https://huggingface.co/rl-research/DR-Tulu-8B-results"
PAPER: Link = ("DR-Tulu paper", "https://arxiv.org/abs/2511.19399")
TOOLS_CODE = (
    "https://github.com/kapitan05/mas-deepr/tree/"
    "5752f7067ef455ced140ae929ed66b1fbf2f4704/src/mas_deepr/mcp_backend"
)
TOOLS_TABLE = """\
| Tool | Source | Returns | Same type in DR-Tulu |
|---|---|---|---|
| `wikipedia_search` | Wikipedia API | titles, links, short excerpts | - |
| `semantic_scholar_search` | Semantic Scholar, OpenAlex when it fails | \
passages from papers (OpenAlex: abstracts) | paper search |
| `pubmed_search` | PubMed API | abstracts | - |
| `fetch_page` | any link, opened with Crawl4AI | \
page text, at most 5,000 characters | web browse |
| not used | - | - | Google search |"""
CACHE = Path("runs/thesis/cache")
STATE = Path("runs/thesis/figure-plan.sha256")  # the text written last
GEN = "gen/v3-think"
BENCHES = {
    "frames": "FRAMES",
    "simpleqa": "SimpleQA",
    "research_qa": "ResearchQA",
    "healthbench": "HealthBench",
    "sqav2": "SQAv2",
}
MODELS = {
    "base-qwen3-8b-think": "Base Qwen3-8B",
    "teacher-qwen3-235b-think": "Teacher Qwen3-235B",
    "dr-tulu-8b-published": "DR-Tulu-8B, our judge",
}
THEIR_GRADES: list[Link] = [
    (
        f"their grades, {name}",
        f"{DRTULU_HF}/blob/main/{run}-final_run-reader-max-tool-calls-10-s2"
        "_eval_results.json",
    )
    for name, run in (
        ("SimpleQA", "25505-simpleqa"),
        ("ResearchQA", "25505-researchqa"),
        ("HealthBench", "15008-healthbench"),
    )
]

CSS = """
body { font: 15px/1.5 -apple-system, "Segoe UI", Arial, sans-serif; color: #191919;
  max-width: 980px; margin: 32px auto; padding: 0 20px; background: #fff; }
h1 { font-size: 28px; } h2 { font-size: 22px; border-bottom: 2px solid #191919;
  margin-top: 48px; } h3 { font-size: 17px; margin: 36px 0 6px; }
img { max-width: 100%; max-height: 560px; display: block; margin: 8px 0; }
table { border-collapse: collapse; font-size: 13px; margin: 8px 0; display: block;
  overflow-x: auto; } th, td { border-bottom: 1px solid #ddd; padding: 5px 9px;
  text-align: left; vertical-align: top; } th { border-bottom: 2px solid #191919; }
a { color: #1b64be; } @media print { h3, img, table { break-inside: avoid; } }
"""


@dataclass
class Item:
    place: str
    title: str
    state: str
    body: str = ""
    links: Sequence[Link] = ()


def _text(path: Path) -> str:
    """A note that is not in the repo leaves its table empty, nothing breaks."""
    return path.read_text(encoding="utf-8") if path.exists() else ""


class Plan:
    def __init__(self, data: Row, figs: Path, out: Path) -> None:
        self.data, self.figs, self.out = data, figs, out
        self.models: Row = data["final"]["models"]
        kinds = self.kinds()
        missing = [k.upper() for k in ("sft", "grpo") if k not in kinds]
        self.results = "ready" + (
            f", except {' and '.join(missing)}: no results yet" if missing else ""
        )

    def kinds(self) -> set[str]:
        """Models with final results; sft-...-e1 is only a step on the way."""
        return {m.split("-")[0] for m in self.models if not re.search(r"-e\d+$", m)}

    def rel(self, path: Path) -> str:
        return os.path.relpath(path, self.out)

    def local(self, name: str, path: str) -> Link:
        return f"{name} (local)", self.rel(CACHE / path)

    def image(self, name: str) -> str:
        for path in (self.figs / f"{name}.png", self.figs / "examples" / f"{name}.png"):
            if path.exists():
                return f"![{name}]({self.rel(path)})"
        return ""

    def diagram(self, name: str) -> str:
        path = self.out / "diagrams" / f"{name}.png"
        return f"![{name}]({self.rel(path)})" if path.exists() else ""

    def table(self, path: Path, heading: str) -> str:
        """The first table below the heading that starts with ``heading``."""
        lines = _text(path).splitlines()
        start = next((i for i, x in enumerate(lines) if x.startswith(heading)), None)
        if start is None:
            print(f"no heading {heading!r} in {path}")
            return ""
        table: list[str] = []
        for line in lines[start + 1 :]:
            if line.startswith("|"):
                table.append(line)
            elif table or line.startswith("#"):
                break
        return "\n".join(table)

    def generated(self, heading: str) -> str:
        return self.table(self.figs / "tables.md", heading)

    def main_results(self) -> str:
        lines = self.generated("## Final benchmarks").splitlines()
        columns = len(BENCHES)
        kinds = self.kinds()
        ours = [i for i, x in enumerate(lines) if x.startswith(("| Base", "| SFT"))]
        cut = max(ours, default=1) + 1
        rows = [
            f"| {name} |" + " pending |" * columns
            for kind, name in (("sft", "+ SFT"), ("grpo", "+ GRPO (final)"))
            if kind not in kinds
        ]
        return "\n".join([*lines[:cut], *rows, *lines[cut:]])

    def raw_scores(self) -> str:
        """Model x benchmark: links to the files with the score of every question."""
        head = ["", *BENCHES.values(), "W&B"]
        out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for label, name in self.model_names().items():
            cells = []
            for bench in BENCHES:
                path = f"eval_final/{label}/{bench}"
                if not (CACHE / path / "per_question.jsonl").exists():
                    none = label == "dr-tulu-8b-published" and bench == "frames"
                    cells.append("not published" if none else "pending")
                    continue
                here = self.rel(CACHE / path / "per_question.jsonl")
                cells.append(f"[HF]({HF}/tree/main/{path}), [local]({here})")
            cells.append(f"[run]({WANDB}/runs/eval-final-{label})")
            out.append(f"| {name} | " + " | ".join(cells) + " |")
        return "\n".join(out)

    def model_names(self) -> dict[str, str]:
        trained = {
            m: f"+ {m.split('-')[0].upper()}"
            + (f", epoch {e[1]}" if (e := re.search(r"-e(\d+)$", m)) else "")
            for m in sorted(
                self.models,
                key=lambda m: ("grpo" in m, not re.search(r"-e\d+$", m), m),
            )
            if m not in MODELS
        }
        first, *rest = MODELS
        return {
            first: MODELS[first],
            **trained,
            **{m: MODELS[m] for m in rest},
        }

    def items(self) -> tuple[list[Item], list[Item]]:
        notes, scores = (
            self.out,
            (
                'table "Raw scores" at the end of this page',
                "#raw-scores",
            ),
        )
        training = self.data["training"]
        done = (training.get("global_step") or 0) >= (training.get("max_steps") or 1)
        questions = [
            ("every question (HF)", f"{HF}/blob/main/{GEN}/every-question.csv"),
            self.local("every question", f"{GEN}/every-question.csv"),
        ]
        counts = [
            ("counts (HF)", f"{HF}/blob/main/{GEN}/report/filter_report.json"),
            self.local("counts", f"{GEN}/report/filter_report.json"),
        ]
        stats = "data/sft-8b-think/dataset_stats.json"
        run = f"{WANDB}/runs/sft-qwen3-8b-think-68082623-967a17"

        def pending(name: str) -> str:
            if (self.figs / f"{name}.png").exists():
                return "ready"
            what = "test results" if name == "eval_by_checkpoint" else "GRPO"
            return f"pending until {what}. The plot is an example with made-up numbers"

        main = [
            Item("Chapter 4", "Diagram: three agents", "ready", self.diagram("agents")),
            Item(
                "Chapter 4",
                "Table: tools of the Browser",
                "ready",
                TOOLS_TABLE,
                [("code of the tools", TOOLS_CODE)],
            ),
            Item(
                "Chapter 5", "Diagram: full pipeline", "ready", self.diagram("pipeline")
            ),
            Item(
                "Chapter 5",
                "Plot: filter result by source",
                "ready",
                self.image("data_filter_by_source"),
                [*questions, *counts],
            ),
            Item(
                "Chapter 5",
                "Table: SFT data before and after the filter",
                "ready",
                self.generated("## SFT data before and after"),
                [
                    ("counts (HF)", f"{HF}/blob/main/{GEN}/filtered.stats.json"),
                    self.local("counts", f"{GEN}/filtered.stats.json"),
                    ("teacher runs (HF)", f"{HF}/tree/main/{GEN}"),
                    ("extra long questions (HF)", f"{HF}/tree/main/{GEN}-restlong"),
                    ("final training set (HF)", f"{HF}/tree/main/data/sft-8b-think"),
                ],
            ),
            Item(
                "Chapter 5",
                "Plot: SFT training and validation loss",
                "ready" if done else "SFT is running",
                self.image("train_loss"),
                [
                    ("live curves (W&B)", run),
                    self.local("log", "sft/qwen3-8b-think/trainer_log.jsonl"),
                ],
            ),
            Item(
                "Chapter 5",
                "Diagram: GRPO on two nodes",
                "ready",
                self.diagram("grpo-nodes"),
            ),
            Item(
                "Chapter 5",
                "Plot: GRPO reward by step",
                pending("grpo_reward"),
                self.image("grpo_reward"),
            ),
            Item(
                "Chapter 6",
                "Table: the five benchmarks",
                "ready",
                self.table(notes.parent / "facts.md", "## 9. Benchmarks"),
                [
                    (
                        "FRAMES",
                        "https://huggingface.co/datasets/google/frames-benchmark",
                    ),
                    (
                        "SimpleQA",
                        "https://openaipublic.blob.core.windows.net/simple-evals/"
                        "simple_qa_test_set.csv",
                    ),
                    (
                        "ResearchQA",
                        "https://huggingface.co/datasets/rl-research/"
                        "researchqa_official_subset_ids",
                    ),
                    (
                        "HealthBench",
                        "https://huggingface.co/datasets/openai/healthbench",
                    ),
                    (
                        "SQAv2 (restricted)",
                        "https://huggingface.co/datasets/allenai/asta-bench",
                    ),
                ],
            ),
            Item(
                "Chapter 6",
                "Table: benchmark judge (gpt-oss-120b) against DR-Tulu's judges",
                "ready",
                self.generated("### Judge agreement"),
                [scores, *THEIR_GRADES],
            ),
            Item(
                "Chapter 7",
                "Table: main results",
                self.results,
                self.main_results(),
                [scores],
            ),
            Item(
                "Chapter 7",
                "Plot: growth from base to SFT to RL, next to DR-Tulu",
                self.results,
                self.image("final_growth"),
                [scores, (f"{PAPER[0]}, Tables 1 and 2", PAPER[1])],
            ),
            Item(
                "Chapter 7",
                "Table: gain over the base model",
                self.results,
                self.generated("### Paired vs"),
                [scores],
            ),
            Item(
                "Chapter 7",
                "Table: tool calls, tokens and answer length",
                self.results,
                self.generated("### Tool calls, tokens"),
                [scores],
            ),
        ]
        appendix = [
            Item(
                "",
                "Plot: short answers in detail",
                self.results,
                self.image("final_short_outcomes"),
                [scores],
            ),
            Item(
                "",
                "Plot: long answers in detail",
                self.results,
                self.image("final_long_details"),
                [scores],
            ),
            Item(
                "",
                "Plot: which tools are used per benchmark",
                self.results,
                self.image("final_tool_mix"),
                [scores],
            ),
            Item(
                "",
                "Table: 95% intervals",
                self.results,
                self.generated("### 95% intervals"),
                [scores],
            ),
            Item(
                "",
                "Table: SFT data by source",
                "ready",
                self.generated("## SFT data by source"),
                questions,
            ),
            Item(
                "",
                "Plot: why rows were dropped",
                "ready",
                self.image("data_record_rejects"),
                counts,
            ),
            Item(
                "",
                "Plot: row length by agent",
                "ready",
                self.image("data_tokens_by_role"),
                [
                    ("training set numbers (HF)", f"{HF}/blob/main/{stats}"),
                    self.local("training set numbers", stats),
                ],
            ),
            Item(
                "",
                "Plot: small tests during SFT",
                pending("eval_by_checkpoint"),
                self.image("eval_by_checkpoint"),
                [
                    ("scores (W&B)", f"{run}-eval"),
                    self.local("scores of every question", "sft/qwen3-8b-think/evals"),
                ]
                if pending("eval_by_checkpoint") == "ready"
                else (),
            ),
            *(
                Item("", f"Plot: GRPO, {what}", pending(name), self.image(name))
                for name, what in (
                    ("grpo_rubrics", "score on fixed and new rubrics"),
                    ("grpo_health", "questions without signal, lost answers"),
                    ("grpo_eval", "small tests during training"),
                )
            ),
            Item(
                "",
                "Table: SFT settings",
                "ready",
                self.table(notes / "settings.md", "## SFT"),
                [("all settings", "settings.md")],
            ),
            Item(
                "",
                "Table: GRPO settings",
                "may change until GRPO starts",
                self.table(notes / "settings.md", "## GRPO (may"),
                [("all settings", "settings.md")],
            ),
            Item(
                "",
                "Table: how we chose the GRPO judge (Gemini)",
                "ready",
                self.table(notes / "judge-test.md", "# Test"),
                [
                    ("description", "judge-test.md"),
                    ("our test (HF)", f"{HF}/tree/main/judge-test"),
                    THEIR_GRADES[1],
                ],
            ),
            Item(
                "",
                "Text: prompts of the three agents",
                "ready",
                "",
                [("prompts", "prompts.md")],
            ),
            Item(
                "",
                "Text: example runs",
                "not chosen yet",
                "",
                [
                    (
                        "sample of teacher runs (local)",
                        self.rel(Path("runs/thesis/traces.html")),
                    ),
                    ("all teacher runs (HF)", f"{HF}/tree/main/{GEN}"),
                ],
            ),
        ]
        return main, appendix

    def markdown(self) -> str:
        main, appendix = self.items()
        out = [
            "# Figures and tables",
            "",
            "- **HF** = our private Hugging Face repo.",
            "- **local** = file in `runs/thesis/` in the zip.",
        ]
        for title, items in (("Main text", main), ("Appendix", appendix)):
            out += ["", f"## {title}"]
            for item in items:
                place = f"{item.place}. " if item.place else ""
                out += ["", f"### {place}{item.title}", ""]
                if item.body:
                    out += [item.body, ""]
                links = ", ".join(f"[{name}]({url})" for name, url in item.links)
                raw = f" Raw data: {links}." if links else ""
                out.append(f"**{item.state[0].upper()}{item.state[1:]}.**{raw}")
        out += ["", "## Raw scores", "", self.raw_scores(), ""]
        return "\n".join(out)


def html(text: str, base: Path) -> str:
    body = markdown.markdown(text, extensions=["tables", "toc", "sane_lists"])

    def inline(match: re.Match[str]) -> str:
        data = base64.b64encode((base / match[1]).read_bytes()).decode()
        return f'src="data:image/png;base64,{data}"'

    body = re.sub(r'src="([^"]+\.png)"', inline, body)
    body = re.sub(r'<a href="(?!#)', '<a target="_blank" href="', body)
    return (
        '<!DOCTYPE html><html lang="en"><meta charset="utf-8">'
        f"<title>Figures and tables</title><style>{CSS}</style>"
        f"<body>{body}</body></html>"
    )


def write_unless_edited(path: Path, text: str, state: Path = STATE) -> bool:
    """The author edits the .md by hand: replace it only when it is still the text
    this script wrote last; otherwise the new version goes to runs/thesis/."""

    def digest(value: str) -> str:
        return hashlib.sha256(value.encode()).hexdigest()

    current = _text(path)
    known = state.read_text().strip() if state.exists() else ""
    state.parent.mkdir(parents=True, exist_ok=True)
    if current and current != text and digest(current) != known:
        new = state.with_name("figure-plan.new.md")
        new.write_text(text, encoding="utf-8")
        print(f"{path} was edited by hand: kept. New version: {new}")
        return False
    path.write_text(text, encoding="utf-8")
    state.write_text(digest(text) + "\n")
    print(f"wrote {path} and .html")
    return True


def main(argv: Sequence[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    out = Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    plan = Plan(json.loads(Path(argv[0]).read_text()), Path(argv[1]), out)
    text = plan.markdown()
    (out / "figure-plan.html").write_text(html(text, out), encoding="utf-8")
    write_unless_edited(out / "figure-plan.md", text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
