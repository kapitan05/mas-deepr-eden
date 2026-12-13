"""Extra v2 training sources: 2WikiMultiHopQA and BioASQ (train splits only).

Both return mas-deepr ``Question`` objects so ``prompt_pool.multihop_items``
treats them like MuSiQue/HotpotQA. Measured on the real data (HF
datasets-server, 2026-12-13), not assumed:

- ``framolfese/2WikiMultihopQA`` (no license field on the card; original
  2Wiki is Apache-2.0): train 167,454 / validation 12,576 / test 12,576.
  Columns ``id, question, answer, type, evidences, supporting_facts,
  context``; ``type`` in comparison | inference | compositional |
  bridge_comparison. Comparison types are often yes/no -- dropped here
  (coin-flip answers give no search signal). Only ``train`` is read.
- ``jmhb/BioASQ`` (Task B training 5b, license "other": BioASQ terms):
  splits factoid 1,609 / list 1,048 / summary 1,283 / yesno 1,464. ``answer``
  is a Python-literal string: factoid ``['x']`` or ``[['x', 'syn']]``, list
  ``[['a'], ['b', 'b2']]``. Only factoid and list are used (short form);
  yes/no is a coin flip, summary has no checkable answer. Questions are
  split train/val by the same id hash mas-deepr uses (val kept for checks).
"""

import ast
import logging
from collections.abc import Iterable, Mapping
from pathlib import Path

import polars as pl
from mas_deepr.config import Settings  # type: ignore[import-untyped, unused-ignore]
from mas_deepr.data import Question  # type: ignore[import-untyped, unused-ignore]
from mas_deepr.data.hf import hf_file  # type: ignore[import-untyped, unused-ignore]
from mas_deepr.data.train_pool import (  # type: ignore[import-untyped, unused-ignore]
    assign_split,
)

logger = logging.getLogger(__name__)

TWOWIKI_REPO_ID = "framolfese/2WikiMultihopQA"
TWOWIKI_SOURCE = "2wiki"
TWOWIKI_TRAIN_FILES = ("default/train/0000.parquet", "default/train/0001.parquet")
BIOASQ_REPO_ID = "jmhb/BioASQ"
BIOASQ_SOURCE = "bioasq"
BIOASQ_SPLITS = ("factoid", "list")
PARQUET_REVISION = "refs/convert/parquet"
_YES_NO = frozenset({"yes", "no"})

Row = Mapping[str, object]


def twowiki_questions(rows: Iterable[Row]) -> list[Question]:
    """2Wiki train rows -> questions; yes/no answers are dropped."""
    out: list[Question] = []
    for row in rows:
        answer = str(row.get("answer") or "").strip()
        question = str(row.get("question") or "").strip()
        if not answer or not question or answer.lower() in _YES_NO:
            continue
        out.append(
            Question(
                question_id=f"2wiki-{row['id']}",
                source=TWOWIKI_SOURCE,
                split="train",
                prompt=question,
                answer=answer,
                metadata={"type": row.get("type") or ""},
            )
        )
    return out


def parse_bioasq_answer(raw: object) -> list[list[str]]:
    """BioASQ ``answer`` -> list of entries, each a list of synonyms.

    ``"['x']"`` -> ``[['x']]``; ``"[['a'], ['b', 'b2']]"`` -> as is. Unparsable
    or empty -> ``[]``.
    """
    if not isinstance(raw, str):
        return []
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(value, list):
        return []
    entries: list[list[str]] = []
    for entry in value:
        names = entry if isinstance(entry, list) else [entry]
        clean = [str(n).strip() for n in names if str(n).strip()]
        if clean:
            entries.append(clean)
    return entries


def bioasq_questions(
    rows: Iterable[Row], *, qtype: str, val_fraction: float = 0.2
) -> list[Question]:
    """BioASQ factoid/list rows -> short-form questions.

    factoid: answer = first name, aliases = the other synonyms.
    list: answer = first name of every entry joined by "; " (graded by EM/F1
    or the judge fallback); entries kept in metadata.
    """
    out: list[Question] = []
    for row in rows:
        entries = parse_bioasq_answer(row.get("answer"))
        question = str(row.get("question") or "").strip()
        if not entries or not question:
            continue
        if qtype == "factoid":
            names = [name for entry in entries for name in entry]
            answer, aliases = names[0], names[1:]
        else:
            answer, aliases = "; ".join(entry[0] for entry in entries), []
        qid = f"bioasq-{row['id']}"
        out.append(
            Question(
                question_id=qid,
                source=BIOASQ_SOURCE,
                split=assign_split(qid, val_fraction=val_fraction),
                prompt=question,
                answer=answer,
                answer_aliases=aliases,
                metadata={"type": qtype, "entries": entries},
            )
        )
    return out


def _read_parquet(settings: Settings, repo_id: str, filename: str) -> pl.DataFrame:
    path: Path = hf_file(
        settings,
        repo_id=repo_id,
        filename=filename,
        revision=PARQUET_REVISION,
    )
    return pl.read_parquet(path)


def load_twowiki(settings: Settings) -> list[Question]:
    """2WikiMultiHopQA train split (HF parquet conversion)."""
    rows: list[Row] = []
    for filename in TWOWIKI_TRAIN_FILES:
        df = _read_parquet(settings, TWOWIKI_REPO_ID, filename)
        rows.extend(df.select("id", "question", "answer", "type").iter_rows(named=True))
    questions = twowiki_questions(rows)
    logger.info("2wiki: %d rows -> %d questions", len(rows), len(questions))
    return questions


def load_bioasq(settings: Settings) -> list[Question]:
    """BioASQ factoid + list questions (HF parquet conversion)."""
    questions: list[Question] = []
    for qtype in BIOASQ_SPLITS:
        df = _read_parquet(settings, BIOASQ_REPO_ID, f"default/{qtype}/0000.parquet")
        rows = list(df.select("id", "question", "answer").iter_rows(named=True))
        questions.extend(bioasq_questions(rows, qtype=qtype))
    logger.info("bioasq: %d questions", len(questions))
    return questions
