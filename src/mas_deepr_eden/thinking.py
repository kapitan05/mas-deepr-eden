"""Shared `<think>...</think>` parsing and canonical Qwen3 formatting.

Used across wire recording (``sft/recorder.py``), LLaMA-Factory export
(``sft/export_llamafactory.py``), checkpoint probes (``sft/eval_ckpt.py``),
and the GRPO token bridge (``grpo/bridge.py``) so every stage handles
thinking tokens identically.
"""

from __future__ import annotations

import re

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

# Canonical Qwen3 & LLaMA-Factory 885a4ca `thought_words` wrapper.
_LEADING_THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*", re.DOTALL)


def normalize_reasoning(reasoning: str | None) -> str | None:
    """Strip outer newlines; return ``None`` if empty or whitespace-only."""
    if not reasoning or not reasoning.strip():
        return None
    return reasoning.strip("\n")


def split_thinking(text: str) -> tuple[str | None, str]:
    """Split raw assistant text into ``(reasoning_content, visible_content)``.

    Handles all Qwen3 / vLLM wire shapes:
      1. Leading ``<think>...</think>`` followed by visible content / tool calls.
         An empty ``<think>\\n\\n</think>`` returns ``(None, visible_content)``.
      2. Missing opening tag (``...\\n</think>\\n\\nvisible``), which occurs
         when a model's generation prompt already injected ``<think>\\n``.
      3. Unclosed ``<think>...`` (reply truncated mid-thought by ``max_tokens``):
         returns ``(reasoning, "")`` so raw thought text never leaks into
         downstream parsers, folding memory, or ``FINAL ANSWER:`` extraction.
      4. Plain non-thinking text: returns ``(None, text)``.
    """
    if not text:
        return None, ""
    match = _LEADING_THINK_RE.match(text)
    if match is not None:
        return normalize_reasoning(match.group(1)), text[match.end() :]
    if THINK_OPEN not in text and THINK_CLOSE in text:
        before, _, after = text.partition(THINK_CLOSE)
        return normalize_reasoning(before), after.lstrip("\n")
    stripped = text.lstrip()
    if stripped.startswith(THINK_OPEN) and THINK_CLOSE not in stripped:
        inner = stripped[len(THINK_OPEN) :]
        return normalize_reasoning(inner), ""
    return None, text


def format_thinking(reasoning: str | None, content: str = "") -> str:
    """Render canonical Qwen3 ``<think>\\n...\\n</think>\\n\\n{content}``.

    Matches both ``Qwen/Qwen3-8B``'s Jinja chat template and LLaMA-Factory
    ``885a4ca``'s ``ReasoningTemplate`` ``thought_words`` byte-for-byte.
    """
    norm = normalize_reasoning(reasoning)
    if norm is None:
        return content
    return f"{THINK_OPEN}\n{norm}\n{THINK_CLOSE}\n\n{content.lstrip(chr(10))}"
