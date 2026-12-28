"""Render our exported rows with LLaMA-Factory's OWN code and check them.

For each row: LLaMA-Factory converter + template ``qwen3_nothink`` +
SupervisedDatasetProcessor -> (input_ids, labels). Checks:
  1. text equals tokenizer.apply_chat_template(messages, tools) (what vLLM
     serves the student at inference),
  2. trained tokens (labels != -100) are exactly the assistant turns,
  3. no tool result / user / system token is trained.

Run with LLaMA-Factory importable (pinned to the Eden commit), e.g.
  uv run --no-project --with ./lf --with pydantic python lf_render_check.py \
      ROWS.json RECORDS.jsonl [CUTOFF]
Prints counts only (no text).
"""

import argparse
import json
from collections import Counter
from typing import Any

from llamafactory.data.converter import SharegptDatasetConverter
from llamafactory.data.parser import DatasetAttr
from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.extras.constants import IGNORE_INDEX
from llamafactory.hparams import DataArguments
from transformers import AutoTokenizer

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
TAGS = {
    "role_tag": "from",
    "content_tag": "value",
    "user_tag": "human",
    "assistant_tag": "gpt",
    "observation_tag": "observation",
    "function_tag": "function_call",
    "system_tag": "system",
}


def openai_messages(record: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for m in record["messages"]:
        msg = {k: v for k, v in m.items() if v is not None}
        for call in msg.get("tool_calls") or []:
            call["function"]["arguments"] = json.loads(
                call["function"]["arguments"] or "{}"
            )
        out.append(msg)
    return out


def assistant_spans(text: str) -> list[tuple[int, int]]:
    """Char spans of assistant bodies incl. their <|im_end|> (what SFT trains)."""
    spans, start = [], 0
    head = "<|im_start|>assistant\n"
    while (i := text.find(head, start)) != -1:
        body = i + len(head)
        end = text.find("<|im_end|>", body)
        if end == -1:
            break
        spans.append((body, end + len("<|im_end|>")))
        start = end
    return spans


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("rows")
    parser.add_argument("records")
    parser.add_argument("cutoff_pos", nargs="?", type=int, default=None)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument(
        "--template", choices=("qwen3_nothink", "qwen3"), default="qwen3_nothink"
    )
    parser.add_argument("--cutoff", type=int, default=None)
    args = parser.parse_args()
    cutoff = args.cutoff or args.cutoff_pos or 24576
    thinking = args.template == "qwen3"
    with open(args.rows) as handle:
        rows = json.load(handle)
    with open(args.records) as handle:
        records = [json.loads(line) for line in handle]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    data_args = DataArguments(template=args.template, cutoff_len=cutoff)
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    attr = DatasetAttr(load_from="file", dataset_name="x", formatting="sharegpt")
    attr.join(
        {"columns": {"messages": "conversations", "tools": "tools"}, "tags": TAGS}
    )
    converter = SharegptDatasetConverter(dataset_attr=attr, data_args=data_args)
    processor = SupervisedDatasetProcessor(
        template=template, tokenizer=tokenizer, processor=None, data_args=data_args
    )
    result: Counter[str] = Counter()
    for row, record in zip(rows, records, strict=True):
        ex = converter(row)
        if not ex["_prompt"]:
            result["lf_rejected_row"] += 1
            continue
        ids, labels = processor._encode_data_example(
            ex["_prompt"], ex["_response"], ex["_system"], ex["_tools"], [], [], []
        )
        lf_text = tokenizer.decode(ids)
        assert isinstance(lf_text, str)
        tpl_kwargs: dict[str, Any] = {"enable_thinking": True} if thinking else {}
        served = tokenizer.apply_chat_template(
            openai_messages(record),
            tools=[t for t in record["tools"]] or None,
            tokenize=False,
            **tpl_kwargs,
        )
        assert isinstance(served, str)
        result["rows"] += 1
        if lf_text == served:
            result["text_equal"] += 1
        elif served.startswith(lf_text):
            result["text_truncated_by_cutoff"] += 1
        else:
            result["text_differs"] += 1
        # Trained characters vs assistant spans of the served text.
        trained = [i for i, lab in zip(ids, labels, strict=True) if lab != IGNORE_INDEX]
        spans = assistant_spans(served)
        want = "".join(served[a:b] for a, b in spans)
        # qwen templates in LLaMA-Factory end assistant slots with "<|im_end|>\n"
        want_nl = "".join(served[a:b] + "\n" for a, b in spans)
        got = tokenizer.decode(trained)
        if got == want:
            result["mask_equal"] += 1
        elif got == want_nl:
            result["mask_equal_plus_newline"] += 1
        else:
            result["mask_differs"] += 1
            k = next(
                (
                    i
                    for i, (x, y) in enumerate(zip(got, want_nl, strict=False))
                    if x != y
                ),
                min(len(got), len(want_nl)),
            )
            result[f"first_diff_frac_{round(k / max(len(want_nl), 1), 1)}"] += 1
        result["n_tokens_over_cutoff"] += len(ids) >= cutoff
        if "<tool_response>" in got:
            result["tool_response_trained"] += 1
    print(json.dumps(dict(result)))


if __name__ == "__main__":
    main()
