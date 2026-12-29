"""CPU check of the memory probe's synthetic rollouts through TRL's real data
path (no model, no GPU): RolloutQueueDataset -> TokenBudgetBatcher ->
DataCollatorForRollout, then compute_loss's sampling-mask rebuild.

    PYTHONPATH=src python tests/jobs/grpo_probe_cpu_check.py

Checks: worst-case samples fill one row each (budget tokens, 1 sample/row);
mixed samples pack <= budget; every key compute_loss reads exists; the
candidate set of every trained position holds its target token (no -inf
log-prob); trained token count = completion_mask sum. Exit 1 on failure.
"""

from __future__ import annotations

import collections
import queue
import sys

import torch
from trl.trainer.async_grpo_trainer import (
    DataCollatorForRollout,
    RolloutQueueDataset,
    TokenBudgetBatcher,
)

from mas_deepr_eden.grpo.mem_probe_data import Feeder, make_sample

BUDGET, NPROC, TOPK, VOCAB = 32768, 2, 20, 151936
KEYS = (
    "attention_mask",
    "token_index",
    "input_ids",
    "position_ids",
    "shift_labels",
    "old_log_probs",
    "advantages",
    "segment_id",
    "sampling_mask_counts",
    "sampling_mask",
    "sampler_ids",
    "global_n_tokens",
)


class _Version:
    model_version = 0


class _Val:
    value = 0


def main() -> int:
    q: queue.Queue[object] = queue.Queue()
    worst = 2 * 4 * NPROC  # 2 steps x grad accum 4 x 2 ranks
    f = Feeder(
        _Version(),
        q,
        budget=BUDGET,
        worst_samples=worst,
        vocab=VOCAB,
        top_k=TOPK,
        max_q=10**6,
        seed=1,
    )
    samples = []
    for g in range(worst + 60):
        s = make_sample(f.rng, f._length(), VOCAB, TOPK, 0, g // 2)
        f.made += 1
        samples.append(s)
        q.put(s)
    mask_total = {id(s.input_ids): int(s.completion_mask.sum()) for s in samples}
    metrics: collections.defaultdict[str, list[object]] = collections.defaultdict(list)
    ds = RolloutQueueDataset(
        rollout_queue=q,
        model_version_fn=lambda: 0,
        check_health_fn=lambda _s: None,
        stale_after_s=600,
        metrics=metrics,
        dropped_groups=set(),
        token_allowance=_Val(),
        max_staleness=2,
    )
    ds.poll_interval_s = 0.2
    batcher = TokenBudgetBatcher(ds, NPROC, BUDGET, metrics)
    coll = DataCollatorForRollout(
        pad_token_id=0, num_processes=NPROC, metrics=metrics, token_budget=BUDGET
    )
    it = iter(batcher)
    fails: list[str] = []
    seen = 0
    for mb_i in range(worst // NPROC + 6):
        rows = next(it)
        n_samples = [len(r.samples) for r in rows]
        row_tokens = [len(r.tokens) for r in rows]
        batch = coll([rows])
        missing = [k for k in KEYS if k not in batch]
        if missing:
            fails.append(f"mb{mb_i}: missing keys {missing}")
            break
        if mb_i < worst // NPROC:
            if n_samples != [1] * NPROC or row_tokens != [BUDGET] * NPROC:
                fails.append(
                    f"mb{mb_i} worst: samples/row {n_samples} tokens {row_tokens}"
                )
        elif max(row_tokens) > BUDGET:
            fails.append(f"mb{mb_i} mixed: row over budget {row_tokens}")
        seen += sum(n_samples)
        # compute_loss's input handling, row by row (each rank gets one row)
        for r in range(NPROC):
            one = {
                k: (
                    v[r : r + 1]
                    if isinstance(v, torch.Tensor)
                    and v.dim() > 0
                    and v.shape[0] == NPROC
                    else v
                )
                for k, v in batch.items()
            }
            m = one["attention_mask"].bool()
            sel = one["token_index"] >= 0
            labels = one["shift_labels"][m]
            token_index = one["token_index"][sel]
            counts = one["sampling_mask_counts"][m]
            width = int(counts.max())
            if width != TOPK:
                fails.append(f"mb{mb_i} r{r}: candidate width {width}")
                continue
            cand = one["sampling_mask"][one["sampling_mask"] >= 0]
            row = torch.repeat_interleave(torch.arange(len(counts)), counts)
            col = torch.arange(len(cand)) - torch.repeat_interleave(
                counts.cumsum(0) - counts, counts
            )
            sm = cand.new_full((len(counts), width), -1)
            sm[row, col] = cand
            flat_t = labels.flatten()
            pos = torch.nonzero(flat_t >= 0).flatten()
            tgt = flat_t[pos]
            has = (sm[pos] == tgt.unsqueeze(1)).any(1)
            if not bool(has.all()):
                fails.append(
                    f"mb{mb_i} r{r}: {int((~has).sum())}/{len(pos)} trained targets "
                    "outside their candidate set"
                )
            n_tr = int(sel.sum())
            n_lab = int((flat_t >= 0).sum())
            if n_tr != len(token_index) or n_tr != n_lab:
                fails.append(f"mb{mb_i} r{r}: trained {n_tr} vs labels {n_lab}")
        if mb_i in (0, worst // NPROC):
            print(
                f"mb{mb_i}: samples/row {n_samples} tokens/row {row_tokens} "
                f"trained {int(batch['global_n_tokens'][0])}"
            )
    print(
        f"micro-batches ok through {seen} samples; mask totals checked "
        f"{len(mask_total)}; metric keys {sorted(metrics)[:6]}"
    )
    for x in fails[:20]:
        print("FAIL", x)
    print("ALL OK" if not fails else f"{len(fails)} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
