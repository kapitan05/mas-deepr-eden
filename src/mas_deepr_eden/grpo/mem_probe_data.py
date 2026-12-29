"""Synthetic rollout rows for the learner probe (mem_probe.py): shaped like
real multi-agent rollout sequences, fed to TRL's rollout queue."""

from __future__ import annotations

import math
import queue
import threading
import time
from typing import Any

import numpy as np
from trl.trainer.async_grpo_trainer import RolloutSample

# role-like sequence lengths of a multi-agent rollout (share, min, max tokens)
ROLE_MIX = (
    ("manager", 0.15, 1500, 4000),
    ("browser", 0.70, 6000, 24000),
    ("synthesizer", 0.15, 4000, 12000),
)


def make_sample(
    rng: np.random.Generator,
    length: int,
    vocab: int,
    top_k: int,
    version: int,
    group_id: int,
) -> RolloutSample:
    """One training row shaped like a real rollout sequence: a masked prompt,
    then alternating trained assistant spans and masked tool results."""
    ids = rng.integers(1000, vocab - 1000, size=length, dtype=np.int64)
    mask = np.zeros(length, dtype=np.int64)
    pos, train = min(1200, length // 4), True
    while pos < length:
        span = int(rng.integers(300, 1200) if train else rng.integers(800, 2500))
        if train:
            mask[pos : pos + span] = 1
        pos += span
        train = not train
    if not mask.any():
        mask[-1] = 1
    n_tr = int(mask.sum())
    if top_k:
        counts = np.where(mask == 1, top_k, 0).astype(np.int64)
        cand = rng.integers(1000, vocab - 1000, size=(n_tr, top_k), dtype=np.int64)
        idx = np.flatnonzero(mask)
        cand[:, 0] = ids[idx]  # the sampled token and the next one are candidates
        cand[:, 1] = ids[np.minimum(idx + 1, length - 1)]
        sampling_mask = cand.reshape(-1)
        old = -math.log(top_k)
    else:
        counts = np.zeros(length, dtype=np.int64)
        sampling_mask = np.zeros(0, dtype=np.int64)
        old = -11.0
    adv = float(rng.choice([-1.0, 1.0]))
    return RolloutSample(
        prompt=[{"role": "user", "content": "probe"}],
        completion=[{"role": "assistant", "content": "probe"}],
        input_ids=ids,
        completion_mask=mask,
        old_log_probs=np.where(mask == 1, old, 0.0).astype(np.float32),
        sampling_mask=sampling_mask,
        sampling_mask_counts=counts,
        sampler_ids=np.full((length, 1), -1, dtype=np.int64),
        sampler_log_probs=np.full((length, 1), -np.inf, dtype=np.float32),
        advantage=adv,
        model_version=version,
        group_id=group_id,
        metrics={"reward_trained": float(adv > 0), "reward_group_std": 0.5},
        enqueued_at=time.time(),
    )


class Feeder(threading.Thread):
    """Rank 0: keeps the trainer's rollout queue topped up. The first
    ``worst_samples`` samples are token_budget long (one per row)."""

    def __init__(
        self,
        trainer: Any,
        q: queue.Queue[Any],
        *,
        budget: int,
        worst_samples: int,
        vocab: int,
        top_k: int,
        max_q: int,
        seed: int,
    ) -> None:
        super().__init__(daemon=True, name="probe-feeder")
        self.trainer, self.q = trainer, q
        self.budget, self.worst, self.vocab, self.top_k = (
            budget,
            worst_samples,
            vocab,
            top_k,
        )
        self.max_q = max_q
        self.rng = np.random.default_rng(seed)
        self.halt = threading.Event()
        self.made = 0

    def _length(self) -> int:
        if self.made < self.worst:
            return self.budget
        r = float(self.rng.random())
        acc = 0.0
        for _, share, lo, hi in ROLE_MIX:
            acc += share
            if r <= acc:
                return min(self.budget, int(self.rng.integers(lo, hi + 1)))
        return int(min(self.budget, ROLE_MIX[-1][3]))

    def run(self) -> None:
        group = 0
        while not self.halt.is_set():
            if self.q.qsize() >= self.max_q:
                time.sleep(0.05)
                continue
            s = make_sample(
                self.rng,
                self._length(),
                self.vocab,
                self.top_k,
                int(self.trainer.model_version),
                group,
            )
            self.made += 1
            if self.made % 2 == 0:  # groups of 2 rows (a group = one prompt)
                group += 1
            self.q.put(s)
