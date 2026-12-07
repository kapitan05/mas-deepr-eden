"""Live W&B charts while an Eden job runs, on mas-deepr's ``WandbSink``.

Project = ``WANDB_PROJECT`` or ``mas-deepr-eden``; run grouped by Slurm job.
No-op without ``WANDB_API_KEY`` or with ``OBS_WANDB=0``. Failures are logged
and ignored: a job never dies for W&B.
"""

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_PROJECT = "mas-deepr-eden"


def project_name() -> str:
    return os.environ.get("WANDB_PROJECT") or DEFAULT_PROJECT


def enabled() -> bool:
    return bool(os.environ.get("WANDB_API_KEY")) and os.environ.get("OBS_WANDB") != "0"


class LiveRun:
    """``log`` numbers during the job, ``finish`` with a summary."""

    def __init__(
        self, *, name: str, job_type: str, config: dict[str, Any] | None = None
    ) -> None:
        self._sink: Any = None
        if not enabled():
            return
        try:
            from mas_deepr.telemetry import (  # type: ignore[import-untyped, unused-ignore]
                WandbSink,
            )

            job = os.environ.get("SLURM_JOB_ID")
            self._sink = WandbSink(
                project=project_name(),
                run_name=f"{name}-{job}" if job else name,  # unique per job
                config=config,
                job_type=job_type,
                group=job,
            )
        except Exception as exc:
            logger.warning("W&B init failed (%s); continuing without", exc)

    @property
    def active(self) -> bool:
        return self._sink is not None

    def log(self, metrics: dict[str, float]) -> None:
        if self._sink is None:
            return
        try:
            self._sink.log_summary(metrics)
        except Exception as exc:
            logger.warning("W&B log failed: %s", exc)

    def finish(self, summary: dict[str, float] | None = None) -> None:
        if self._sink is None:
            return
        try:
            if summary:
                self._sink.log_summary(summary)
            self._sink.finish()
        except Exception as exc:
            logger.warning("W&B finish failed: %s", exc)
        self._sink = None
