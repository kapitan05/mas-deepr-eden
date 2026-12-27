"""W&B identity + one-off metadata for an SFT run (before ``llamafactory-cli``).

One SFT run spans several chained 1-day jobs and several eval jobs, so the
W&B run id is fixed per ``OUTPUT_DIR`` (``<output_dir>/wandb_run.json``):

* training (LLaMA-Factory / HF ``WandbCallback``) resumes run ``<id>`` via
  ``WANDB_RUN_ID`` + ``WANDB_RESUME=allow`` -- one continuous loss curve;
* checkpoint evals log to run ``<id>-eval`` (same group), x-axis
  ``train/global_step`` -- see ``sft/eval_ckpt.py``.

On the first job only, the training run also gets: config, git revisions
(eden, mas-deepr pin, LLaMA-Factory), package versions, ``dataset_stats.json``
(summary), the dataset as an artifact *reference* (checksum, no upload) and
a table of rendered samples with the trained spans highlighted.

    python -m mas_deepr_eden.sft.wandb_meta --output-dir OUT --data-dir DATA \
        --config CFG --lf-rev REV > OUT/wandb.env   # then: set -a; . OUT/wandb.env

Prints only ``KEY=value`` lines for the shell (ids, names: no secrets).
Runs inside the LLaMA-Factory venv: imports pydantic + wandb, never mas_deepr.
"""

import argparse
import html
import json
import logging
import os
import random
import re
import subprocess
import sys
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path

from pydantic import BaseModel

from mas_deepr_eden.sft.export_llamafactory import (
    DEFAULT_DATASET_NAME,
    DEFAULT_TEMPLATE,
    ShareGPTRow,
    TemplateMode,
    render_segments,
)

logger = logging.getLogger(__name__)

DEFAULT_PROJECT = "mas-deepr-eden"
PACKAGES = (
    "torch",
    "transformers",
    "deepspeed",
    "llamafactory",
    "liger-kernel",
    "accelerate",
    "datasets",
    "wandb",
)
_SHA_RE = re.compile(r"kapitan05/mas-deepr\.git[^\"]*#([0-9a-f]{40})")


class RunIdentity(BaseModel):
    run_id: str
    group: str
    name: str
    meta_logged: bool = False

    @property
    def eval_run_id(self) -> str:
        return f"{self.run_id}-eval"


def _short_sha(data_dir: Path, dataset_name: str) -> str:
    stats_path = data_dir / "dataset_stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        sha = (stats.get(dataset_name) or {}).get("sha256")
        if isinstance(sha, str) and sha:
            return sha[:8]
    return "nodata"


def load_identity(
    output_dir: Path, data_dir: Path, *, dataset_name: str, prefix: str
) -> RunIdentity:
    """The run's identity, created on first use and then fixed."""
    path = output_dir / "wandb_run.json"
    if path.exists():
        return RunIdentity.model_validate_json(path.read_text(encoding="utf-8"))
    sha = _short_sha(data_dir, dataset_name)
    salt = f"{random.SystemRandom().getrandbits(24):06x}"
    name = f"{prefix}-{sha}-{salt}"
    identity = RunIdentity(run_id=name, group=name, name=name)
    save_identity(output_dir, identity)
    return identity


def save_identity(output_dir: Path, identity: RunIdentity) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "wandb_run.json").write_text(
        identity.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )


def shell_env(identity: RunIdentity, project: str) -> dict[str, str]:
    """Variables the training job exports before ``llamafactory-cli``."""
    return {
        "WANDB_PROJECT": project,
        "WANDB_RUN_ID": identity.run_id,
        "WANDB_RUN_GROUP": identity.group,
        "WANDB_RESUME": "allow",
        "WANDB_JOB_TYPE": "sft",
        "SFT_RUN_NAME": identity.name,
        "SFT_EVAL_RUN_ID": identity.eval_run_id,
    }


def git_revisions(repo: Path, lf_rev: str | None) -> dict[str, str]:
    revs: dict[str, str] = {}
    try:
        revs["eden"] = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        revs["eden"] = "unknown"
    lock = repo / "uv.lock"
    match = _SHA_RE.search(lock.read_text(encoding="utf-8")) if lock.exists() else None
    revs["mas_deepr"] = match.group(1) if match else "unknown"
    revs["llamafactory"] = lf_rev or "unknown"
    return revs


def package_versions(names: Sequence[str] = PACKAGES) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "absent"
    return versions


def flatten(data: object, prefix: str = "") -> dict[str, float]:
    """Numeric leaves of nested dicts as ``a/b/c`` keys."""
    out: dict[str, float] = {}
    if isinstance(data, dict):
        for key, value in data.items():
            out.update(flatten(value, f"{prefix}{key}/" if prefix or key else ""))
    elif isinstance(data, int | float):  # bool is an int
        out[prefix.rstrip("/")] = float(data)
    return out


def masked_html(
    row: ShareGPTRow,
    *,
    max_chars: int = 30_000,
    template: TemplateMode = DEFAULT_TEMPLATE,
) -> str:
    """Rendered training text; trained spans green, masked spans grey."""
    parts: list[str] = []
    used = 0
    for text, trained in render_segments(row, template=template):
        if used >= max_chars:
            parts.append("<i>[truncated]</i>")
            break
        piece = text[: max_chars - used]
        used += len(piece)
        color = "#d4f7d4" if trained else "#eeeeee"
        parts.append(f'<span style="background:{color}">{html.escape(piece)}</span>')
    return (
        '<pre style="white-space:pre-wrap;font-size:11px">' + "".join(parts) + "</pre>"
    )


def sample_rows(
    rows_path: Path, records_path: Path, n: int, *, seed: int = 0
) -> list[tuple[dict[str, object], ShareGPTRow]]:
    """``n`` stable random (record metadata, sharegpt row) pairs, roles mixed."""
    with (
        rows_path.open(encoding="utf-8") as rows_in,
        records_path.open(encoding="utf-8") as records_in,
    ):
        pairs = [
            (json.loads(record), json.loads(row))
            for row, record in zip(rows_in, records_in, strict=True)
            if row.strip()
        ]
    rng = random.Random(seed)
    rng.shuffle(pairs)
    by_role: dict[str, list[tuple[dict[str, object], ShareGPTRow]]] = {}
    for record, row in pairs:
        by_role.setdefault(str(record.get("role")), []).append((record, row))
    picked: list[tuple[dict[str, object], ShareGPTRow]] = []
    while len(picked) < n and any(by_role.values()):
        for role in sorted(by_role):
            if by_role[role] and len(picked) < n:
                picked.append(by_role[role].pop())
    return picked


def log_metadata(
    identity: RunIdentity,
    *,
    project: str,
    config_path: Path,
    data_dir: Path,
    dataset_name: str,
    revisions: dict[str, str],
    n_samples: int,
    cli_args: str = "",
) -> None:
    import yaml

    import wandb

    stats_path = data_dir / "dataset_stats.json"
    stats = (
        json.loads(stats_path.read_text(encoding="utf-8"))
        if stats_path.exists()
        else {}
    )
    train_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    run = wandb.init(
        project=project,
        id=identity.run_id,
        name=identity.name,
        group=identity.group,
        job_type="sft",
        resume="allow",
        config={
            "train": train_cfg,
            # key=value overrides on top of the YAML (pilot max_samples, ...)
            "cli_overrides": cli_args.split(),
            "git": revisions,
            "versions": package_versions(),
            "dataset_name": dataset_name,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        },
    )
    run.summary.update({f"data/{k}": v for k, v in flatten(stats).items()})
    data_file = data_dir / f"{dataset_name}.jsonl"
    if data_file.exists():
        artifact = wandb.Artifact(
            f"sft-data-{identity.name}",
            type="dataset",
            metadata=stats.get(dataset_name) or {},
        )
        artifact.add_reference(f"file://{data_file.resolve()}")
        run.log_artifact(artifact)
    records_file = data_dir / f"{dataset_name}.records.jsonl"
    raw_template = (train_cfg or {}).get("template")
    template: TemplateMode = "qwen3" if raw_template == "qwen3" else DEFAULT_TEMPLATE
    if n_samples > 0 and data_file.exists() and records_file.exists():
        table = wandb.Table(
            columns=["record_id", "role", "source", "n_tokens", "rendered"]
        )
        for record, row in sample_rows(data_file, records_file, n_samples):
            table.add_data(
                record.get("record_id"),
                record.get("role"),
                record.get("source"),
                record.get("n_tokens"),
                wandb.Html(masked_html(row, template=template)),
            )
        run.log({"data/samples_trained_green": table})
    run.finish()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--lf-rev")
    parser.add_argument("--prefix", default="sft-qwen3-4b")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument(
        "--cli-args", default="", help="llamafactory-cli key=value overrides"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)

    project = os.environ.get("WANDB_PROJECT") or DEFAULT_PROJECT
    identity = load_identity(
        args.output_dir,
        args.data_dir,
        dataset_name=args.dataset_name,
        prefix=args.prefix,
    )
    if not identity.meta_logged and os.environ.get("WANDB_API_KEY"):
        try:
            log_metadata(
                identity,
                project=project,
                config_path=args.config,
                data_dir=args.data_dir,
                dataset_name=args.dataset_name,
                revisions=git_revisions(args.repo, args.lf_rev),
                n_samples=args.samples,
                cli_args=args.cli_args,
            )
            identity = identity.model_copy(update={"meta_logged": True})
            save_identity(args.output_dir, identity)
        except Exception as exc:  # W&B must never stop training
            logger.warning("W&B metadata failed (%s); training continues", exc)
    for key, value in shell_env(identity, project).items():
        print(f"{key}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
