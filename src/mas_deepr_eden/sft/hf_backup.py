"""Off-cluster backup of job outputs to a PRIVATE Hugging Face repo (dataset
for generated data, model for SFT weights; free plan: 100 GB private storage).

Eden's Lustre home can hang for hours (2026-12-20..22), so jobs write to
node-local disk and push their outputs here; restore anywhere with
``hf download <repo> --repo-type dataset --local-dir ...``. Uploads go through
hf_xet (chunk dedup), so re-pushing a grown append-only jsonl only sends the
new chunks.

    python -m mas_deepr_eden.sft.hf_backup --dir /tmp/x/out \\
        --repo <user>/mas-deepr-eden-runs --path-in-repo gen/v2

Token: ``HF_TOKEN`` env var (from .env). It is never printed.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi
from tenacity import retry, stop_after_attempt, wait_exponential

log = logging.getLogger(__name__)


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=10, max=120))
def push(
    api: HfApi,
    folder: Path,
    repo: str,
    path_in_repo: str,
    patterns: list[str] | None,
    repo_type: str = "dataset",
) -> None:
    """Create the private repo if needed and upload ``folder``."""
    api.create_repo(repo, repo_type=repo_type, private=True, exist_ok=True)
    api.upload_folder(
        folder_path=folder,
        repo_id=repo,
        repo_type=repo_type,
        path_in_repo=path_in_repo,
        allow_patterns=patterns,
        commit_message=f"backup {path_in_repo} {time.strftime('%F %T')}",
    )


def folder_bytes(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--repo", required=True, help="<user>/<dataset name>")
    parser.add_argument("--path-in-repo", required=True)
    parser.add_argument("--allow", nargs="*", default=None, help="glob patterns")
    parser.add_argument("--repo-type", choices=("dataset", "model"), default="dataset")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if not os.environ.get("HF_TOKEN"):
        log.error("HF_TOKEN not set: no HF backup")
        return 2
    if not args.dir.is_dir():
        log.error("no such dir %s", args.dir)
        return 2
    start = time.monotonic()
    push(HfApi(), args.dir, args.repo, args.path_in_repo, args.allow, args.repo_type)
    log.info(
        "hf backup ok %s -> %s:%s (%.0f MB local, %.0f s)",
        args.dir,
        args.repo,
        args.path_in_repo,
        folder_bytes(args.dir) / 1e6,
        time.monotonic() - start,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
