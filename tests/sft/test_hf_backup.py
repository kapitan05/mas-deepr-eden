"""hf_backup: refuses to run without a token or folder (never prints tokens)."""

from pathlib import Path

import pytest

from mas_deepr_eden.sft.hf_backup import folder_bytes, main


def test_no_token_no_upload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert main(["--dir", str(tmp_path), "--repo", "u/r", "--path-in-repo", "x"]) == 2


def test_missing_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "dummy")
    args = ["--dir", str(tmp_path / "nope"), "--repo", "u/r", "--path-in-repo", "x"]
    assert main(args) == 2


def test_folder_bytes(tmp_path: Path) -> None:
    (tmp_path / "a").write_text("abc")
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "b").write_text("de")
    assert folder_bytes(tmp_path) == 5
