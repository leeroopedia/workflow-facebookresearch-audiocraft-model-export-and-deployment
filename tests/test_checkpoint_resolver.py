"""Tests for checkpoint resolution utilities."""

import tempfile
from pathlib import Path

import pytest

from src.checkpoint.resolver import checkpoint_name, resolve_checkpoint_path


class TestCheckpointName:
    def test_default_name(self):
        assert checkpoint_name() == "checkpoint.th"

    def test_best_name(self):
        assert checkpoint_name("best") == "checkpoint_best.th"

    def test_epoch_name(self):
        assert checkpoint_name("42") == "checkpoint_42.th"

    def test_fsdp_rank(self):
        assert checkpoint_name("best", rank=1, use_fsdp=True) == "checkpoint_best.th.1"

    def test_fsdp_rank_zero(self):
        assert checkpoint_name("best", rank=0, use_fsdp=True) == "checkpoint_best.th"

    def test_non_fsdp_rank_ignored(self):
        assert checkpoint_name("best", rank=1, use_fsdp=False) == "checkpoint_best.th"


class TestResolveCheckpointPath:
    def test_direct_file_path(self, tmp_path):
        ckpt = tmp_path / "checkpoint.th"
        ckpt.write_text("fake")
        result = resolve_checkpoint_path(str(ckpt))
        assert result == ckpt

    def test_directory_resolves_to_checkpoint(self, tmp_path):
        ckpt = tmp_path / "checkpoint.th"
        ckpt.write_text("fake")
        result = resolve_checkpoint_path(str(tmp_path))
        assert result == ckpt

    def test_directory_with_best_name(self, tmp_path):
        ckpt = tmp_path / "checkpoint_best.th"
        ckpt.write_text("fake")
        result = resolve_checkpoint_path(str(tmp_path), name="best")
        assert result == ckpt

    def test_missing_checkpoint_returns_none(self, tmp_path):
        result = resolve_checkpoint_path(str(tmp_path / "nonexistent"))
        assert result is None

    def test_sig_notation(self, tmp_path):
        xps = tmp_path / "xps"
        sig_dir = xps / "abc123"
        sig_dir.mkdir(parents=True)
        ckpt = sig_dir / "checkpoint.th"
        ckpt.write_text("fake")
        result = resolve_checkpoint_path("//sig/abc123", dora_xps_root=str(xps))
        assert result == ckpt

    def test_sig_notation_requires_xps_root(self):
        with pytest.raises(ValueError, match="dora_xps_root"):
            resolve_checkpoint_path("//sig/abc123")
