"""Tests for model export functions."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf

from src.export.lm_exporter import export_lm
from src.export.compression_exporter import (
    export_encodec,
    export_pretrained_compression_model,
)


def _make_fake_lm_checkpoint(path: Path, use_fsdp: bool = False) -> None:
    """Create a minimal fake LM training checkpoint."""
    cfg = OmegaConf.create({"model": "test_lm", "lr": 0.001})
    state = {"weight": torch.randn(10, 10)}
    pkg = {
        "best_state": None if use_fsdp else {"model": state},
        "fsdp_best_state": {"model": state} if use_fsdp else None,
        "xp.cfg": cfg,
    }
    torch.save(pkg, path)


def _make_fake_encodec_checkpoint(path: Path) -> None:
    """Create a minimal fake EnCodec training checkpoint."""
    cfg = OmegaConf.create({"model": "test_encodec"})
    state = {"encoder.weight": torch.randn(5, 5)}
    pkg = {
        "best_state": {"model": state},
        "xp.cfg": cfg,
    }
    torch.save(pkg, path)


class TestExportLM:
    def test_export_standard_checkpoint(self, tmp_path):
        ckpt = tmp_path / "checkpoint.th"
        _make_fake_lm_checkpoint(ckpt, use_fsdp=False)

        out = tmp_path / "export" / "state_dict.bin"
        result = export_lm(ckpt, out, audiocraft_version="1.0.0")

        assert result == out
        assert out.exists()
        pkg = torch.load(out, map_location="cpu")
        assert "best_state" in pkg
        assert pkg["exported"] is True
        assert pkg["version"] == "1.0.0"

    def test_export_fsdp_checkpoint(self, tmp_path):
        ckpt = tmp_path / "checkpoint.th"
        _make_fake_lm_checkpoint(ckpt, use_fsdp=True)

        out = tmp_path / "export" / "state_dict.bin"
        result = export_lm(ckpt, out)

        assert result == out
        pkg = torch.load(out, map_location="cpu")
        assert "best_state" in pkg
        assert "weight" in pkg["best_state"]

    def test_export_missing_checkpoint(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            export_lm(tmp_path / "nonexistent.th", tmp_path / "out.bin")


class TestExportEncodec:
    def test_export_custom_encodec(self, tmp_path):
        ckpt = tmp_path / "encodec.th"
        _make_fake_encodec_checkpoint(ckpt)

        out = tmp_path / "export" / "compression_state_dict.bin"
        result = export_encodec(ckpt, out)

        assert result == out
        assert out.exists()
        pkg = torch.load(out, map_location="cpu")
        assert "best_state" in pkg
        assert pkg["exported"] is True

    def test_export_missing_checkpoint(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            export_encodec(tmp_path / "nonexistent.th", tmp_path / "out.bin")


class TestExportPretrainedCompression:
    def test_reference_model(self, tmp_path):
        out = tmp_path / "compression_state_dict.bin"
        result = export_pretrained_compression_model(
            "facebook/encodec_32khz", out
        )

        assert result == out
        pkg = torch.load(out, map_location="cpu")
        assert pkg["pretrained"] == "facebook/encodec_32khz"
        assert pkg["exported"] is True

    def test_existing_exported_file(self, tmp_path):
        # Create an already-exported checkpoint
        existing = tmp_path / "existing_export.bin"
        torch.save(
            {
                "best_state": {"w": torch.randn(3, 3)},
                "xp.cfg": "test",
                "version": "1.0",
                "exported": True,
            },
            existing,
        )

        out = tmp_path / "compression_state_dict.bin"
        result = export_pretrained_compression_model(str(existing), out)

        assert result == out
        pkg = torch.load(out, map_location="cpu")
        assert "best_state" in pkg
