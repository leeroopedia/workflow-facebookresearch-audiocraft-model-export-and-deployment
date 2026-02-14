"""Tests for export directory organization."""

from pathlib import Path

import pytest

from src.utils.directory import organize_export_directory


class TestOrganizeExportDirectory:
    def test_organize_copies_files(self, tmp_path):
        lm = tmp_path / "lm.bin"
        comp = tmp_path / "comp.bin"
        lm.write_bytes(b"lm_data")
        comp.write_bytes(b"comp_data")

        out = tmp_path / "output"
        result = organize_export_directory(lm, comp, out)

        assert result == out
        assert (out / "state_dict.bin").exists()
        assert (out / "compression_state_dict.bin").exists()
        # Originals still exist (copy mode)
        assert lm.exists()
        assert comp.exists()

    def test_organize_moves_files(self, tmp_path):
        lm = tmp_path / "lm.bin"
        comp = tmp_path / "comp.bin"
        lm.write_bytes(b"lm_data")
        comp.write_bytes(b"comp_data")

        out = tmp_path / "output"
        organize_export_directory(lm, comp, out, copy=False)

        assert (out / "state_dict.bin").exists()
        assert (out / "compression_state_dict.bin").exists()
        # Originals should be gone (move mode)
        assert not lm.exists()
        assert not comp.exists()

    def test_missing_lm_raises(self, tmp_path):
        comp = tmp_path / "comp.bin"
        comp.write_bytes(b"data")
        with pytest.raises(FileNotFoundError, match="LM export"):
            organize_export_directory(tmp_path / "missing.bin", comp, tmp_path / "out")

    def test_missing_comp_raises(self, tmp_path):
        lm = tmp_path / "lm.bin"
        lm.write_bytes(b"data")
        with pytest.raises(FileNotFoundError, match="Compression export"):
            organize_export_directory(lm, tmp_path / "missing.bin", tmp_path / "out")
