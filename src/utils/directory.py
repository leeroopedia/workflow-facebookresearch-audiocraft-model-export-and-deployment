"""
Organize exported model files into the directory layout expected by
the AudioCraft model loader.

The loader (audiocraft.models.loaders._get_state_dict) expects:
  - ``state_dict.bin``              — exported LM weights
  - ``compression_state_dict.bin``  — exported EnCodec weights or reference

Reference: audiocraft/models/loaders.py:L40-71
"""

import logging
from pathlib import Path
import shutil
import typing as tp

logger = logging.getLogger(__name__)

LM_FILENAME = "state_dict.bin"
COMPRESSION_FILENAME = "compression_state_dict.bin"


def organize_export_directory(
    lm_export_path: tp.Union[Path, str],
    compression_export_path: tp.Union[Path, str],
    output_dir: tp.Union[Path, str],
    copy: bool = True,
) -> Path:
    """Organize exported model files into a loader-compatible directory.

    Copies (or moves) the exported language model and compression model
    files into a single directory with the filenames expected by
    ``MusicGen.get_pretrained()``.

    Args:
        lm_export_path: Path to the exported language model file.
        compression_export_path: Path to the exported compression model file.
        output_dir: Target directory to organize files into.
        copy: If ``True``, copy files; if ``False``, move them.

    Returns:
        Path to the organized output directory.

    Raises:
        FileNotFoundError: If either source file does not exist.

    Example:
        >>> organize_export_directory(
        ...     "exports/lm.bin",
        ...     "exports/encodec.bin",
        ...     "releases/my_model/",
        ... )
    """
    lm_export_path = Path(lm_export_path)
    compression_export_path = Path(compression_export_path)
    output_dir = Path(output_dir)

    if not lm_export_path.exists():
        raise FileNotFoundError(f"LM export not found: {lm_export_path}")
    if not compression_export_path.exists():
        raise FileNotFoundError(
            f"Compression export not found: {compression_export_path}"
        )

    output_dir.mkdir(exist_ok=True, parents=True)

    lm_dest = output_dir / LM_FILENAME
    comp_dest = output_dir / COMPRESSION_FILENAME

    transfer = shutil.copy2 if copy else shutil.move
    transfer(str(lm_export_path), str(lm_dest))
    transfer(str(compression_export_path), str(comp_dest))

    logger.info("Organized export directory at %s", output_dir)
    logger.info("  %s (%.1f MB)", LM_FILENAME, lm_dest.stat().st_size / (1024 * 1024))
    logger.info(
        "  %s (%.1f MB)",
        COMPRESSION_FILENAME,
        comp_dest.stat().st_size / (1024 * 1024),
    )

    return output_dir
