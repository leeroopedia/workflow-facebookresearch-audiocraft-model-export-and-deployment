"""
Export compression model (EnCodec) checkpoints.

Supports two scenarios:
  1. Custom-trained EnCodec: extracts best_state from a CompressionSolver
     training checkpoint.
  2. Pretrained EnCodec: creates a lightweight reference file that triggers
     automatic download from HuggingFace at load time.

Reference: audiocraft/utils/export.py:L20-58
"""

import logging
from pathlib import Path
import typing as tp

from omegaconf import OmegaConf
import torch

logger = logging.getLogger(__name__)


def export_encodec(
    checkpoint_path: tp.Union[Path, str],
    out_file: tp.Union[Path, str],
    audiocraft_version: str = "unknown",
) -> Path:
    """Export a custom-trained EnCodec checkpoint to inference format.

    Extracts only the best model weights and Hydra config from a
    CompressionSolver training checkpoint.

    Args:
        checkpoint_path: Path to the EnCodec training checkpoint.
        out_file: Destination path for the exported checkpoint.
        audiocraft_version: AudioCraft version string for metadata.

    Returns:
        Path to the exported checkpoint file.

    Raises:
        FileNotFoundError: If checkpoint_path does not exist.
        KeyError: If the checkpoint lacks expected keys.

    Example:
        >>> export_encodec(
        ...     "/xps/enc456/checkpoint.th",
        ...     "/exports/my_model/compression_state_dict.bin",
        ... )
    """
    checkpoint_path = Path(checkpoint_path)
    out_file = Path(out_file)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logger.info("Loading EnCodec training checkpoint from %s", checkpoint_path)
    pkg = torch.load(checkpoint_path, map_location="cpu")

    new_pkg = {
        "best_state": pkg["best_state"]["model"],
        "xp.cfg": OmegaConf.to_yaml(pkg["xp.cfg"]),
        "version": audiocraft_version,
        "exported": True,
    }

    out_file.parent.mkdir(exist_ok=True, parents=True)
    torch.save(new_pkg, out_file)
    logger.info(
        "Exported EnCodec checkpoint to %s (%.1f MB)",
        out_file,
        out_file.stat().st_size / (1024 * 1024),
    )
    return out_file


def export_pretrained_compression_model(
    pretrained_encodec: str,
    out_file: tp.Union[Path, str],
    audiocraft_version: str = "unknown",
) -> Path:
    """Create a reference file for a pretrained compression model.

    If ``pretrained_encodec`` is a path to an already-exported checkpoint,
    copies it. Otherwise, creates a lightweight reference file containing
    just the model identifier, which will trigger automatic download from
    HuggingFace when loaded.

    Do NOT include the ``//pretrained/`` prefix. For example, use
    ``'facebook/encodec_32khz'`` rather than ``'//pretrained/facebook/encodec_32khz'``.

    Args:
        pretrained_encodec: Model name (e.g., ``'facebook/encodec_32khz'``,
            ``'dac_44khz'``) or path to an already-exported checkpoint.
        out_file: Destination path for the reference file.
        audiocraft_version: AudioCraft version string for metadata.

    Returns:
        Path to the output file.

    Example:
        >>> export_pretrained_compression_model(
        ...     "facebook/encodec_32khz",
        ...     "/exports/my_model/compression_state_dict.bin",
        ... )
    """
    out_file = Path(out_file)

    if Path(pretrained_encodec).exists():
        logger.info("Copying existing exported checkpoint from %s", pretrained_encodec)
        pkg = torch.load(pretrained_encodec, map_location="cpu")
        for key in ("best_state", "xp.cfg", "version", "exported"):
            if key not in pkg:
                raise KeyError(
                    f"Existing checkpoint at {pretrained_encodec} missing key '{key}'. "
                    "Is this a valid exported checkpoint?"
                )
    else:
        logger.info(
            "Creating reference file for pretrained model '%s'", pretrained_encodec
        )
        pkg = {
            "pretrained": pretrained_encodec,
            "exported": True,
            "version": audiocraft_version,
        }

    out_file.parent.mkdir(exist_ok=True, parents=True)
    torch.save(pkg, out_file)
    logger.info("Wrote compression model reference to %s", out_file)
    return out_file
