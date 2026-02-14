"""
Export language model (MusicGen, AudioGen, MAGNeT, JASCO) checkpoints.

Extracts the best model state dictionary and Hydra configuration from a
full training checkpoint, discarding optimizer state, EMA state, FSDP
metadata, and other training-only artifacts.

Reference: audiocraft/utils/export.py:L61-79
"""

import logging
from pathlib import Path
import typing as tp

from omegaconf import OmegaConf
import torch

logger = logging.getLogger(__name__)


def export_lm(
    checkpoint_path: tp.Union[Path, str],
    out_file: tp.Union[Path, str],
    audiocraft_version: str = "unknown",
) -> Path:
    """Export a language model checkpoint to a lightweight inference format.

    Loads a full training checkpoint and extracts only the model weights
    (best_state) and the Hydra config (xp.cfg). Handles both standard
    and FSDP-trained checkpoints.

    Args:
        checkpoint_path: Path to the training checkpoint file (e.g.,
            ``checkpoint.th`` or ``checkpoint_best.th`` from a Dora XP).
        out_file: Destination path for the exported checkpoint.
        audiocraft_version: AudioCraft version string for metadata.

    Returns:
        Path to the exported checkpoint file.

    Raises:
        FileNotFoundError: If checkpoint_path does not exist.
        KeyError: If the checkpoint lacks expected keys.

    Example:
        >>> export_lm(
        ...     "/xps/abc123/checkpoint.th",
        ...     "/exports/my_model/state_dict.bin",
        ... )
    """
    checkpoint_path = Path(checkpoint_path)
    out_file = Path(out_file)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logger.info("Loading training checkpoint from %s", checkpoint_path)
    pkg = torch.load(checkpoint_path, map_location="cpu")

    # FSDP-trained models store best state under 'fsdp_best_state'
    if pkg.get("fsdp_best_state"):
        logger.info("Using FSDP best state")
        best_state = pkg["fsdp_best_state"]["model"]
    else:
        if not pkg.get("best_state"):
            raise KeyError(
                "Checkpoint contains neither 'fsdp_best_state' nor 'best_state'. "
                "Ensure training completed with at least one evaluation."
            )
        best_state = pkg["best_state"]["model"]

    new_pkg = {
        "best_state": best_state,
        "xp.cfg": OmegaConf.to_yaml(pkg["xp.cfg"]),
        "version": audiocraft_version,
        "exported": True,
    }

    out_file.parent.mkdir(exist_ok=True, parents=True)
    torch.save(new_pkg, out_file)
    logger.info(
        "Exported LM checkpoint to %s (%.1f MB)",
        out_file,
        out_file.stat().st_size / (1024 * 1024),
    )
    return out_file
