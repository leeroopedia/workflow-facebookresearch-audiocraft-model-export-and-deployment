"""
Resolve training checkpoint paths from Dora experiment signatures.

AudioCraft uses the Dora experiment management framework, which assigns
each training run a unique hex signature. This module resolves those
signatures (or direct paths) to the actual checkpoint files on disk.

Reference: audiocraft/utils/checkpoint.py:L28-84
"""

import logging
from pathlib import Path
import typing as tp

logger = logging.getLogger(__name__)


def checkpoint_name(
    name: tp.Optional[str] = None,
    rank: int = 0,
    use_fsdp: bool = False,
) -> str:
    """Build the conventional checkpoint filename.

    AudioCraft checkpoints follow the naming convention
    ``checkpoint_<name>.th(.<rank>)``. By convention:
      - ``name=None`` → last checkpoint
      - ``name='best'`` → best checkpoint
      - ``name='42'``   → checkpoint at epoch 42

    Args:
        name: Name suffix (``'best'``, epoch number, or ``None`` for last).
        rank: Distributed rank (only relevant for FSDP sharded checkpoints).
        use_fsdp: Whether training used Fully Sharded Data Parallel.

    Returns:
        The checkpoint filename string.

    Example:
        >>> checkpoint_name("best")
        'checkpoint_best.th'
        >>> checkpoint_name(None)
        'checkpoint.th'
    """
    suffix = ""
    if rank > 0 and use_fsdp:
        suffix = "." + str(rank)
    name_part = "" if name is None else f"_{name}"
    return f"checkpoint{name_part}.th{suffix}"


def resolve_checkpoint_path(
    sig_or_path: tp.Union[Path, str],
    dora_xps_root: tp.Optional[tp.Union[Path, str]] = None,
    name: tp.Optional[str] = None,
    use_fsdp: bool = False,
) -> tp.Optional[Path]:
    """Resolve a Dora signature or filesystem path to a checkpoint file.

    Args:
        sig_or_path: Either a Dora experiment signature prefixed with
            ``//sig/`` (e.g., ``'//sig/abc123'``), or a direct filesystem
            path to a checkpoint file or directory.
        dora_xps_root: Root directory for Dora experiments. Required when
            using ``//sig/`` notation. Typically ``<dora_dir>/xps``.
        name: Checkpoint name suffix (``'best'``, epoch number, or ``None``).
        use_fsdp: Whether the training run used FSDP.

    Returns:
        Resolved ``Path`` to the checkpoint file, or ``None`` if not found.

    Example:
        >>> resolve_checkpoint_path(
        ...     "//sig/abc123",
        ...     dora_xps_root="/checkpoints/xps",
        ...     name="best",
        ... )
        PosixPath('/checkpoints/xps/abc123/checkpoint_best.th')
    """
    sig_or_path = str(sig_or_path)

    if sig_or_path.startswith("//sig/"):
        if dora_xps_root is None:
            raise ValueError(
                "dora_xps_root must be provided when using //sig/ notation"
            )
        sig = sig_or_path[len("//sig/"):]
        path = Path(dora_xps_root) / sig
        logger.info("Resolved Dora signature '%s' to %s", sig, path)
    else:
        path = Path(sig_or_path)

    if path.is_dir():
        ckpt_name = checkpoint_name(name, use_fsdp=use_fsdp)
        path = path / ckpt_name
        logger.debug("Looking for checkpoint file: %s", path)

    if path.exists():
        logger.info("Found checkpoint at %s", path)
        return path
    else:
        logger.warning("Checkpoint not found at %s", path)
        return None
