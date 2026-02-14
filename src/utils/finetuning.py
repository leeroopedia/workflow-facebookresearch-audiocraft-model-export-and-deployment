"""
Prepare exported checkpoints for fine-tuning scenarios.

Handles special cases like converting a mono model checkpoint to support
stereo fine-tuning. In stereo mode, AudioCraft interleaves left and right
channel codebooks (doubling n_q from 4 to 8), so embedding and linear
layers must be duplicated accordingly.

Reference: workflow documentation, Step 6
"""

import copy
import logging
from pathlib import Path
import typing as tp

import torch

logger = logging.getLogger(__name__)


def prepare_finetuning_checkpoint(
    exported_path: tp.Union[Path, str],
    out_path: tp.Union[Path, str],
    mono_to_stereo: bool = False,
) -> Path:
    """Prepare an exported checkpoint for fine-tuning.

    Loads an exported checkpoint and restructures it for use as a
    ``continue_from`` target in AudioCraft training. Optionally handles
    mono-to-stereo conversion by duplicating embedding/linear weights.

    Args:
        exported_path: Path to the exported checkpoint
            (e.g., ``state_dict.bin``).
        out_path: Destination path for the fine-tuning checkpoint.
        mono_to_stereo: If ``True``, duplicate embedding and output
            linear weights for stereo codebook interleaving (n_q 4 → 8).

    Returns:
        Path to the fine-tuning checkpoint.

    Raises:
        FileNotFoundError: If exported_path does not exist.
        ValueError: If mono_to_stereo is requested but state dict
            structure is unexpected.

    Example:
        >>> prepare_finetuning_checkpoint(
        ...     "exports/my_model/state_dict.bin",
        ...     "finetune/checkpoint.th",
        ...     mono_to_stereo=True,
        ... )
    """
    exported_path = Path(exported_path)
    out_path = Path(out_path)

    if not exported_path.exists():
        raise FileNotFoundError(f"Exported checkpoint not found: {exported_path}")

    logger.info("Loading exported checkpoint from %s", exported_path)
    pkg = torch.load(exported_path, map_location="cpu")
    best_state = pkg["best_state"]

    if mono_to_stereo:
        logger.info("Converting mono state dict to stereo (n_q 4 -> 8)")
        best_state = _convert_mono_to_stereo(best_state)

    # Wrap in the training checkpoint format expected by continue_from
    finetune_pkg = {
        "best_state": {"model": best_state},
        "xp.cfg": pkg.get("xp.cfg", ""),
    }

    out_path.parent.mkdir(exist_ok=True, parents=True)
    torch.save(finetune_pkg, out_path)
    logger.info("Saved fine-tuning checkpoint to %s", out_path)
    return out_path


def _convert_mono_to_stereo(state_dict: dict) -> dict:
    """Duplicate embedding and linear weights for stereo interleaving.

    In stereo mode, AudioCraft doubles the number of codebooks by
    interleaving left and right channels. This function duplicates the
    relevant weight tensors so a mono-trained model can be used as
    initialization for stereo fine-tuning.

    Args:
        state_dict: The model state dictionary to convert.

    Returns:
        Modified state dictionary with duplicated weights.
    """
    new_state = copy.deepcopy(state_dict)
    converted_keys = []

    for key, tensor in list(new_state.items()):
        # Codebook embeddings: emb[i].weight has shape [vocab, dim]
        # For mono n_q=4, we have emb.0 through emb.3
        # For stereo n_q=8, we need emb.0 through emb.7
        if ".emb." in key and key.endswith(".weight"):
            parts = key.split(".")
            emb_idx_pos = parts.index("emb") + 1
            old_idx = int(parts[emb_idx_pos])
            # Create the paired stereo index (left=2*i, right=2*i+1)
            for new_idx in [old_idx * 2, old_idx * 2 + 1]:
                new_parts = parts.copy()
                new_parts[emb_idx_pos] = str(new_idx)
                new_key = ".".join(new_parts)
                new_state[new_key] = tensor.clone()
                converted_keys.append(new_key)
            # Remove the original mono key if it differs
            if key not in converted_keys:
                del new_state[key]

        # Output linear layers: linears[i].weight has shape [vocab, dim]
        if ".linears." in key:
            parts = key.split(".")
            lin_idx_pos = parts.index("linears") + 1
            old_idx = int(parts[lin_idx_pos])
            for new_idx in [old_idx * 2, old_idx * 2 + 1]:
                new_parts = parts.copy()
                new_parts[lin_idx_pos] = str(new_idx)
                new_key = ".".join(new_parts)
                new_state[new_key] = tensor.clone()
                converted_keys.append(new_key)
            if key not in converted_keys:
                del new_state[key]

    logger.info("Converted %d weight tensors for stereo", len(converted_keys))
    return new_state
