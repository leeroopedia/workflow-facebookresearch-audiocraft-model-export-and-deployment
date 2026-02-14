#!/usr/bin/env python3
"""
Prepare an exported AudioCraft checkpoint for fine-tuning.

Handles special cases like converting a mono model to stereo by duplicating
codebook embedding and linear layer weights.

Usage:
    # Basic fine-tuning preparation
    python scripts/prepare_finetuning.py \\
        --exported-checkpoint /path/to/export/state_dict.bin \\
        --output /path/to/finetune/checkpoint.th

    # Mono to stereo conversion
    python scripts/prepare_finetuning.py \\
        --exported-checkpoint /path/to/export/state_dict.bin \\
        --output /path/to/finetune/checkpoint.th \\
        --mono-to-stereo

    python scripts/prepare_finetuning.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.finetuning import prepare_finetuning_checkpoint

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--exported-checkpoint",
        type=str,
        required=True,
        help="Path to the exported LM checkpoint (e.g., state_dict.bin).",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to write the fine-tuning checkpoint.",
    )
    parser.add_argument(
        "--mono-to-stereo",
        action="store_true",
        help="Convert mono model weights for stereo fine-tuning (n_q 4 -> 8).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    prepare_finetuning_checkpoint(
        exported_path=args.exported_checkpoint,
        out_path=args.output,
        mono_to_stereo=args.mono_to_stereo,
    )

    logger.info("Fine-tuning checkpoint ready at: %s", args.output)
    if args.mono_to_stereo:
        logger.info(
            "Use as continue_from='%s' (without //pretrained/ prefix)", args.output
        )


if __name__ == "__main__":
    main()
