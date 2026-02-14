#!/usr/bin/env python3
"""
Export an AudioCraft model from a training checkpoint to inference format.

This script runs the full export pipeline:
  1. Locate the training checkpoint
  2. Export the language model (MusicGen/AudioGen/MAGNeT/JASCO)
  3. Export or reference the compression model (EnCodec)
  4. Organize files into the expected directory layout

Usage:
    # Export from a Dora experiment signature
    python scripts/export_model.py \\
        --checkpoint /path/to/xp/checkpoint.th \\
        --output-dir /path/to/export/ \\
        --compression-model facebook/encodec_32khz

    # Export with a custom-trained EnCodec
    python scripts/export_model.py \\
        --checkpoint /path/to/lm/checkpoint.th \\
        --output-dir /path/to/export/ \\
        --encodec-checkpoint /path/to/encodec/checkpoint.th

    # Show all options
    python scripts/export_model.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.export import export_lm, export_encodec, export_pretrained_compression_model
from src.utils.directory import organize_export_directory, LM_FILENAME, COMPRESSION_FILENAME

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
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the language model training checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to write the exported model files.",
    )

    comp_group = parser.add_mutually_exclusive_group(required=True)
    comp_group.add_argument(
        "--compression-model",
        type=str,
        help=(
            "Name of the pretrained compression model to reference "
            "(e.g., 'facebook/encodec_32khz'). Do NOT include '//pretrained/' prefix."
        ),
    )
    comp_group.add_argument(
        "--encodec-checkpoint",
        type=str,
        help="Path to a custom-trained EnCodec training checkpoint.",
    )

    parser.add_argument(
        "--audiocraft-version",
        type=str,
        default="unknown",
        help="AudioCraft version string to embed in the export metadata.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    tmp_dir = output_dir / "_tmp_export"
    tmp_dir.mkdir(exist_ok=True, parents=True)

    # Step 1: Export language model
    logger.info("Step 1/3: Exporting language model...")
    lm_tmp = tmp_dir / "lm_export.bin"
    export_lm(
        args.checkpoint,
        lm_tmp,
        audiocraft_version=args.audiocraft_version,
    )

    # Step 2: Export compression model
    logger.info("Step 2/3: Exporting compression model...")
    comp_tmp = tmp_dir / "comp_export.bin"
    if args.encodec_checkpoint:
        export_encodec(
            args.encodec_checkpoint,
            comp_tmp,
            audiocraft_version=args.audiocraft_version,
        )
    else:
        export_pretrained_compression_model(
            args.compression_model,
            comp_tmp,
            audiocraft_version=args.audiocraft_version,
        )

    # Step 3: Organize into final directory
    logger.info("Step 3/3: Organizing export directory...")
    organize_export_directory(lm_tmp, comp_tmp, output_dir, copy=True)

    # Clean up temp files
    lm_tmp.unlink(missing_ok=True)
    comp_tmp.unlink(missing_ok=True)
    tmp_dir.rmdir()

    logger.info("Export complete! Model ready at: %s", output_dir)
    logger.info("Load with: MusicGen.get_pretrained('%s')", output_dir)


if __name__ == "__main__":
    main()
