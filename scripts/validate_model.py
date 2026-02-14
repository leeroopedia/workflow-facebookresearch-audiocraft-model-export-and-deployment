#!/usr/bin/env python3
"""
Validate an exported AudioCraft model by loading it and running a test generation.

Usage:
    python scripts/validate_model.py --export-dir /path/to/export/

    # With custom test prompt
    python scripts/validate_model.py \\
        --export-dir /path/to/export/ \\
        --description "an upbeat electronic track" \\
        --duration 5.0

    # Save the test audio output
    python scripts/validate_model.py \\
        --export-dir /path/to/export/ \\
        --save-audio /path/to/test_output.wav

    python scripts/validate_model.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.validation import validate_exported_model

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
        "--export-dir",
        type=str,
        required=True,
        help="Path to the exported model directory.",
    )
    parser.add_argument(
        "--description",
        type=str,
        default="a calm piano melody with soft strings",
        help="Text prompt for test generation.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=3.0,
        help="Duration in seconds for test generation (default: 3.0).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run on ('cpu', 'cuda'). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--save-audio",
        type=str,
        default=None,
        help="If provided, save the generated test audio to this path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    result = validate_exported_model(
        export_dir=args.export_dir,
        test_description=args.description,
        duration=args.duration,
        device=args.device,
    )

    if result["success"]:
        logger.info("Validation PASSED")
        logger.info("  Sample rate: %d Hz", result["sample_rate"])
        logger.info("  Audio shape: %s", result["audio_shape"])
        logger.info("  Duration:    %.2f s", result["duration_seconds"])

        if args.save_audio:
            try:
                import torchaudio
                from audiocraft.models import MusicGen

                model = MusicGen.get_pretrained(args.export_dir, device=args.device)
                model.set_generation_params(duration=args.duration)
                wav = model.generate([args.description])
                torchaudio.save(
                    args.save_audio,
                    wav[0].cpu(),
                    sample_rate=model.sample_rate,
                )
                logger.info("Test audio saved to %s", args.save_audio)
            except Exception as e:
                logger.warning("Could not save audio: %s", e)
    else:
        logger.error("Validation FAILED: %s", result["error"])
        sys.exit(1)

    # Print summary as JSON for scripting
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
