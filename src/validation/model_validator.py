"""
Validate exported AudioCraft models by loading them and running a test generation.

After exporting, it is essential to verify that the model loads correctly
and produces valid audio output. This module loads a model from an export
directory using the high-level MusicGen API and runs a short generation.

Reference: audiocraft/models/musicgen.py:L57-94
"""

import logging
from pathlib import Path
import typing as tp

import torch

logger = logging.getLogger(__name__)


def validate_exported_model(
    export_dir: tp.Union[Path, str],
    test_description: str = "a calm piano melody with soft strings",
    duration: float = 3.0,
    device: tp.Optional[str] = None,
) -> dict:
    """Load an exported model and run a smoke-test generation.

    Attempts to load the model from ``export_dir`` using
    ``MusicGen.get_pretrained()`` and generates a short audio clip to
    verify the export integrity.

    Args:
        export_dir: Path to the directory containing ``state_dict.bin``
            and ``compression_state_dict.bin``.
        test_description: Text prompt for test generation.
        duration: Duration in seconds for the test generation.
        device: Device to load the model on (auto-detected if ``None``).

    Returns:
        A dict with validation results::

            {
                "success": bool,
                "sample_rate": int,
                "audio_shape": tuple,
                "duration_seconds": float,
                "error": str or None,
            }

    Example:
        >>> result = validate_exported_model("/exports/my_model/")
        >>> assert result["success"]
    """
    export_dir = Path(export_dir)
    result: dict = {
        "success": False,
        "sample_rate": None,
        "audio_shape": None,
        "duration_seconds": None,
        "error": None,
    }

    # Check expected files exist
    lm_path = export_dir / "state_dict.bin"
    comp_path = export_dir / "compression_state_dict.bin"

    if not lm_path.exists():
        result["error"] = f"Missing language model file: {lm_path}"
        logger.error(result["error"])
        return result

    if not comp_path.exists():
        result["error"] = f"Missing compression model file: {comp_path}"
        logger.error(result["error"])
        return result

    try:
        from audiocraft.models import MusicGen

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info("Loading exported model from %s on %s", export_dir, device)
        model = MusicGen.get_pretrained(str(export_dir), device=device)

        model.set_generation_params(duration=duration)
        logger.info(
            "Running test generation: '%s' (%.1fs)", test_description, duration
        )
        wav = model.generate([test_description])

        result["success"] = True
        result["sample_rate"] = model.sample_rate
        result["audio_shape"] = tuple(wav.shape)
        result["duration_seconds"] = wav.shape[-1] / model.sample_rate
        logger.info(
            "Validation passed: shape=%s, sr=%d, duration=%.2fs",
            result["audio_shape"],
            result["sample_rate"],
            result["duration_seconds"],
        )

    except ImportError:
        result["error"] = (
            "audiocraft package not installed. "
            "Install with: pip install audiocraft"
        )
        logger.error(result["error"])
    except Exception as e:
        result["error"] = f"Validation failed: {e}"
        logger.error(result["error"], exc_info=True)

    return result
