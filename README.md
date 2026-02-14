# AudioCraft Model Export and Deployment

> Export trained AudioCraft models (MusicGen, AudioGen, EnCodec) from training checkpoints to lightweight, inference-ready formats.

## Overview

### What is this?

This toolkit handles the process of taking a trained AudioCraft model and packaging it for distribution or inference. Training checkpoints contain optimizer state, EMA weights, FSDP sharding metadata, and other artifacts that are unnecessary (and large) at inference time. This workflow strips all of that away, keeping only the model weights and configuration needed to generate audio.

### Why use this?

Training checkpoints can be several gigabytes larger than what is actually needed for inference. Without this workflow, you would need to manually extract the correct state dictionary keys, know the expected file naming conventions, pair the language model with its companion audio tokenizer, and verify everything loads correctly. This toolkit automates the entire process with proper error handling and validation.

### When to use this?

Use this workflow when you have finished training an AudioCraft model and need to:
- Create a release-ready model package for sharing or deployment
- Prepare a model for HuggingFace Hub upload
- Set up a model for fine-tuning (including mono-to-stereo conversion)
- Validate that an exported model produces correct output

**Example use cases:**
- Export a custom-trained MusicGen model for production inference
- Package a fine-tuned AudioGen model with its EnCodec tokenizer
- Convert a mono MusicGen checkpoint for stereo fine-tuning
- Validate an exported model before publishing to HuggingFace

---

## Quick Start

### Prerequisites

- Python 3.9+
- PyTorch 2.1+
- A trained AudioCraft checkpoint (from Dora training)
- `audiocraft` package (required only for the validation step)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-facebookresearch-audiocraft-model-export-and-deployment.git
cd workflow-facebookresearch-audiocraft-model-export-and-deployment
pip install -r requirements.txt
```

### Basic Usage

```bash
# Export a MusicGen model using a pretrained EnCodec tokenizer
python scripts/export_model.py \
    --checkpoint /path/to/musicgen/checkpoint.th \
    --output-dir /path/to/export/ \
    --compression-model facebook/encodec_32khz

# Validate the exported model
python scripts/validate_model.py \
    --export-dir /path/to/export/
```

---

## Project Structure

```
workflow-facebookresearch-audiocraft-model-export-and-deployment/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default export/validation parameters
├── src/
│   ├── __init__.py
│   ├── checkpoint/
│   │   ├── __init__.py
│   │   └── resolver.py           # Dora signature → checkpoint path resolution
│   ├── export/
│   │   ├── __init__.py
│   │   ├── lm_exporter.py        # Language model export (MusicGen/AudioGen)
│   │   └── compression_exporter.py  # EnCodec export (custom or pretrained ref)
│   ├── validation/
│   │   ├── __init__.py
│   │   └── model_validator.py    # Load-and-generate validation
│   └── utils/
│       ├── __init__.py
│       ├── directory.py           # Organize export files into loader layout
│       └── finetuning.py          # Fine-tuning checkpoint preparation
├── scripts/
│   ├── export_model.py           # Main export entry point
│   ├── validate_model.py         # Validation entry point
│   └── prepare_finetuning.py     # Fine-tuning prep entry point
└── tests/
    ├── __init__.py
    ├── test_checkpoint_resolver.py
    ├── test_export.py
    └── test_directory.py
```

**Why this structure?** The workflow has three distinct concerns: (1) exporting model weights, (2) organizing files for the loader, and (3) validating the result. Each maps to a `src/` sub-package. Checkpoint resolution is separated because it deals with Dora's experiment management system, which is orthogonal to the export logic itself. Scripts provide clean CLI entry points for each step.

---

## Configuration

The `config/default.yaml` file documents the conventions used by AudioCraft's model loaders.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `filenames.lm` | Expected LM export filename | `state_dict.bin` |
| `filenames.compression` | Expected compression export filename | `compression_state_dict.bin` |
| `validation.duration` | Test generation duration (seconds) | `3.0` |
| `finetuning.mono_n_q` | Number of codebooks for mono models | `4` |
| `finetuning.stereo_n_q` | Number of codebooks for stereo models | `8` |

---

## Detailed Usage

### Step-by-Step Guide

The export workflow follows six steps:

#### 1. Locate Training Checkpoint

Training checkpoints are stored by Dora under experiment signatures. Resolve the path:

```python
from src.checkpoint import resolve_checkpoint_path

path = resolve_checkpoint_path(
    "//sig/abc123",
    dora_xps_root="/checkpoints/xps",
    name="best",
)
# Returns: /checkpoints/xps/abc123/checkpoint_best.th
```

#### 2. Export Language Model

Strip training artifacts and keep only inference weights:

```python
from src.export import export_lm

export_lm(
    checkpoint_path="/xps/abc123/checkpoint.th",
    out_file="/exports/my_model/state_dict.bin",
)
```

This handles both standard and FSDP-trained checkpoints automatically.

#### 3. Export Compression Model

For a pretrained EnCodec (most common case):

```python
from src.export import export_pretrained_compression_model

export_pretrained_compression_model(
    "facebook/encodec_32khz",
    "/exports/my_model/compression_state_dict.bin",
)
```

For a custom-trained EnCodec:

```python
from src.export import export_encodec

export_encodec(
    "/xps/enc456/checkpoint.th",
    "/exports/my_model/compression_state_dict.bin",
)
```

#### 4. Organize Export Directory

The files must be in a single directory with specific names:

```python
from src.utils import organize_export_directory

organize_export_directory(
    lm_export_path="/tmp/lm.bin",
    compression_export_path="/tmp/comp.bin",
    output_dir="/releases/my_model/",
)
```

Or use the all-in-one script:

```bash
python scripts/export_model.py \
    --checkpoint /path/to/checkpoint.th \
    --output-dir /releases/my_model/ \
    --compression-model facebook/encodec_32khz
```

#### 5. Validate Exported Model

```bash
python scripts/validate_model.py \
    --export-dir /releases/my_model/ \
    --description "a lively jazz guitar solo" \
    --duration 5.0 \
    --save-audio test_output.wav
```

#### 6. Prepare Fine-tuning Checkpoints (Optional)

Convert a mono model for stereo fine-tuning:

```bash
python scripts/prepare_finetuning.py \
    --exported-checkpoint /exports/my_model/state_dict.bin \
    --output /finetune/checkpoint.th \
    --mono-to-stereo
```

### Advanced Options

Each script supports `--help` for full option documentation:

```bash
python scripts/export_model.py --help
python scripts/validate_model.py --help
python scripts/prepare_finetuning.py --help
```

**Environment variables:**
- `AUDIOCRAFT_CACHE_DIR` — Override the HuggingFace cache directory for model downloads during validation

---

## Development

### Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

Tests use fake checkpoints created in memory, so they do not require GPU access or a full AudioCraft installation.

### Code Style

The codebase uses standard Python conventions:
- Type hints on all public function signatures
- Google-style docstrings
- `logging` module for all output (no bare `print` statements in library code)

---

## References

- [AudioCraft Repository](https://github.com/facebookresearch/audiocraft) — Source implementation
- [AudioCraft API Docs](https://facebookresearch.github.io/audiocraft/api_docs/audiocraft/index.html) — Full API reference
- [MusicGen Paper](https://arxiv.org/abs/2306.05284) — Simple and Controllable Music Generation
- [Dora Documentation](https://github.com/facebookresearch/dora) — Experiment management framework

---

## License

This project is provided for educational and research purposes. The original AudioCraft source code is licensed under the Meta Platforms license. See the [AudioCraft repository](https://github.com/facebookresearch/audiocraft) for details.
