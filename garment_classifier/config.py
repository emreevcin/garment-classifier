"""Centralized configuration for the garment classifier.

This module is the single source of truth for:

* Filesystem paths (weights, data, logs, checkpoints).
* Model and LoRA hyperparameters.
* Training hyperparameters.
* Random seed for reproducibility.
* Device selection (:func:`get_device`).
* The shared :class:`AutoImageProcessor` (:func:`load_image_processor`).

Nothing in this module performs network I/O. The image processor is
loaded strictly from the local ``./weights/dinov2-large`` directory; if
that directory is missing, an explicit :class:`FileNotFoundError` is
raised pointing the caller to ``scripts/download_assets.py``.

No other module in the package may hardcode paths or hyperparameters.
All values defined here can be overridden by CLI flags in
:mod:`garment_classifier.cli`.
"""

from __future__ import annotations

import os
import random
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoImageProcessor


# ---------------------------------------------------------------------------
# Filesystem paths
# ---------------------------------------------------------------------------

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
"""Absolute path to the repository root (parent of the package directory)."""

WEIGHTS_DIR: Path = PROJECT_ROOT / "weights"
"""Local directory holding all model artifacts. Must exist offline."""

DINOV2_DIR: Path = WEIGHTS_DIR / "dinov2-large"
"""Local DINOv2 backbone directory.

Expected contents (populated once by ``scripts/download_assets.py``):

* ``config.json``
* ``model.safetensors`` (or ``pytorch_model.bin``)
* ``preprocessor_config.json``
"""

DATA_DIR: Path = PROJECT_ROOT / "data"
"""Root directory for the Fashion Product Images (Small) dataset."""

STYLES_CSV: Path = DATA_DIR / "styles.csv"
"""Path to the dataset metadata CSV."""

IMAGES_DIR: Path = DATA_DIR / "images"
"""Directory containing dataset images, each named ``<id>.jpg``."""

CLOTH_JSON: Path = DATA_DIR / "vitonhd_train_tagged.json"
"""VITON-HD-style tagged-cloth metadata JSON (optional secondary source)."""

CLOTH_IMAGES_DIR: Path = DATA_DIR / "cloth"
"""Directory of clean isolated-cloth images named ``<file_name>``."""

MAX_NEW_DATA_FRACTION: float = 0.6
"""Upper bound on the fraction of merged samples drawn from the new source.

Enforced by :func:`~garment_classifier.merged_dataset.build_merged_splits`
via stratified downsampling of the new source (never upsampling, never
dropping the original source). 0.6 means: of every 10 merged samples,
at most 6 may come from the cloth dataset.
"""

MIN_PER_CLASS_F1: float = 0.3
"""Minority-class F1 floor. If end-of-training validation F1 for any
class drops below this value, the trainer raises ``RuntimeError`` so
the run fails explicitly rather than delivering a silently degenerate
model. 0.3 is a loose floor intended to catch "always predicts TOP"
collapse, not to judge overall quality.
"""

RESULTS_DIR: Path = PROJECT_ROOT / "results"
"""Directory for evaluation outputs and training logs.

Kept separate from :data:`WEIGHTS_DIR` so that:

* model artifacts (checkpoints, pretrained backbones) live in one
  place and can be archived / shared independently;
* per-run training logs and evaluation matrices live in another and
  do not pollute the model-artifact directory.
"""

METRICS_LOG: Path = RESULTS_DIR / "metrics_log.csv"
"""Per-epoch scalar metrics log written by the trainer."""

CONFUSION_MATRIX_PATH: Path = RESULTS_DIR / "confusion_matrix_final.json"
"""Final-epoch confusion matrix written by the trainer."""

CHECKPOINT_PATH: Path = WEIGHTS_DIR / "checkpoint.pt"
"""Trained checkpoint (LoRA adapters + head + metadata)."""

# ---------------------------------------------------------------------------
# v1.1.0: lightweight student + distillation paths (additive only).
# ---------------------------------------------------------------------------

MOBILENET_WEIGHTS_DIR: Path = WEIGHTS_DIR / "mobilenet_v3_small"
"""Local directory holding the pretrained MobileNetV3-Small state dict.

Populated once by :mod:`scripts.download_assets`. Mirrors the
"real-files, no-symlinks" contract used by :data:`DINOV2_DIR` so the
student model can be reconstructed in fully air-gapped environments.
"""

MOBILENET_WEIGHTS_PATH: Path = MOBILENET_WEIGHTS_DIR / "mobilenet_v3_small.pth"
"""Pretrained MobileNetV3-Small ImageNet (V1) state-dict file."""

LIGHTWEIGHT_CHECKPOINT_PATH: Path = WEIGHTS_DIR / "checkpoint_lightweight.pt"
"""Trained-from-scratch (top of pretrained) MobileNet baseline checkpoint."""

DISTILLED_CHECKPOINT_PATH: Path = WEIGHTS_DIR / "checkpoint_distilled.pt"
"""MobileNet student checkpoint trained via DINOv2 knowledge distillation."""

COMPARISON_JSON_PATH: Path = RESULTS_DIR / "comparison.json"
"""Multi-model comparison (DINO vs lightweight vs distilled) as JSON."""

COMPARISON_MD_PATH: Path = RESULTS_DIR / "comparison.md"
"""Human-readable Markdown comparison table."""


# ---------------------------------------------------------------------------
# Model identity and class layout
# ---------------------------------------------------------------------------

DINOV2_MODEL_ID: str = "facebook/dinov2-large"
"""Hugging Face model id. Used ONLY by ``scripts/download_assets.py``."""

NUM_CLASSES: int = 2

LABEL_MAP: Dict[int, str] = {0: "top", 1: "bottom"}
"""Integer label -> human-readable class name."""

INVERSE_LABEL_MAP: Dict[str, int] = {v: k for k, v in LABEL_MAP.items()}
"""Human-readable class name -> integer label."""

# Mapping from raw ``subCategory`` strings in styles.csv to integer labels.
SUBCATEGORY_TO_LABEL: Dict[str, int] = {"Topwear": 0, "Bottomwear": 1}


# ---------------------------------------------------------------------------
# LoRA configuration
# ---------------------------------------------------------------------------

LORA_RANK: int = 8
LORA_ALPHA: int = 16
LORA_DROPOUT: float = 0.05

LORA_TARGET_MODULES: List[str] = ["query", "key", "value"]
"""DINOv2 (Hugging Face ``transformers`` implementation) uses three
separate linear projections per attention block, not a fused ``qkv``.

The :class:`~garment_classifier.model.GarmentModel` verifies these
names exist on the loaded backbone before applying LoRA, and asserts
adapters were actually attached afterwards. With ``DINOv2-large``
(24 transformer blocks), this produces ``24 * 3 = 72`` LoRA injection
sites; the post-wrap site count must equal that figure exactly.
"""


# ---------------------------------------------------------------------------
# Classification head
# ---------------------------------------------------------------------------

HEAD_HIDDEN_DIM: int = 512
HEAD_DROPOUT: float = 0.1


# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------

LEARNING_RATE: float = 1e-4
WEIGHT_DECAY: float = 1e-2
BATCH_SIZE: int = 32
NUM_EPOCHS: int = 5
NUM_WORKERS: int = 4


# ---------------------------------------------------------------------------
# v1.1.0: knowledge-distillation hyperparameters.
# ---------------------------------------------------------------------------

DISTILLATION_TEMPERATURE: float = 4.0
"""Softmax temperature applied to teacher and student logits in the KL term.

Higher T softens the teacher's distribution and exposes more
relative-class structure; the canonical Hinton 2015 default is 4.
"""

DISTILLATION_ALPHA: float = 0.5
"""Weight on the hard-label CE term; ``(1 - alpha)`` weights the KL term."""


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

RANDOM_SEED: int = 42
TRAIN_VAL_SPLIT: float = 0.8


# ---------------------------------------------------------------------------
# Runtime helpers
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    """Select the best available torch device.

    Priority: Apple Silicon MPS, then NVIDIA CUDA, then CPU. The same
    helper is used by training, validation and inference to guarantee
    consistent device placement across the pipeline.

    Returns:
        torch.device: ``mps`` if Apple Silicon GPU is available and the
        backend was built into PyTorch; ``cuda`` if an NVIDIA GPU is
        visible to PyTorch; ``cpu`` otherwise.
    """
    mps_backend = getattr(torch.backends, "mps", None)
    if (
        mps_backend is not None
        and mps_backend.is_available()
        and mps_backend.is_built()
    ):
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Seed every relevant RNG for deterministic behavior.

    Seeds Python ``random``, NumPy, PyTorch (CPU + active accelerator)
    and pins ``PYTHONHASHSEED`` so DataLoader worker processes inherit
    a deterministic hash seed.

    Args:
        seed: Integer seed value. Defaults to :data:`RANDOM_SEED` (42).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Required for thesis-grade reproducibility on CUDA. Slightly
        # slower than the default; acceptable for a research workflow.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    mps_module = getattr(torch, "mps", None)
    if mps_module is not None and hasattr(mps_module, "manual_seed"):
        mps_module.manual_seed(seed)


@lru_cache(maxsize=1)
def load_image_processor() -> AutoImageProcessor:
    """Load and cache the locally-saved DINOv2 image processor.

    The processor is the SOLE source of truth for image preprocessing.
    Both training (:mod:`garment_classifier.dataset`) and inference
    (:mod:`garment_classifier.api`) consume the same cached instance,
    guaranteeing train/inference parity.

    Returns:
        AutoImageProcessor: Processor configured exactly as in the
        published DINOv2 release (resize, center-crop, normalize).

    Raises:
        FileNotFoundError: If :data:`DINOV2_DIR` does not exist or is
            missing ``preprocessor_config.json``. The error message
            instructs the caller to run
            ``python scripts/download_assets.py`` once with network
            access to populate the directory.
    """
    if not DINOV2_DIR.is_dir():
        raise FileNotFoundError(
            f"DINOv2 weights directory not found at {DINOV2_DIR}. "
            "Run `python scripts/download_assets.py` once with network "
            "access to populate it."
        )
    if not (DINOV2_DIR / "preprocessor_config.json").is_file():
        raise FileNotFoundError(
            f"Missing preprocessor_config.json in {DINOV2_DIR}. "
            "The image processor cannot be reconstructed. Re-run "
            "`python scripts/download_assets.py`."
        )
    return AutoImageProcessor.from_pretrained(
        str(DINOV2_DIR), local_files_only=True
    )
