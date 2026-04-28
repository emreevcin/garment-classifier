"""Production configuration for garment_classifier.

Single source of truth for paths, class layout, and device selection.
No training params, no DINO paths, no external imports beyond torch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
WEIGHTS_DIR: Path = PROJECT_ROOT / "weights"
MOBILENET_WEIGHTS_DIR: Path = WEIGHTS_DIR / "mobilenet_v3_small"
MOBILENET_WEIGHTS_PATH: Path = MOBILENET_WEIGHTS_DIR / "mobilenet_v3_small.pth"


# ---------------------------------------------------------------------------
# Class layout
# ---------------------------------------------------------------------------

NUM_CLASSES: int = 2
LABEL_MAP: Dict[int, str] = {0: "top", 1: "bottom"}


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    """Return the best available torch device (MPS > CUDA > CPU)."""
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available() and mps.is_built():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
