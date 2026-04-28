"""Shared pytest fixtures for the garment_classifier production test suite."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from garment_classifier.config import LABEL_MAP, MOBILENET_WEIGHTS_PATH


@pytest.fixture
def tmp_checkpoint(tmp_path: Path) -> Path:
    """Build a valid student checkpoint in tmp_path.

    Skips the test if MobileNet pretrained weights are absent, since
    LightweightModel requires them to initialise the backbone.
    """
    if not MOBILENET_WEIGHTS_PATH.is_file():
        pytest.skip(
            f"MobileNet weights absent at {MOBILENET_WEIGHTS_PATH}. "
            "Run scripts/download_assets.py first."
        )

    from garment_classifier.lightweight_model import LightweightModel

    model = LightweightModel()
    ckpt = {
        "student_state_dict": model.state_dict(),
        "label_map": {k: v for k, v in LABEL_MAP.items()},
        "model_config": model.get_model_config(),
    }
    path = tmp_path / "checkpoint_lightweight.pt"
    torch.save(ckpt, path)
    return path
