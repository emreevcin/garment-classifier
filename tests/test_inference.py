"""Tests for LightweightInference — production inference API."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from garment_classifier.config import LABEL_MAP, MOBILENET_WEIGHTS_PATH
from garment_classifier.lightweight_api import LightweightInference


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_rgb_image() -> Image.Image:
    return Image.new("RGB", (224, 224), color=(128, 64, 32))


def _make_numpy_image() -> np.ndarray:
    return np.zeros((224, 224, 3), dtype=np.uint8)


def _save_bad_checkpoint(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "bad_checkpoint.pt"
    torch.save(payload, path)
    return path


# ---------------------------------------------------------------------------
# Tests that do NOT require real MobileNet weights
# ---------------------------------------------------------------------------

def test_missing_checkpoint_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        LightweightInference(tmp_path / "nonexistent.pt")


def test_missing_keys_raises(tmp_path: Path) -> None:
    path = _save_bad_checkpoint(tmp_path, {"student_state_dict": {}})
    with pytest.raises(RuntimeError, match="missing required keys"):
        LightweightInference(path)


def test_bad_label_map_raises(tmp_path: Path) -> None:
    path = _save_bad_checkpoint(
        tmp_path,
        {
            "student_state_dict": {},
            "label_map": {0: "bottom", 1: "top"},  # swapped
            "model_config": {"num_classes": 2, "architecture": "mobilenet_v3_small",
                             "head_in_features": 1024, "pretrained": "imagenet1k_v1"},
        },
    )
    with pytest.raises(RuntimeError, match="label_map"):
        LightweightInference(path)


# ---------------------------------------------------------------------------
# Tests that require real MobileNet weights (skip when absent)
# ---------------------------------------------------------------------------

def test_predict_output_schema_pil(tmp_checkpoint: Path) -> None:
    infer = LightweightInference(tmp_checkpoint)
    result = infer.predict(_make_rgb_image())
    assert set(result.keys()) == {"label", "confidence"}


def test_predict_output_schema_numpy(tmp_checkpoint: Path) -> None:
    infer = LightweightInference(tmp_checkpoint)
    result = infer.predict(_make_numpy_image())
    assert set(result.keys()) == {"label", "confidence"}


def test_predict_label_is_valid(tmp_checkpoint: Path) -> None:
    infer = LightweightInference(tmp_checkpoint)
    result = infer.predict(_make_rgb_image())
    assert result["label"] in set(LABEL_MAP.values())


def test_predict_confidence_range(tmp_checkpoint: Path) -> None:
    infer = LightweightInference(tmp_checkpoint)
    result = infer.predict(_make_rgb_image())
    assert 0.0 <= result["confidence"] <= 1.0


def test_predict_bad_input_type_raises(tmp_checkpoint: Path) -> None:
    infer = LightweightInference(tmp_checkpoint)
    with pytest.raises(TypeError):
        infer.predict("not_an_image")  # type: ignore[arg-type]
