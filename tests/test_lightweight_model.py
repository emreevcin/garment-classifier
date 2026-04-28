"""Tests for :class:`LightweightModel` and :class:`LightweightInference`.

These tests do NOT depend on the (heavy) DINOv2 weights or on a real
copy of the Fashion Product Images dataset. They use ``torchvision``'s
MobileNetV3-Small architecture with locally-saved weights when
present, and skip otherwise.

Coverage:

* Construction without a weights file raises a clear FileNotFoundError.
* Forward pass on a (B, 3, 224, 224) tensor yields (B, num_classes).
* Round-trip ``LightweightTrainer`` checkpoint -> ``LightweightInference``
  works and respects the triple-anchor label-map validation.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from garment_classifier.config import MOBILENET_WEIGHTS_PATH


def _mobilenet_weights_available() -> bool:
    return Path(MOBILENET_WEIGHTS_PATH).is_file()


pytestmark = pytest.mark.skipif(
    not _mobilenet_weights_available(),
    reason=(
        "Skipping: MobileNetV3-Small weights not present at "
        f"{MOBILENET_WEIGHTS_PATH}. Run "
        "`python scripts/download_assets.py` to enable."
    ),
)


def test_lightweight_model_missing_weights_raises(tmp_path: Path) -> None:
    """If the weights file is absent, construction raises with guidance."""
    from garment_classifier.lightweight_model import LightweightModel

    bogus = tmp_path / "does_not_exist.pth"
    with pytest.raises(FileNotFoundError, match="download_assets"):
        LightweightModel(weights_path=bogus)


def test_lightweight_model_forward_shape() -> None:
    """Forward pass must return ``(B, num_classes)`` logits."""
    from garment_classifier.lightweight_model import LightweightModel

    model = LightweightModel().eval()
    pixel_values = torch.zeros(2, 3, 224, 224)
    with torch.inference_mode():
        logits = model(pixel_values)
    assert logits.shape == (2, 2)


def test_lightweight_model_get_model_config_keys() -> None:
    from garment_classifier.lightweight_model import LightweightModel

    cfg = LightweightModel().get_model_config()
    assert cfg["architecture"] == "mobilenet_v3_small"
    assert cfg["num_classes"] == 2
    assert cfg["head_in_features"] == 1024
    assert cfg["pretrained"] == "imagenet1k_v1"


def test_lightweight_inference_round_trip(tmp_path: Path, monkeypatch) -> None:
    """Train -> save -> load -> predict round-trip on a black image.

    Skips if MobileNet weights are missing; otherwise validates the
    full v1.1.0 inference path end-to-end without going through the
    real dataset (we save a checkpoint manually and read it back).
    """
    from garment_classifier.lightweight_model import LightweightModel
    from garment_classifier.lightweight_api import LightweightInference

    # The conftest stub_image_processor fixture replaces
    # ``garment_classifier.config.load_image_processor``. Re-bind the
    # symbol on the lightweight_api module too so its ``from ... import
    # load_image_processor`` reference picks up the test processor.
    from garment_classifier.config import load_image_processor

    monkeypatch.setattr(
        "garment_classifier.lightweight_api.load_image_processor",
        load_image_processor,
    )

    model = LightweightModel()
    checkpoint = {
        "student_state_dict": model.state_dict(),
        "label_map": {0: "top", 1: "bottom"},
        "model_config": model.get_model_config(),
        "config_snapshot": {
            "num_epochs": 0,
            "batch_size": 1,
            "learning_rate": 1e-4,
            "weight_decay": 1e-2,
            "train_class_counts": {0: 1, 1: 1},
            "val_class_counts": {0: 1, 1: 1},
            "planned_train_steps": 0,
            "actual_train_steps": 0,
            "distillation": None,
        },
    }
    ckpt_path = tmp_path / "ck.pt"
    torch.save(checkpoint, ckpt_path)

    infer = LightweightInference(ckpt_path, device=torch.device("cpu"))
    image_path = tmp_path / "img.jpg"
    Image.new("RGB", (32, 32), color=(0, 0, 0)).save(image_path, "JPEG")
    result = infer.predict(image_path)

    assert set(result.keys()) == {"label", "confidence", "latency"}
    assert result["label"] in ("top", "bottom")
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["latency"] >= 0.0


def test_lightweight_inference_rejects_bad_label_map(
    tmp_path: Path, monkeypatch
) -> None:
    """A checkpoint with a swapped label map must be rejected."""
    from garment_classifier.lightweight_model import LightweightModel
    from garment_classifier.lightweight_api import LightweightInference

    model = LightweightModel()
    checkpoint = {
        "student_state_dict": model.state_dict(),
        "label_map": {0: "bottom", 1: "top"},  # SWAPPED
        "model_config": model.get_model_config(),
        "config_snapshot": {},
    }
    ckpt_path = tmp_path / "ck.pt"
    torch.save(checkpoint, ckpt_path)

    with pytest.raises(RuntimeError, match="label_map"):
        LightweightInference(ckpt_path, device=torch.device("cpu"))


def test_lightweight_inference_rejects_missing_keys(
    tmp_path: Path,
) -> None:
    """A checkpoint missing required keys must be rejected with guidance."""
    from garment_classifier.lightweight_api import LightweightInference

    ckpt_path = tmp_path / "ck.pt"
    torch.save({"label_map": {0: "top", 1: "bottom"}}, ckpt_path)
    with pytest.raises(RuntimeError, match="missing required keys"):
        LightweightInference(ckpt_path, device=torch.device("cpu"))
