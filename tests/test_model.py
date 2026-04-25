"""Integration tests for ``garment_classifier.model.GarmentModel``.

These tests need the locally-saved DINOv2 weights at
``./weights/dinov2-large/``. When the directory is absent (CI, fresh
clone before ``download_assets.py`` is run), the entire module is
collected-but-skipped via ``pytest.skip``.

The tests still exercise *real* code paths -- no mocking of the
backbone -- so when run on a developer machine with weights present,
they catch real architecture regressions.
"""

from __future__ import annotations

import pytest

from garment_classifier.config import DINOV2_DIR


pytestmark = pytest.mark.skipif(
    not DINOV2_DIR.is_dir(),
    reason="DINOv2 weights not downloaded; skipping integration tests.",
)


def test_model_constructs_and_forwards_on_cpu():
    """Sanity: build the model and run one forward pass on CPU."""
    import torch

    from garment_classifier.model import GarmentModel

    model = GarmentModel().to(torch.device("cpu"))
    model.eval()
    pixel_values = torch.zeros(1, 3, 224, 224)
    with torch.inference_mode():
        logits = model(pixel_values)
    assert logits.shape == (1, 2)


def test_model_rejects_negative_lora_rank():
    """Range validation in ``GarmentModel.__init__`` must reject."""
    from garment_classifier.model import GarmentModel

    with pytest.raises(ValueError, match="lora_rank"):
        GarmentModel(lora_rank=-1)


def test_model_rejects_dropout_one():
    """``head_dropout`` must be < 1.0."""
    from garment_classifier.model import GarmentModel

    with pytest.raises(ValueError, match="head_dropout"):
        GarmentModel(head_dropout=1.0)


def test_target_modules_must_exist():
    """Bogus LoRA target names must raise before peft silently no-ops."""
    from garment_classifier.model import GarmentModel

    with pytest.raises(RuntimeError, match="not found in DINOv2"):
        GarmentModel(target_modules=["definitely_not_a_real_module_name"])


def test_lora_actually_attached():
    """Every constructed model must have trainable LoRA parameters."""
    from garment_classifier.model import GarmentModel

    model = GarmentModel()
    trainable = model.trainable_parameters()
    assert len(trainable) > 0
    # At least one parameter name must contain the LoRA marker.
    assert any(
        "lora_" in name
        for name, p in model.named_parameters()
        if p.requires_grad
    )
