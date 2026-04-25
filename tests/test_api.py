"""Tests for ``garment_classifier.api.GarmentInference``.

The full ``GarmentInference`` constructor builds a real
:class:`GarmentModel`, which requires DINOv2 weights -- not available
in CI. These tests therefore exercise the *checkpoint-validation*
code paths (``_safe_load_checkpoint``, label-map anchor) directly,
plus the ``predict()`` output schema by building a minimal stand-in
:class:`GarmentInference` instance whose model is a tiny
:class:`torch.nn.Module` with a fixed forward.

That stand-in approach keeps the tests honest about the exact
API surface (schema, types, label values) while avoiding the need
for ~1.3 GB of pretrained weights in the test env.
"""

from __future__ import annotations

import pytest
import torch

from garment_classifier.api import GarmentInference
from garment_classifier.config import LABEL_MAP


# ---------------------------------------------------------------------------
# Checkpoint-loading validation (operates on raw dicts; no model needed)
# ---------------------------------------------------------------------------


def test_safe_load_checkpoint_round_trips(tmp_path, fake_checkpoint_dict):
    """A well-formed checkpoint loads back as the same dict."""
    path = tmp_path / "ckpt.pt"
    torch.save(fake_checkpoint_dict, path)
    loaded = GarmentInference._safe_load_checkpoint(path)
    assert set(loaded.keys()) == set(fake_checkpoint_dict.keys())
    assert loaded["label_map"] == fake_checkpoint_dict["label_map"]


# ---------------------------------------------------------------------------
# predict() output schema and label values
# ---------------------------------------------------------------------------


class _StubModel(torch.nn.Module):
    """Tiny model whose forward returns fixed logits.

    Keeps GarmentInference's full forward path exercised end-to-end
    (image -> processor -> tensor -> forward -> softmax -> dict)
    without requiring a real DINOv2 backbone.
    """

    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self._logits = logits

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self._logits


def _make_inference_with_stub_model(stub_model: _StubModel) -> GarmentInference:
    """Build a GarmentInference and swap in a stub model.

    ``GarmentInference.__init__`` requires a real checkpoint and a
    real GarmentModel. We construct it lazily by bypassing __init__
    via ``__new__`` and populating only the attributes ``predict()``
    actually reads.
    """
    from garment_classifier.config import load_image_processor

    inst = GarmentInference.__new__(GarmentInference)
    inst.model = stub_model
    inst.device = torch.device("cpu")
    inst._label_map = dict(LABEL_MAP)
    inst._processor = load_image_processor()
    return inst


def _write_test_jpeg(path) -> None:
    """Write a small RGB JPEG used by predict() tests."""
    from PIL import Image

    Image.new("RGB", (32, 32), color=(127, 127, 127)).save(path, format="JPEG")


def test_predict_schema_and_types(tmp_path):
    """predict() returns exactly {label, confidence, latency} with correct types."""
    img = tmp_path / "x.jpg"
    _write_test_jpeg(img)

    # Strong "top" prediction.
    stub = _StubModel(torch.tensor([[10.0, -10.0]]))
    infer = _make_inference_with_stub_model(stub)
    result = infer.predict(img)

    assert set(result.keys()) == {"label", "confidence", "latency"}
    assert isinstance(result["label"], str)
    assert isinstance(result["confidence"], float)
    assert isinstance(result["latency"], float)


def test_predict_label_values_only_top_or_bottom(tmp_path):
    """Predicted label must be exactly 'top' or 'bottom'."""
    img = tmp_path / "x.jpg"
    _write_test_jpeg(img)

    for logits, expected_label in (
        (torch.tensor([[10.0, -10.0]]), "top"),
        (torch.tensor([[-10.0, 10.0]]), "bottom"),
    ):
        stub = _StubModel(logits)
        infer = _make_inference_with_stub_model(stub)
        result = infer.predict(img)
        assert result["label"] == expected_label
        assert result["label"] in {"top", "bottom"}
        # Confidence is the softmax of the winning logit; with +/-10
        # it's effectively 1.0.
        assert 0.0 <= result["confidence"] <= 1.0
        assert result["confidence"] > 0.99


def test_predict_label_matches_argmax(tmp_path):
    """The returned label corresponds to argmax of the model's logits."""
    img = tmp_path / "x.jpg"
    _write_test_jpeg(img)

    logits = torch.tensor([[2.0, 3.5]])
    stub = _StubModel(logits)
    infer = _make_inference_with_stub_model(stub)
    result = infer.predict(img)

    expected_idx = int(logits.argmax(dim=-1).item())
    assert result["label"] == LABEL_MAP[expected_idx]


def test_predict_missing_image_raises(tmp_path):
    """A non-existent image path raises ``FileNotFoundError``."""
    stub = _StubModel(torch.tensor([[1.0, 0.0]]))
    infer = _make_inference_with_stub_model(stub)
    with pytest.raises(FileNotFoundError):
        infer.predict(tmp_path / "does_not_exist.jpg")


def test_predict_runs_on_cpu_device(tmp_path):
    """Sanity: inference completes without any CUDA/MPS dependency.

    The stub model lives on CPU; the device is explicitly CPU. The test
    must pass on a host with no accelerator drivers installed.
    """
    img = tmp_path / "x.jpg"
    _write_test_jpeg(img)
    stub = _StubModel(torch.tensor([[5.0, -5.0]]))
    infer = _make_inference_with_stub_model(stub)
    assert infer.device == torch.device("cpu")
    assert infer.predict(img)["label"] == "top"


def test_sync_device_is_noop_on_cpu():
    """``_sync_device`` returns immediately on CPU; never touches CUDA/MPS."""
    stub = _StubModel(torch.tensor([[1.0, 0.0]]))
    infer = _make_inference_with_stub_model(stub)
    # Should not raise even on a host without CUDA / MPS.
    infer._sync_device()
