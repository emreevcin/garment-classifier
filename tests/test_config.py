"""Tests for ``garment_classifier.config``."""

from __future__ import annotations

import random

import torch

from garment_classifier.config import (
    INVERSE_LABEL_MAP,
    LABEL_MAP,
    NUM_CLASSES,
    RANDOM_SEED,
    SUBCATEGORY_TO_LABEL,
    get_device,
    set_seed,
)


def test_label_map_canonical_anchor():
    """LABEL_MAP must match the canonical {0: 'top', 1: 'bottom'} anchor.

    This invariant is asserted in three places at runtime
    (``GarmentInference._CANONICAL_LABEL_MAP``); the test pins it at
    static-analysis time too so a refactor that flips the mapping
    cannot ship green.
    """
    assert LABEL_MAP == {0: "top", 1: "bottom"}
    assert INVERSE_LABEL_MAP == {"top": 0, "bottom": 1}
    assert NUM_CLASSES == 2


def test_subcategory_to_label_consistent():
    """Topwear -> 0 and Bottomwear -> 1 must agree with LABEL_MAP."""
    assert LABEL_MAP[SUBCATEGORY_TO_LABEL["Topwear"]] == "top"
    assert LABEL_MAP[SUBCATEGORY_TO_LABEL["Bottomwear"]] == "bottom"


def test_get_device_returns_torch_device():
    """``get_device()`` must always return a :class:`torch.device`."""
    device = get_device()
    assert isinstance(device, torch.device)
    assert device.type in {"cpu", "cuda", "mps"}


def test_set_seed_is_deterministic_for_python_random():
    """Same seed -> same sequence from Python's ``random`` module."""
    set_seed(RANDOM_SEED)
    a = [random.random() for _ in range(5)]
    set_seed(RANDOM_SEED)
    b = [random.random() for _ in range(5)]
    assert a == b


def test_set_seed_is_deterministic_for_torch():
    """Same seed -> same tensors from torch."""
    set_seed(RANDOM_SEED)
    a = torch.randn(8)
    set_seed(RANDOM_SEED)
    b = torch.randn(8)
    assert torch.equal(a, b)


def test_set_seed_idempotent():
    """Calling ``set_seed`` twice with the same seed is harmless."""
    set_seed(RANDOM_SEED)
    set_seed(RANDOM_SEED)
    a = torch.randn(4)
    set_seed(RANDOM_SEED)
    b = torch.randn(4)
    assert torch.equal(a, b)
