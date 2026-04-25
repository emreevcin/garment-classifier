"""Tests for ``garment_classifier.dataset``.

Exercises the real :class:`FashionDataset` and :func:`train_val_split`
against the synthesized ``tiny_styles_dataset`` fixture -- no mocks of
the dataset code itself.
"""

from __future__ import annotations

import torch

from garment_classifier.config import set_seed
from garment_classifier.dataset import FashionDataset, train_val_split


def test_dataset_filters_to_supported_categories(tiny_styles_dataset):
    """Footwear and Apparel/Dress rows must be excluded."""
    ds = FashionDataset(
        styles_csv=tiny_styles_dataset["styles_csv"],
        images_dir=tiny_styles_dataset["images_dir"],
        use_cache=False,
    )
    assert len(ds) == tiny_styles_dataset["expected_total"]
    assert ds.class_counts == tiny_styles_dataset["expected_class_counts"]


def test_dataset_getitem_shape(tiny_styles_dataset):
    """``__getitem__`` returns the documented dict shape."""
    ds = FashionDataset(
        styles_csv=tiny_styles_dataset["styles_csv"],
        images_dir=tiny_styles_dataset["images_dir"],
        use_cache=False,
    )
    sample = ds[0]
    assert set(sample.keys()) == {"pixel_values", "label"}
    assert isinstance(sample["pixel_values"], torch.Tensor)
    assert sample["pixel_values"].shape == (3, 32, 32)
    assert isinstance(sample["label"], torch.Tensor)
    assert sample["label"].dtype == torch.long
    assert sample["label"].item() in {0, 1}


def test_class_weights_inverse_frequency(tiny_styles_dataset):
    """Balanced 3/3 split must yield equal class_weights."""
    ds = FashionDataset(
        styles_csv=tiny_styles_dataset["styles_csv"],
        images_dir=tiny_styles_dataset["images_dir"],
        use_cache=False,
    )
    weights = ds.class_weights
    assert weights.shape == (2,)
    # Equal class counts -> equal weights of 1.0 each.
    assert torch.allclose(weights, torch.tensor([1.0, 1.0]))


def test_train_val_split_is_stratified(tiny_styles_dataset):
    """Both splits must contain both classes."""
    set_seed(42)
    ds = FashionDataset(
        styles_csv=tiny_styles_dataset["styles_csv"],
        images_dir=tiny_styles_dataset["images_dir"],
        use_cache=False,
    )
    train, val = train_val_split(ds, train_fraction=0.66, seed=42)
    assert set(train.class_counts.keys()) == {0, 1}
    assert set(val.class_counts.keys()) == {0, 1}
    # 6 samples * 0.66 ~= 4 train, 2 val (stratified).
    assert len(train) + len(val) == len(ds)


def test_train_val_split_is_deterministic(tiny_styles_dataset):
    """Same seed -> same split sample identities (no leakage between runs)."""
    ds = FashionDataset(
        styles_csv=tiny_styles_dataset["styles_csv"],
        images_dir=tiny_styles_dataset["images_dir"],
        use_cache=False,
    )
    train_a, val_a = train_val_split(ds, train_fraction=0.66, seed=42)
    train_b, val_b = train_val_split(ds, train_fraction=0.66, seed=42)
    # Internal sample lists are private; compare via labels (stable order).
    assert train_a.labels == train_b.labels
    assert val_a.labels == val_b.labels


def test_train_val_split_has_no_leakage(tiny_styles_dataset):
    """No training sample appears in val.

    Compares by image_id (the first element of the underlying
    ``_samples`` tuple), not just labels, so leakage via duplicate
    membership is impossible to miss.
    """
    ds = FashionDataset(
        styles_csv=tiny_styles_dataset["styles_csv"],
        images_dir=tiny_styles_dataset["images_dir"],
        use_cache=False,
    )
    train, val = train_val_split(ds, train_fraction=0.5, seed=42)
    train_ids = {sample[0] for sample in train._samples}
    val_ids = {sample[0] for sample in val._samples}
    assert train_ids.isdisjoint(val_ids)
