"""Tests for ``garment_classifier.merged_dataset``.

Exercises the real :func:`build_merged_splits` against the synthesized
fashion + cloth fixtures. No mocks of the merge logic -- the merge math
is exactly what ships in production, validated end-to-end.
"""

from __future__ import annotations

from garment_classifier.cloth_dataset import ClothDataset
from garment_classifier.dataset import FashionDataset, train_val_split
from garment_classifier.merged_dataset import (
    build_merged_splits,
)


def _build_inputs(tiny_styles_dataset, tiny_cloth_dataset):
    fashion = FashionDataset(
        styles_csv=tiny_styles_dataset["styles_csv"],
        images_dir=tiny_styles_dataset["images_dir"],
        use_cache=False,
    )
    cloth = ClothDataset(
        json_path=tiny_cloth_dataset["json_path"],
        images_dir=tiny_cloth_dataset["images_dir"],
        use_cache=False,
    )
    return fashion, cloth


def test_merge_preserves_all_fashion_train_samples(
    tiny_styles_dataset, tiny_cloth_dataset
):
    """Refinement must NOT undersample existing fashion data."""
    fashion, cloth = _build_inputs(tiny_styles_dataset, tiny_cloth_dataset)
    train, _ = build_merged_splits(
        fashion_dataset=fashion,
        cloth_dataset=cloth,
        train_fraction=0.5,
        seed=42,
    )
    # Compare per-class counts with the independent, unmerged split.
    expected, _ = train_val_split(fashion, train_fraction=0.5, seed=42)
    assert train.source_contributions()[0] == expected.class_counts


def test_merge_does_not_exceed_ratio_cap(
    tiny_styles_dataset, tiny_cloth_dataset
):
    """Merged train top:bottom ratio must not exceed the cap.

    With balanced fixtures (3:3), the implicit cap is 1.0. Adding
    cloth that includes 2 tops and 2 bottoms preserves that.
    """
    fashion, cloth = _build_inputs(tiny_styles_dataset, tiny_cloth_dataset)
    train, _ = build_merged_splits(
        fashion_dataset=fashion,
        cloth_dataset=cloth,
        train_fraction=0.5,
        seed=42,
    )
    counts = train.class_counts
    if counts.get(1, 0):
        ratio = counts[0] / counts[1]
    else:
        ratio = float("inf")
    # Original fashion train ratio with seed=42 + 0.5 split is 1:1.
    # Merged must be no worse than 1:1. Floating tolerance.
    assert ratio <= 1.0 + 1e-6


def test_merge_keeps_both_classes_present(
    tiny_styles_dataset, tiny_cloth_dataset
):
    """Class collapse is impossible -- both train and val have both."""
    fashion, cloth = _build_inputs(tiny_styles_dataset, tiny_cloth_dataset)
    train, val = build_merged_splits(
        fashion_dataset=fashion,
        cloth_dataset=cloth,
        train_fraction=0.5,
        seed=42,
    )
    assert set(train.class_counts.keys()) == {0, 1}
    assert set(val.class_counts.keys()) == {0, 1}


def test_merged_dataset_exposes_unified_interface(
    tiny_styles_dataset, tiny_cloth_dataset
):
    """``MergedDataset`` is duck-type compatible with FashionDataset."""
    import torch

    fashion, cloth = _build_inputs(tiny_styles_dataset, tiny_cloth_dataset)
    train, _ = build_merged_splits(
        fashion_dataset=fashion,
        cloth_dataset=cloth,
        train_fraction=0.5,
        seed=42,
    )
    # Properties present and right types.
    assert isinstance(train.labels, list)
    assert isinstance(train.class_counts, dict)
    assert isinstance(train.class_weights, torch.Tensor)
    assert train.class_weights.shape == (2,)
    # __getitem__ returns the documented dict shape.
    sample = train[0]
    assert set(sample.keys()) == {"pixel_values", "label"}
    assert sample["pixel_values"].shape == (3, 32, 32)


def test_merge_is_deterministic(tiny_styles_dataset, tiny_cloth_dataset):
    """Same seed -> same merged label sequence and same source contributions."""
    fashion, cloth = _build_inputs(tiny_styles_dataset, tiny_cloth_dataset)
    train_a, _ = build_merged_splits(
        fashion_dataset=fashion,
        cloth_dataset=cloth,
        train_fraction=0.5,
        seed=42,
    )
    train_b, _ = build_merged_splits(
        fashion_dataset=fashion,
        cloth_dataset=cloth,
        train_fraction=0.5,
        seed=42,
    )
    assert train_a.labels == train_b.labels
    assert train_a.source_contributions() == train_b.source_contributions()


def test_val_is_stratified_concat(tiny_styles_dataset, tiny_cloth_dataset):
    """Val is a straight concat of stratified halves -- no balancing."""
    fashion, cloth = _build_inputs(tiny_styles_dataset, tiny_cloth_dataset)
    _, val = build_merged_splits(
        fashion_dataset=fashion,
        cloth_dataset=cloth,
        train_fraction=0.5,
        seed=42,
    )
    contributions = val.source_contributions()
    # Both sources contribute to val.
    assert sum(contributions[0].values()) > 0
    assert sum(contributions[1].values()) > 0
