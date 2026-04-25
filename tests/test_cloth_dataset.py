"""Tests for ``garment_classifier.cloth_dataset``."""

from __future__ import annotations

import json

import pytest

from garment_classifier.cloth_dataset import (
    CLOTH_CATEGORY_TO_LABEL,
    CLOTH_DROPPED_CATEGORIES,
    ClothDataset,
)


def test_deterministic_label_map_canonical_values():
    """The category -> label table is the spec; pin it."""
    assert CLOTH_CATEGORY_TO_LABEL == {
        "TOPS": 0,
        "OUTWEARS": 0,
        "SKIRTS": 1,
        "PANTS": 1,
    }
    assert CLOTH_DROPPED_CATEGORIES == frozenset({"WHOLEBODIES"})


def test_dataset_filters_and_maps(tiny_cloth_dataset):
    """TOPS/OUTWEARS -> 0; SKIRTS/PANTS -> 1; WHOLEBODIES dropped."""
    ds = ClothDataset(
        json_path=tiny_cloth_dataset["json_path"],
        images_dir=tiny_cloth_dataset["images_dir"],
        use_cache=False,
    )
    assert len(ds) == tiny_cloth_dataset["expected_total"]
    assert ds.class_counts == tiny_cloth_dataset["expected_class_counts"]


def test_unknown_category_raises(tmp_path, tiny_cloth_dataset):
    """A ``category_name`` outside the map AND outside the dropped set
    must raise ``RuntimeError``. The cloth loader is forbidden from
    silently inferring labels for new categories.
    """
    bad_json = tmp_path / "bad.json"
    bad_json.write_text(
        json.dumps(
            {"data": [{"file_name": "a.jpg", "category_name": "ACCESSORIES"}]}
        )
    )
    with pytest.raises(RuntimeError, match="Unknown category_name"):
        ClothDataset(
            json_path=bad_json,
            images_dir=tiny_cloth_dataset["images_dir"],
            use_cache=False,
        )


def test_missing_image_dropped_silently(tmp_path, tiny_cloth_dataset):
    """JSON entry pointing to a non-existent file is dropped, not raised.

    Missing files are an in-band data-quality issue (the JSON ships
    with thousands of entries; some images legitimately don't ship).
    They get filtered out at validation time without crashing.
    """
    json_path = tmp_path / "with_missing.json"
    json_path.write_text(
        json.dumps(
            {
                "data": [
                    {"file_name": "a.jpg", "category_name": "TOPS"},
                    {"file_name": "missing.jpg", "category_name": "PANTS"},
                ]
            }
        )
    )
    ds = ClothDataset(
        json_path=json_path,
        images_dir=tiny_cloth_dataset["images_dir"],
        use_cache=False,
    )
    # Only the existing TOPS sample survives.
    assert len(ds) == 1
    assert ds.labels == [0]


def test_missing_file_name_raises(tmp_path, tiny_cloth_dataset):
    """Entry missing ``file_name`` is a malformed input -> raise."""
    bad_json = tmp_path / "no_filename.json"
    bad_json.write_text(
        json.dumps({"data": [{"category_name": "TOPS"}]})
    )
    with pytest.raises(RuntimeError, match="file_name"):
        ClothDataset(
            json_path=bad_json,
            images_dir=tiny_cloth_dataset["images_dir"],
            use_cache=False,
        )


def test_class_weights_computed_correctly(tiny_cloth_dataset):
    """2 tops + 2 bottoms -> equal weights of 1.0."""
    import torch

    ds = ClothDataset(
        json_path=tiny_cloth_dataset["json_path"],
        images_dir=tiny_cloth_dataset["images_dir"],
        use_cache=False,
    )
    assert torch.allclose(ds.class_weights, torch.tensor([1.0, 1.0]))
