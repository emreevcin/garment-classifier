"""Shared pytest fixtures for the garment_classifier test suite.

Fixtures here are deliberately small and fully synthesized -- no
real DINOv2 weights, no real Fashion Product Images dataset, no
network access. Each fixture builds a tiny on-disk artifact in a
temporary directory so the suite is hermetic and runs in seconds.

The only patching done is to the global ``load_image_processor``
helper (which would otherwise fail because the locally-saved DINOv2
processor is not present in CI). The patch substitutes a minimal,
real ``transformers.AutoImageProcessor`` instance constructed from
inline config -- not a Mock -- so dataset/api code paths remain
exercised end-to-end.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import pytest
from PIL import Image


def _write_jpeg(path: Path, color: tuple) -> None:
    """Write a tiny RGB JPEG of a single colour to ``path``."""
    Image.new("RGB", (32, 32), color=color).save(path, format="JPEG")


@pytest.fixture(autouse=True)
def stub_image_processor(monkeypatch):
    """Replace ``load_image_processor`` with a tiny real processor.

    Many tests instantiate :class:`FashionDataset` or
    :class:`ClothDataset`, both of which call
    ``garment_classifier.config.load_image_processor()`` at construction
    to obtain the shared :class:`AutoImageProcessor`. In CI we have no
    DINOv2 weights, so the real call would raise.

    We substitute a real ``BitImageProcessor`` configured for 32x32 RGB
    output (matching our fixture JPEGs). It is a true
    ``AutoImageProcessor`` instance, exercises the same call path, and
    returns ``pixel_values`` tensors of the expected ``(1, 3, H, W)``
    shape. No mocking of dataset internals.
    """
    from transformers import BitImageProcessor

    processor = BitImageProcessor(
        do_resize=True,
        size={"shortest_edge": 32},
        do_center_crop=True,
        crop_size={"height": 32, "width": 32},
        do_rescale=True,
        rescale_factor=1 / 255.0,
        do_normalize=True,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )

    def _fake_loader():
        return processor

    monkeypatch.setattr(
        "garment_classifier.config.load_image_processor", _fake_loader
    )
    monkeypatch.setattr(
        "garment_classifier.dataset.load_image_processor", _fake_loader
    )
    monkeypatch.setattr(
        "garment_classifier.cloth_dataset.load_image_processor",
        _fake_loader,
    )
    return processor


@pytest.fixture
def tiny_styles_dataset(tmp_path: Path) -> Iterator[dict]:
    """Build a 6-sample Fashion Product Images-style mini-dataset.

    Layout written to ``tmp_path``:

    ::

        tmp_path/
            styles.csv
            images/
                1.jpg ... 6.jpg

    Three Topwear samples (label 0) and three Bottomwear samples
    (label 1). Returns paths so tests can pass them to
    :class:`FashionDataset` via its ``styles_csv`` / ``images_dir``
    arguments.
    """
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    styles_csv = tmp_path / "styles.csv"

    rows = [
        # id, masterCategory, subCategory
        (1, "Apparel", "Topwear"),
        (2, "Apparel", "Topwear"),
        (3, "Apparel", "Topwear"),
        (4, "Apparel", "Bottomwear"),
        (5, "Apparel", "Bottomwear"),
        (6, "Apparel", "Bottomwear"),
        # Distractors that must be filtered out.
        (7, "Footwear", "Shoes"),
        (8, "Apparel", "Dress"),
    ]
    with styles_csv.open("w", encoding="utf-8") as fh:
        fh.write("id,masterCategory,subCategory\n")
        for row in rows:
            fh.write(f"{row[0]},{row[1]},{row[2]}\n")

    # Only generate JPEGs for the rows that the dataset will keep.
    palette = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255),
    ]
    for i, color in enumerate(palette, start=1):
        _write_jpeg(images_dir / f"{i}.jpg", color)

    yield {
        "styles_csv": styles_csv,
        "images_dir": images_dir,
        "expected_class_counts": {0: 3, 1: 3},
        "expected_total": 6,
    }


@pytest.fixture
def tiny_cloth_dataset(tmp_path: Path) -> Iterator[dict]:
    """Build a small VITON-HD-style mini-dataset.

    Includes one entry per supported category and one ``WHOLEBODIES``
    entry to exercise the silent-drop path.
    """
    images_dir = tmp_path / "cloth"
    images_dir.mkdir()
    json_path = tmp_path / "cloth.json"

    entries = [
        {"file_name": "a.jpg", "category_name": "TOPS", "tag_info": []},
        {"file_name": "b.jpg", "category_name": "OUTWEARS", "tag_info": []},
        {"file_name": "c.jpg", "category_name": "PANTS", "tag_info": []},
        {"file_name": "d.jpg", "category_name": "SKIRTS", "tag_info": []},
        # Dropped silently:
        {"file_name": "e.jpg", "category_name": "WHOLEBODIES", "tag_info": []},
    ]
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump({"data": entries}, fh)

    palette = [
        (200, 50, 50), (50, 200, 50), (50, 50, 200),
        (200, 200, 50), (200, 50, 200),
    ]
    for entry, color in zip(entries, palette):
        _write_jpeg(images_dir / entry["file_name"], color)

    yield {
        "json_path": json_path,
        "images_dir": images_dir,
        # Two tops (TOPS, OUTWEARS) and two bottoms (PANTS, SKIRTS).
        "expected_class_counts": {0: 2, 1: 2},
        "expected_total": 4,
    }


@pytest.fixture
def fake_checkpoint_dict() -> dict:
    """Build a checkpoint payload matching the trainer's on-disk schema.

    Tensors are placeholders (random small tensors); the dict is used
    by tests that verify ``GarmentInference``'s checkpoint validation
    machinery rather than the model's numeric behaviour.
    """
    import torch

    return {
        "lora_state_dict": {
            "base_model.model.encoder.layer.0.attention.attention."
            "query.lora_A.default.weight": torch.zeros(8, 1024),
            "base_model.model.encoder.layer.0.attention.attention."
            "query.lora_B.default.weight": torch.zeros(1024, 8),
        },
        "head_state_dict": {
            "0.weight": torch.zeros(512, 1024),
            "0.bias": torch.zeros(512),
            "3.weight": torch.zeros(2, 512),
            "3.bias": torch.zeros(2),
        },
        "label_map": {0: "top", 1: "bottom"},
        "model_config": {
            "lora_rank": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.05,
            "target_modules": ["query", "key", "value"],
            "num_classes": 2,
            "head_hidden_dim": 512,
            "head_dropout": 0.1,
            "backbone_hidden_size": 1024,
        },
        "config_snapshot": {
            "num_epochs": 1,
            "batch_size": 4,
            "learning_rate": 1e-4,
            "weight_decay": 1e-2,
            "train_class_counts": {0: 3, 1: 3},
            "val_class_counts": {0: 1, 1: 1},
            "planned_train_steps": 1,
            "actual_train_steps": 1,
        },
    }
