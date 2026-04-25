"""VITON-HD / IDOM-VTON-style clean-garment image dataset.

Provides :class:`ClothDataset`, a secondary data source of clean,
isolated garment images parsed from a JSON manifest of the form
produced by IDOM-VTON / VITON-HD. Its public interface is
**identical** to :class:`garment_classifier.dataset.FashionDataset` --
same ``__getitem__`` output, same ``labels`` / ``class_counts`` /
``class_weights`` properties, same ``indices`` constructor parameter
-- so the trainer, the merge helper, and any future code can consume
both without branching on source.

Label mapping is deterministic and strict:

====================  =======
``category_name``     label
====================  =======
``TOPS``              0
``OUTWEARS``          0  (jackets/coats -- same semantic as
                      Fashion Product Images "Topwear")
``SKIRTS``            1
``PANTS``             1
``WHOLEBODIES``       **dropped** -- dresses/swimsuits are not
                      binary top/bottom
Anything else         **raises** ``RuntimeError`` -- mapping is not
                      deterministic; caller must update the table
====================  =======

Images referenced by the JSON but missing on disk, unreadable, or
truncated are dropped during ``__init__``. ``__getitem__`` never
returns sentinels.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

from garment_classifier.config import (
    CLOTH_IMAGES_DIR,
    CLOTH_JSON,
    NUM_CLASSES,
    load_image_processor,
)


logger = logging.getLogger(__name__)


CLOTH_CATEGORY_TO_LABEL: Dict[str, int] = {
    "TOPS": 0,
    "OUTWEARS": 0,
    "SKIRTS": 1,
    "PANTS": 1,
}
"""Deterministic category-to-binary-label map.

``TOPS`` and ``OUTWEARS`` collapse to label 0 (top). ``SKIRTS`` and
``PANTS`` collapse to label 1 (bottom).
"""

CLOTH_DROPPED_CATEGORIES: frozenset = frozenset({"WHOLEBODIES"})
"""Known categories that are ambiguous for binary top/bottom and are
silently dropped (not raised), with the decision documented here.

``WHOLEBODIES`` contains dresses, swimsuits and tunics -- whole-body
garments that are neither exclusively top nor bottom. Including them
would require a three-class extension or an arbitrary assignment,
both forbidden by invariant 1 ("no guessing").
"""


class ClothDataset(Dataset):
    """Clean-garment image dataset parsed from a tagged JSON manifest.

    Args:
        json_path: Path to the tagged JSON file.
        images_dir: Directory of ``<file_name>`` JPEGs.
        indices: Optional list of row indices into the validated
            sample list (used by the split helper to materialize
            train/val halves without re-validating).
        use_cache: Enable the on-disk validated-index cache
            (same mechanism as :class:`FashionDataset`).

    Raises:
        FileNotFoundError: If ``json_path`` or ``images_dir`` are
            missing.
        RuntimeError: If the JSON contains a ``category_name`` not in
            :data:`CLOTH_CATEGORY_TO_LABEL` and not in
            :data:`CLOTH_DROPPED_CATEGORIES` (deterministic-mapping
            invariant), or if filtering leaves zero samples.
    """

    def __init__(
        self,
        json_path: Path = CLOTH_JSON,
        images_dir: Path = CLOTH_IMAGES_DIR,
        indices: Optional[List[int]] = None,
        use_cache: bool = True,
    ) -> None:
        self._json_path = Path(json_path)
        self._images_dir = Path(images_dir)
        self._processor = load_image_processor()

        if not self._json_path.is_file():
            raise FileNotFoundError(
                f"Cloth dataset JSON not found at {self._json_path}."
            )
        if not self._images_dir.is_dir():
            raise FileNotFoundError(
                f"Cloth images directory not found at {self._images_dir}."
            )

        all_samples: List[Tuple[str, int]] = self._build_validated_index(
            use_cache=use_cache
        )
        if not all_samples:
            raise RuntimeError(
                "After filtering and validation, zero usable samples "
                f"remain in {self._json_path}. Confirm the JSON and "
                "image directory match."
            )

        if indices is None:
            self._samples: List[Tuple[str, int]] = all_samples
        else:
            self._samples = [all_samples[i] for i in indices]

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        """Return the same dict shape as :class:`FashionDataset`."""
        file_name, label = self._samples[index]
        image_path = self._images_dir / file_name
        try:
            with Image.open(image_path) as raw:
                raw.load()
                image = raw.convert("RGB")
        except (
            FileNotFoundError,
            UnidentifiedImageError,
            OSError,
            ValueError,
            SyntaxError,
            EOFError,
            Image.DecompressionBombError,
        ) as exc:
            raise RuntimeError(
                f"Failed to load previously-validated image "
                f"{image_path}: {exc}."
            ) from exc

        processed = self._processor(images=image, return_tensors="pt")
        pixel_values = processed["pixel_values"].squeeze(0)
        return {
            "pixel_values": pixel_values,
            "label": torch.tensor(label, dtype=torch.long),
        }

    # ------------------------------------------------------------------
    # Interface parity with FashionDataset
    # ------------------------------------------------------------------

    @property
    def labels(self) -> List[int]:
        return [label for _, label in self._samples]

    @property
    def class_counts(self) -> Dict[int, int]:
        counts: Dict[int, int] = {}
        for _, label in self._samples:
            counts[label] = counts.get(label, 0) + 1
        return counts

    @property
    def class_weights(self) -> torch.Tensor:
        counts = self.class_counts
        if not counts:
            raise RuntimeError(
                "Cannot compute class_weights on an empty dataset."
            )
        total = sum(counts.values())
        weights = torch.ones(NUM_CLASSES, dtype=torch.float32)
        for label in range(NUM_CLASSES):
            count = counts.get(label, 0)
            if count > 0:
                weights[label] = total / (NUM_CLASSES * count)
        return weights

    # ------------------------------------------------------------------
    # Index construction (JSON-driven, with disk cache)
    # ------------------------------------------------------------------

    def _build_validated_index(
        self, use_cache: bool
    ) -> List[Tuple[str, int]]:
        cache_path = self._json_path.with_suffix(".validated_index.json")
        json_mtime = self._json_path.stat().st_mtime
        images_signature = self._images_dir_signature()

        if use_cache and cache_path.is_file():
            try:
                with cache_path.open("r", encoding="utf-8") as fh:
                    cached = json.load(fh)
                cached_signature = tuple(
                    cached.get("images_dir_signature", [])
                )
                if (
                    cached.get("json_mtime") == json_mtime
                    and str(cached.get("images_dir")) == str(self._images_dir)
                    and cached_signature == images_signature
                ):
                    return [
                        (str(item[0]), int(item[1]))
                        for item in cached["samples"]
                    ]
            except (OSError, ValueError, KeyError) as exc:
                logger.warning(
                    "Cloth validated-index cache at %s is unreadable "
                    "(%s). Rebuilding.",
                    cache_path,
                    exc,
                )

        samples = self._validate_from_json()

        if use_cache:
            try:
                with cache_path.open("w", encoding="utf-8") as fh:
                    json.dump(
                        {
                            "json_mtime": json_mtime,
                            "images_dir": str(self._images_dir),
                            "images_dir_signature": list(images_signature),
                            "samples": samples,
                        },
                        fh,
                    )
            except OSError as exc:
                logger.warning(
                    "Could not write cloth validated-index cache to "
                    "%s: %s",
                    cache_path,
                    exc,
                )

        return samples

    def _validate_from_json(self) -> List[Tuple[str, int]]:
        """Parse the JSON, apply the deterministic label map, validate.

        Returns:
            list[tuple[str, int]]: ``(file_name, label)`` for each
            JSON entry that maps to a supported category AND whose
            image exists, opens, decodes, and converts to RGB.

        Raises:
            RuntimeError: If an entry's ``category_name`` is neither
                in the label map nor in the dropped-categories set.
                This is a deterministic-mapping failure, not a sample
                problem, and must be surfaced.
        """
        with self._json_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)

        if not isinstance(raw, dict) or "data" not in raw:
            raise RuntimeError(
                f"Unexpected JSON structure at {self._json_path}: "
                "expected a dict with a top-level 'data' key."
            )
        entries = raw["data"]
        if not isinstance(entries, list):
            raise RuntimeError(
                f"JSON 'data' field is not a list in {self._json_path}."
            )

        validated: List[Tuple[str, int]] = []
        skipped_dropped_category = 0
        skipped_missing_file = 0
        skipped_corrupt = 0
        per_class: Dict[int, int] = {0: 0, 1: 0}

        for entry in entries:
            file_name = entry.get("file_name")
            category = entry.get("category_name")

            if not isinstance(file_name, str) or not file_name:
                raise RuntimeError(
                    f"Entry in {self._json_path} has no valid "
                    f"'file_name' field: {entry}"
                )

            if category in CLOTH_DROPPED_CATEGORIES:
                skipped_dropped_category += 1
                continue

            if category not in CLOTH_CATEGORY_TO_LABEL:
                raise RuntimeError(
                    f"Unknown category_name {category!r} in "
                    f"{self._json_path}. The label map is not "
                    "deterministic for this value; update "
                    "CLOTH_CATEGORY_TO_LABEL (or extend "
                    "CLOTH_DROPPED_CATEGORIES) in cloth_dataset.py."
                )

            label = CLOTH_CATEGORY_TO_LABEL[category]
            image_path = self._images_dir / file_name

            if not os.path.exists(image_path):
                skipped_missing_file += 1
                continue

            try:
                with Image.open(image_path) as img:
                    img.verify()
                with Image.open(image_path) as img:
                    img.load()
                    img.convert("RGB")
            except (
                UnidentifiedImageError,
                OSError,
                ValueError,
                SyntaxError,
                EOFError,
                Image.DecompressionBombError,
            ):
                skipped_corrupt += 1
                continue

            validated.append((file_name, label))
            per_class[label] += 1

        logger.info(
            "ClothDataset validated %d samples (class_counts=%s; "
            "skipped: %d WHOLEBODIES-like, %d missing files, %d "
            "corrupt) from %s",
            len(validated),
            per_class,
            skipped_dropped_category,
            skipped_missing_file,
            skipped_corrupt,
            self._json_path,
        )
        return validated

    def _images_dir_signature(self) -> Tuple[int, float, str]:
        """Same fingerprint shape as FashionDataset's, for cache parity."""
        max_mtime = 0.0
        entries: List[Tuple[str, int]] = []
        for entry in self._images_dir.iterdir():
            if entry.suffix.lower() != ".jpg" or not entry.is_file():
                continue
            try:
                stat_result = entry.stat()
            except OSError:
                continue
            entries.append((entry.name, stat_result.st_size))
            if stat_result.st_mtime > max_mtime:
                max_mtime = stat_result.st_mtime
        entries.sort(key=lambda item: item[0])
        hasher = hashlib.sha256()
        for name, size in entries:
            hasher.update(name.encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(str(size).encode("ascii"))
            hasher.update(b"\n")
        return len(entries), max_mtime, hasher.hexdigest()
