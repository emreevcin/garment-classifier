"""Fashion Product Images dataset (Topwear vs Bottomwear).

This module defines :class:`FashionDataset`, a :class:`torch.utils.data.Dataset`
that reads ``styles.csv``, filters to the two relevant garment classes,
and yields preprocessed image tensors paired with integer labels.

Design constraints, all enforced here:

* **No runtime failures inside ``__getitem__``.** Every candidate sample
  is validated during ``__init__`` (file exists + ``PIL.Image.verify()``
  succeeds) and only valid samples are stored. The DataLoader cannot
  crash mid-epoch on a corrupted JPEG.
* **Single source of truth for preprocessing.** Images are converted
  to RGB and passed through the shared :class:`AutoImageProcessor`
  loaded by :func:`garment_classifier.config.load_image_processor`.
  Train and inference therefore use byte-identical transforms.
* **Deterministic, stratified train/val split.** The split is reproduced
  exactly given the same seed, and class proportions are preserved
  across both halves so that the (imbalanced) Topwear/Bottomwear
  distribution does not bias the validation metrics.
* **Optional disk-cached validation index.** Re-validating ~44k JPEGs
  with PIL on every run is slow; the validated ``(id, label)`` index
  is cached in a small JSON file keyed by the source CSV's mtime.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

from garment_classifier.config import (
    IMAGES_DIR,
    NUM_CLASSES,
    RANDOM_SEED,
    STYLES_CSV,
    SUBCATEGORY_TO_LABEL,
    TRAIN_VAL_SPLIT,
    load_image_processor,
)


logger = logging.getLogger(__name__)


# Disable PIL's DecompressionBombWarning escalation for this dataset.
# The Fashion Product Images files are small; the warning is noise.
Image.MAX_IMAGE_PIXELS = None


class FashionDataset(Dataset):
    """Dataset of Topwear (label 0) and Bottomwear (label 1) images.

    Args:
        styles_csv: Path to ``styles.csv``. Defaults to
            :data:`~garment_classifier.config.STYLES_CSV`.
        images_dir: Directory containing ``<id>.jpg`` files. Defaults
            to :data:`~garment_classifier.config.IMAGES_DIR`.
        indices: Optional explicit list of row indices into the
            *validated* sample list. Used by :func:`train_val_split`
            to materialize the train/val halves without re-reading or
            re-validating the CSV. End users should not pass this.
        use_cache: If ``True`` (default), the validated sample index
            is read from / written to a small JSON file alongside
            ``styles_csv``, keyed by the CSV's mtime. Disable for
            tests or when the underlying images are mutated in place.

    Raises:
        FileNotFoundError: If ``styles_csv`` or ``images_dir`` does not
            exist on disk.
        RuntimeError: If filtering produces zero valid samples (e.g.
            the wrong CSV was supplied).
    """

    def __init__(
        self,
        styles_csv: Path = STYLES_CSV,
        images_dir: Path = IMAGES_DIR,
        indices: Optional[List[int]] = None,
        use_cache: bool = True,
    ) -> None:
        self._styles_csv = Path(styles_csv)
        self._images_dir = Path(images_dir)
        self._processor = load_image_processor()

        if not self._styles_csv.is_file():
            raise FileNotFoundError(
                f"styles.csv not found at {self._styles_csv}. "
                "Place the Fashion Product Images dataset under "
                "./data/ (see scripts/download_assets.py for "
                "instructions)."
            )
        if not self._images_dir.is_dir():
            raise FileNotFoundError(
                f"Images directory not found at {self._images_dir}. "
                "Place the dataset images under ./data/images/."
            )

        # Build (or load from cache) the validated (id, label) list.
        all_samples: List[Tuple[int, int]] = self._build_validated_index(
            use_cache=use_cache
        )
        if not all_samples:
            raise RuntimeError(
                "After filtering and validation, zero usable samples "
                f"remain in {self._styles_csv}. Check that the file "
                "is the Fashion Product Images styles.csv."
            )

        # Apply the optional row-index subset (used by train/val split).
        if indices is None:
            self._samples: List[Tuple[int, int]] = all_samples
        else:
            self._samples = [all_samples[i] for i in indices]

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        """Load one sample.

        Returns:
            dict: ``{"pixel_values": Tensor[3, H, W], "label": Tensor[]}``.
                ``pixel_values`` is the output of the shared
                ``AutoImageProcessor`` (no batch dimension), and
                ``label`` is a scalar ``long`` tensor.

        Raises:
            RuntimeError: If a previously-validated image fails to load
                at runtime (e.g. someone deleted it between
                construction and iteration). This should not happen
                under normal use; it indicates filesystem-level
                corruption.
        """
        image_id, label = self._samples[index]
        image_path = self._images_dir / f"{image_id}.jpg"
        try:
            with Image.open(image_path) as raw:
                # ``load()`` forces a full decode here so a truncated
                # file fails NOW with a clean exception we can wrap,
                # not later inside the processor where the traceback
                # would be obscure.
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
                f"{image_path}: {exc}. The dataset's filesystem state "
                "changed after construction."
            ) from exc

        processed = self._processor(images=image, return_tensors="pt")
        # The processor returns shape (1, 3, H, W); squeeze the batch
        # dim so DataLoader collation produces (B, 3, H, W).
        pixel_values = processed["pixel_values"].squeeze(0)
        return {
            "pixel_values": pixel_values,
            "label": torch.tensor(label, dtype=torch.long),
        }

    # ------------------------------------------------------------------
    # Public introspection helpers
    # ------------------------------------------------------------------

    @property
    def labels(self) -> List[int]:
        """Return the integer label of every stored sample (in order).

        Used by :func:`train_val_split` to perform stratification
        without reopening any images.
        """
        return [label for _, label in self._samples]

    @property
    def class_counts(self) -> Dict[int, int]:
        """Return ``{label: count}`` over the stored samples."""
        counts: Dict[int, int] = {}
        for _, label in self._samples:
            counts[label] = counts.get(label, 0) + 1
        return counts

    @property
    def class_weights(self) -> torch.Tensor:
        """Return inverse-frequency class weights ready for the loss.

        Computed as ``total / (num_classes * count[c])`` for each class
        ``c`` -- the standard "balanced" reweighting that makes
        :class:`torch.nn.CrossEntropyLoss(weight=...)` give every class
        equal effective contribution despite the imbalanced source
        distribution.

        The trainer is expected to consume this property; surfacing it
        on the dataset itself (rather than recomputing inside the
        trainer) ensures the imbalance information is impossible to
        forget downstream.

        Returns:
            torch.Tensor: 1-D float32 tensor of length ``NUM_CLASSES``.

        Raises:
            RuntimeError: If the dataset is empty.
        """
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
    # Index construction (with optional disk cache)
    # ------------------------------------------------------------------

    def _build_validated_index(
        self, use_cache: bool
    ) -> List[Tuple[int, int]]:
        """Return the list of validated ``(image_id, label)`` tuples.

        Cache invalidation is keyed on three signals:

        1. The styles.csv mtime (catches CSV edits).
        2. The images directory path (catches dataset relocation).
        3. An images-directory signature: ``(jpg_count, max(jpg_mtime))``
           computed via stat() only. Catches added, removed, or
           in-place-modified image files without paying the cost of
           re-decoding every JPEG.

        Any change to the three invalidates the cache and triggers a
        full revalidation pass.
        """
        cache_path = self._styles_csv.with_suffix(".validated_index.json")
        csv_mtime = self._styles_csv.stat().st_mtime
        images_signature = self._images_dir_signature()

        if use_cache and cache_path.is_file():
            try:
                with cache_path.open("r", encoding="utf-8") as fh:
                    cached = json.load(fh)
                cached_signature = tuple(
                    cached.get("images_dir_signature", [])
                )
                if (
                    cached.get("styles_csv_mtime") == csv_mtime
                    and str(cached.get("images_dir")) == str(self._images_dir)
                    and cached_signature == images_signature
                ):
                    return [
                        (int(item[0]), int(item[1]))
                        for item in cached["samples"]
                    ]
            except (OSError, ValueError, KeyError) as exc:
                logger.warning(
                    "Validated-index cache at %s is unreadable (%s). "
                    "Rebuilding.",
                    cache_path,
                    exc,
                )

        samples = self._validate_from_csv()

        if use_cache:
            try:
                with cache_path.open("w", encoding="utf-8") as fh:
                    json.dump(
                        {
                            "styles_csv_mtime": csv_mtime,
                            "images_dir": str(self._images_dir),
                            "images_dir_signature": list(images_signature),
                            "samples": samples,
                        },
                        fh,
                    )
            except OSError as exc:
                logger.warning(
                    "Could not write validated-index cache to %s: %s",
                    cache_path,
                    exc,
                )

        return samples

    def _images_dir_signature(self) -> Tuple[int, float, str]:
        """Return an O(n) stat-only fingerprint of the images dir.

        The fingerprint combines three signals so that any of the
        following invalidates the cache:

        * Adding or removing JPEG files (changes ``count`` and the
          content hash).
        * Touching a file (changes ``max_mtime``).
        * **Replacing a file with one of a different size while
          preserving its mtime** -- e.g., ``cp -p`` of a corrupted
          source over an existing valid one. mtime alone misses this;
          the ``(filename, size)`` content hash catches it.

        The remaining residual risk is in-place modification that
        preserves both mtime and byte size, which is exotic enough to
        accept (callers can pass ``use_cache=False`` to force full
        revalidation).

        Returns:
            tuple[int, float, str]:
                ``(jpg_count, max_jpg_mtime, content_hash_hex)``.
        """
        max_mtime = 0.0
        # Sort to make the hash order-independent across filesystems
        # (e.g., APFS vs ext4 enumerate files in different orders).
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

    def _validate_from_csv(self) -> List[Tuple[int, int]]:
        """Parse ``styles.csv``, filter, and validate every candidate.

        Each candidate row must:

        * Have ``masterCategory == "Apparel"``.
        * Have a ``subCategory`` in ``{"Topwear", "Bottomwear"}``.
        * Point to a file ``<id>.jpg`` that exists in ``images_dir``.
        * Be openable by PIL and pass ``Image.verify()``.

        Returns:
            list[tuple[int, int]]: ``(image_id, label)`` for every
            sample that passes all four checks.
        """
        # ``on_bad_lines="skip"`` matches the public Kaggle dataset,
        # which has a few rows with stray commas in product titles.
        df = pd.read_csv(
            self._styles_csv,
            on_bad_lines="skip",
            engine="python",
        )

        required_columns = {"id", "masterCategory", "subCategory"}
        missing = required_columns - set(df.columns)
        if missing:
            raise RuntimeError(
                f"styles.csv is missing required columns: {sorted(missing)}. "
                f"Found columns: {list(df.columns)}"
            )

        df = df[df["masterCategory"] == "Apparel"]
        df = df[df["subCategory"].isin(SUBCATEGORY_TO_LABEL)]
        df = df.dropna(subset=["id", "subCategory"])

        validated: List[Tuple[int, int]] = []
        skipped_missing = 0
        skipped_corrupt = 0

        for _, row in df.iterrows():
            try:
                image_id = int(row["id"])
            except (TypeError, ValueError):
                skipped_missing += 1
                continue

            label = SUBCATEGORY_TO_LABEL[row["subCategory"]]
            image_path = self._images_dir / f"{image_id}.jpg"

            if not os.path.exists(image_path):
                skipped_missing += 1
                continue

            # Two-stage validation:
            #   (a) verify() catches structural corruption cheaply.
            #   (b) load() + convert("RGB") forces the SAME decode path
            #       that __getitem__ will exercise at runtime, so a
            #       truncated JPEG (which can pass verify() but fail
            #       on decode) is filtered out now, not mid-epoch.
            # ``verify()`` consumes the file handle, so the image must
            # be reopened for the decode test.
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

            validated.append((image_id, label))

        logger.info(
            "FashionDataset validated %d samples (skipped %d missing, "
            "%d corrupt) from %s",
            len(validated),
            skipped_missing,
            skipped_corrupt,
            self._styles_csv,
        )
        return validated


# ---------------------------------------------------------------------------
# Train / validation split
# ---------------------------------------------------------------------------

def train_val_split(
    dataset: FashionDataset,
    train_fraction: float = TRAIN_VAL_SPLIT,
    seed: int = RANDOM_SEED,
) -> Tuple[FashionDataset, FashionDataset]:
    """Deterministically split a :class:`FashionDataset` into train/val.

    The split is *stratified*: the per-class ratio of Topwear vs
    Bottomwear is preserved in both halves. Stratification matters
    because the source dataset is imbalanced (Topwear dominates), and
    a naive random split could under-represent Bottomwear in the small
    validation fold and inflate accuracy.

    The split uses NumPy's :class:`numpy.random.Generator` seeded with
    ``seed`` so two calls with the same ``seed`` produce byte-identical
    index lists across machines.

    Args:
        dataset: A fully-constructed :class:`FashionDataset` (i.e., not
            already a sub-split). Splitting an already-split dataset
            is a programming error.
        train_fraction: Fraction of samples to assign to the training
            half. Defaults to
            :data:`~garment_classifier.config.TRAIN_VAL_SPLIT` (0.8).
        seed: RNG seed for reproducibility. Defaults to
            :data:`~garment_classifier.config.RANDOM_SEED` (42).

    Returns:
        tuple[FashionDataset, FashionDataset]: ``(train, val)``.
    """
    import numpy as np  # local import to keep the module's top light

    if not 0.0 < train_fraction < 1.0:
        raise ValueError(
            f"train_fraction must be in (0, 1); got {train_fraction}"
        )

    labels = dataset.labels
    rng = np.random.default_rng(seed)

    train_indices: List[int] = []
    val_indices: List[int] = []

    # Stratify per class to preserve the imbalance ratio in val.
    for class_label in sorted(set(labels)):
        class_indices = [
            i for i, lbl in enumerate(labels) if lbl == class_label
        ]
        class_indices_np = np.array(class_indices, dtype=np.int64)
        rng.shuffle(class_indices_np)
        cut = int(round(train_fraction * len(class_indices_np)))
        train_indices.extend(class_indices_np[:cut].tolist())
        val_indices.extend(class_indices_np[cut:].tolist())

    # Intentionally NO second permutation here: epoch-level shuffling
    # is owned by the training DataLoader (``shuffle=True``), and the
    # validation loader does not shuffle (order is irrelevant for
    # aggregated metrics). Reshuffling here would only consume RNG
    # state and obscure deterministic inspection of the split.

    train_ds = FashionDataset(
        styles_csv=dataset._styles_csv,
        images_dir=dataset._images_dir,
        indices=train_indices,
        use_cache=True,
    )
    val_ds = FashionDataset(
        styles_csv=dataset._styles_csv,
        images_dir=dataset._images_dir,
        indices=val_indices,
        use_cache=True,
    )
    return train_ds, val_ds
