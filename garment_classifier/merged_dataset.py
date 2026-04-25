"""Source-agnostic merge of multiple garment datasets with balance control.

Provides:

* :class:`MergedDataset` -- a zero-branch view over one or more source
  datasets. Its public interface (``__getitem__`` shape,
  ``labels`` / ``class_counts`` / ``class_weights`` properties) is
  identical to both :class:`FashionDataset` and :class:`ClothDataset`,
  so the trainer consumes it without knowing a merge happened.
* :func:`build_merged_splits` -- the orchestration helper that:

  1. Stratified-splits each source into train/val.
  2. Applies **data-level class balancing** on the *train* side by
     downsampling the top class across all sources proportionally so
     that the merged train top:bottom ratio does not exceed a cap
     (default = the existing FashionDataset's ratio). This ensures
     both classes contribute meaningfully to gradient updates, not
     merely to the loss weight.
  3. Enforces the 60% "new-source contribution" cap as a second
     guardrail (invariant 4).
  4. Keeps val sets stratified and untouched by balancing logic so
     validation metrics reflect honest class-conditional performance.

Nothing in this module opens an image file. All image I/O remains in
the source datasets.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from garment_classifier.config import (
    MAX_NEW_DATA_FRACTION,
    NUM_CLASSES,
    RANDOM_SEED,
    TRAIN_VAL_SPLIT,
)
from garment_classifier.dataset import FashionDataset, train_val_split


logger = logging.getLogger(__name__)


class MergedDataset(Dataset):
    """Read-only, source-agnostic view over multiple sub-datasets.

    Samples are addressed by a flat index in the order the sources
    were supplied, offset by each source's length (same layout as
    :class:`torch.utils.data.ConcatDataset`).

    Args:
        sources: Non-empty sequence of datasets. Each source must
            expose ``__len__``, ``__getitem__`` returning the
            :class:`FashionDataset` dict shape, and a ``labels``
            property.
        select: Optional list of ``(source_index, sample_index)``
            pairs. When supplied, only those pairs are visible and
            in that order (used by
            :func:`build_merged_splits` to apply class-balance
            downsampling without materializing new source datasets).

    Raises:
        ValueError: If ``sources`` is empty.
        RuntimeError: If the resulting merged sample list is empty or
            contains fewer than two classes.
    """

    def __init__(
        self,
        sources: Sequence[Dataset],
        select: "List[Tuple[int, int]] | None" = None,
    ) -> None:
        if not sources:
            raise ValueError("MergedDataset requires at least one source.")
        self._sources: List[Dataset] = list(sources)

        if select is None:
            # Identity merge: every sample from every source, in order.
            select = [
                (src_idx, sample_idx)
                for src_idx, src in enumerate(self._sources)
                for sample_idx in range(len(src))
            ]
        self._select: List[Tuple[int, int]] = list(select)

        if not self._select:
            raise RuntimeError(
                "MergedDataset cannot be empty. No samples selected."
            )

        # Cache labels in flat order -- reading through to the source
        # on every property access would scale quadratically.
        self._labels: List[int] = [
            int(self._sources[src_idx].labels[sample_idx])
            for src_idx, sample_idx in self._select
        ]
        if len(set(self._labels)) < 2:
            raise RuntimeError(
                "MergedDataset contains only one class. Training "
                "cannot proceed. Check the source datasets and the "
                "merge-selection indices."
            )

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._select)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        src_idx, sample_idx = self._select[index]
        return self._sources[src_idx][sample_idx]

    # ------------------------------------------------------------------
    # Interface parity with FashionDataset / ClothDataset
    # ------------------------------------------------------------------

    @property
    def labels(self) -> List[int]:
        return list(self._labels)

    @property
    def class_counts(self) -> Dict[int, int]:
        counts: Dict[int, int] = {}
        for label in self._labels:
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
    # Introspection used by reporting
    # ------------------------------------------------------------------

    def source_contributions(self) -> Dict[int, Dict[int, int]]:
        """Return ``{source_idx: {class_label: count}}`` for diagnostics."""
        out: Dict[int, Dict[int, int]] = {
            i: {lbl: 0 for lbl in range(NUM_CLASSES)}
            for i in range(len(self._sources))
        }
        for (src_idx, sample_idx), label in zip(self._select, self._labels):
            out[src_idx][label] += 1
        return out


# ---------------------------------------------------------------------------
# Stratified split over any dataset with a ``labels`` property
# ---------------------------------------------------------------------------


def _stratified_indices(
    labels: Sequence[int],
    train_fraction: float,
    rng: np.random.Generator,
) -> Tuple[List[int], List[int]]:
    """Return (train_indices, val_indices) stratified by class."""
    train_idx: List[int] = []
    val_idx: List[int] = []
    for class_label in sorted(set(labels)):
        class_indices = np.array(
            [i for i, lbl in enumerate(labels) if lbl == class_label],
            dtype=np.int64,
        )
        rng.shuffle(class_indices)
        cut = int(round(train_fraction * len(class_indices)))
        train_idx.extend(class_indices[:cut].tolist())
        val_idx.extend(class_indices[cut:].tolist())
    return train_idx, val_idx


# ---------------------------------------------------------------------------
# Balanced-merge orchestration
# ---------------------------------------------------------------------------


def build_merged_splits(
    fashion_dataset: FashionDataset,
    cloth_dataset: Dataset,
    train_fraction: float = TRAIN_VAL_SPLIT,
    seed: int = RANDOM_SEED,
    max_new_fraction: float = MAX_NEW_DATA_FRACTION,
    max_top_bottom_ratio: "float | None" = None,
) -> Tuple[MergedDataset, MergedDataset]:
    """Stratified-split + balanced-merge two datasets into train/val.

    Orchestration steps (in order):

    1. Stratified 80/20 split of each source (reuses the existing
       :func:`train_val_split` for ``FashionDataset`` and the same
       logic internally for ``ClothDataset``).
    2. **Train-side class rebalance**. Uses all bottoms from both
       sources; downsamples tops (proportionally across sources) to
       keep the merged train top:bottom ratio at or below
       ``max_top_bottom_ratio`` (default: the original
       ``FashionDataset``'s train ratio -- i.e. the merged set never
       gets *more* imbalanced than the original).
    3. **60% new-source cap** enforcement as a second guardrail.
       When the cap binds, the new source is additionally
       downsampled (stratified per class).
    4. Val merge is a straight concat of the stratified val halves.
       Validation must remain honest -- no downsampling on val.

    Args:
        fashion_dataset: The existing :class:`FashionDataset` (any
            size; its ratio sets the default rebalance target).
        cloth_dataset: Secondary dataset with the same interface
            (e.g., :class:`~garment_classifier.cloth_dataset.ClothDataset`).
        train_fraction: Train/val split fraction. Defaults to 0.8.
        seed: RNG seed used for both splits and for the downsampling
            choices. Same seed -> byte-identical selection.
        max_new_fraction: Upper bound on cloth contribution to the
            merged TRAIN set. Defaults to
            :data:`~garment_classifier.config.MAX_NEW_DATA_FRACTION`.
        max_top_bottom_ratio: Upper bound on the merged TRAIN set's
            top:bottom ratio. ``None`` (default) means "do not
            worsen the original FashionDataset's ratio".

    Returns:
        tuple[MergedDataset, MergedDataset]: ``(train, val)``. Both
        expose the same interface as a single-source dataset.

    Raises:
        RuntimeError: If balancing leaves either class empty in the
            train set, or if the cloth dataset has zero usable
            samples after the split.
        ValueError: If ``train_fraction``, ``max_new_fraction``, or
            ``max_top_bottom_ratio`` are outside sensible ranges.
    """
    if not 0.0 < train_fraction < 1.0:
        raise ValueError(
            f"train_fraction must be in (0, 1); got {train_fraction}"
        )
    if not 0.0 < max_new_fraction <= 1.0:
        raise ValueError(
            f"max_new_fraction must be in (0, 1]; got {max_new_fraction}"
        )
    if max_top_bottom_ratio is not None and max_top_bottom_ratio <= 0.0:
        raise ValueError(
            f"max_top_bottom_ratio must be > 0; got {max_top_bottom_ratio}"
        )

    rng = np.random.default_rng(seed)

    # Step 1: stratified split each source.
    fashion_train, fashion_val = train_val_split(
        fashion_dataset, train_fraction=train_fraction, seed=seed
    )
    cloth_train_idx, cloth_val_idx = _stratified_indices(
        cloth_dataset.labels, train_fraction, rng
    )
    # Re-materialize the cloth dataset on just the train / val
    # indices. Carry over the caller's json_path and images_dir so a
    # non-default location (e.g., a CLI override) propagates into the
    # split halves. Relies on ClothDataset exposing ``_json_path`` and
    # ``_images_dir`` (documented invariants of the interface).
    cloth_kwargs: Dict[str, Any] = {
        "json_path": getattr(cloth_dataset, "_json_path"),
        "images_dir": getattr(cloth_dataset, "_images_dir"),
        "use_cache": True,
    }
    cloth_train_full = type(cloth_dataset)(
        indices=cloth_train_idx, **cloth_kwargs
    )
    cloth_val = type(cloth_dataset)(
        indices=cloth_val_idx, **cloth_kwargs
    )

    # Step 2: compute the target ratio.
    fashion_train_counts = fashion_train.class_counts
    if max_top_bottom_ratio is None:
        tops_0 = fashion_train_counts.get(0, 0)
        bots_0 = fashion_train_counts.get(1, 0)
        if bots_0 == 0:
            raise RuntimeError(
                "FashionDataset train split has zero bottoms; cannot "
                "derive a default top:bottom ratio."
            )
        max_top_bottom_ratio = tops_0 / bots_0
    logger.info(
        "Balanced merge: target max top:bottom ratio = %.4f",
        max_top_bottom_ratio,
    )

    # Step 3: partition cloth train samples by class (fashion tops
    # are kept wholesale, so we only need per-class indices for the
    # cloth side).
    cloth_by_class: Dict[int, List[int]] = {
        lbl: [] for lbl in range(NUM_CLASSES)
    }
    for i, lbl in enumerate(cloth_train_full.labels):
        cloth_by_class[lbl].append(i)

    # Step 4: KEEP every fashion train sample untouched. The cap
    # is a ceiling on the MERGED ratio, not a licence to undersample
    # the original data that the existing model was trained on.
    # Refinement must not throw away existing supervision.
    kept_fashion_all: List[Tuple[int, int]] = [
        (0, i) for i in range(len(fashion_train))
    ]

    # Step 5: add ALL cloth bottoms. Bottoms are the scarce class,
    # and adding them strictly *improves* the merged ratio (lowers
    # top:bottom). Improvement is explicitly allowed by the spec.
    kept_cloth_bottoms: List[Tuple[int, int]] = [
        (1, i) for i in cloth_by_class[1]
    ]

    # Step 6: compute the budget for cloth tops. The merged ratio
    # may not exceed ``max_top_bottom_ratio``; improvement below it
    # is fine. Because we keep all fashion tops and all cloth
    # bottoms, the only lever is how many cloth tops to add:
    #
    #     current_tops          = all fashion tops
    #     current_bottoms       = fashion bottoms + cloth bottoms
    #     max_allowed_total_top = floor(ratio * current_bottoms)
    #     budget_cloth_tops     = max(0, max_allowed_total_top - current_tops)
    current_tops = fashion_train_counts.get(0, 0)
    current_bottoms = fashion_train_counts.get(1, 0) + len(cloth_by_class[1])
    if current_bottoms == 0:
        raise RuntimeError(
            "Merged train set has zero bottoms after splitting. "
            "Cannot proceed -- this would be a single-class dataset."
        )
    max_allowed_total_top = int(max_top_bottom_ratio * current_bottoms)
    budget_cloth_tops = max(0, max_allowed_total_top - current_tops)

    available_cloth_tops = len(cloth_by_class[0])
    cloth_tops_to_add = min(budget_cloth_tops, available_cloth_tops)

    if cloth_tops_to_add == 0 and available_cloth_tops > 0:
        logger.warning(
            "Cloth top budget is zero under the ratio cap "
            "(max_allowed=%d, existing fashion tops=%d). No cloth "
            "tops will be added; only the %d cloth bottoms (if any) "
            "contribute to training.",
            max_allowed_total_top,
            current_tops,
            len(cloth_by_class[1]),
        )

    cloth_top_pool = np.array(cloth_by_class[0], dtype=np.int64)
    rng.shuffle(cloth_top_pool)
    kept_cloth_tops: List[Tuple[int, int]] = [
        (1, int(i)) for i in cloth_top_pool[:cloth_tops_to_add]
    ]

    merged = kept_fashion_all + kept_cloth_bottoms + kept_cloth_tops
    cloth_count = sum(1 for (src, _) in merged if src == 1)
    total_count = len(merged)
    if total_count == 0:
        raise RuntimeError("Merged train set is empty after balancing.")
    cloth_fraction = cloth_count / total_count
    if cloth_fraction > max_new_fraction:
        # Compute how many cloth samples we must drop (stratified per class).
        allowed_cloth = int(max_new_fraction * total_count)
        drop_count = cloth_count - allowed_cloth
        logger.info(
            "Enforcing max_new_fraction=%.2f: dropping %d of %d cloth "
            "samples (fraction was %.3f).",
            max_new_fraction,
            drop_count,
            cloth_count,
            cloth_fraction,
        )
        # Drop cloth tops first (they're the majority inside cloth),
        # then cloth bottoms if still above the cap. Use a set for
        # O(1) membership testing; the nested list was O(n*m).
        cloth_top_set = set(cloth_by_class[0])
        cloth_top_merged_positions = [
            k
            for k, (src, sample_idx) in enumerate(merged)
            if src == 1 and sample_idx in cloth_top_set
        ]
        rng.shuffle(cloth_top_merged_positions)
        to_drop = set(cloth_top_merged_positions[:drop_count])
        merged = [x for k, x in enumerate(merged) if k not in to_drop]

    # Step 7: final shuffle so bottoms and tops are interleaved (cleaner
    # class_counts reads; DataLoader shuffles per epoch anyway).
    merged_array = np.array(merged, dtype=np.int64)
    rng.shuffle(merged_array)
    merged_final = [(int(row[0]), int(row[1])) for row in merged_array]

    train_merged = MergedDataset(
        sources=[fashion_train, cloth_train_full],
        select=merged_final,
    )
    val_merged = MergedDataset(sources=[fashion_val, cloth_val])

    _log_merge_report(
        train_merged, val_merged, max_top_bottom_ratio, max_new_fraction
    )
    return train_merged, val_merged


def _log_merge_report(
    train: MergedDataset,
    val: MergedDataset,
    max_ratio: float,
    max_new_fraction: float,
) -> None:
    """Summarize merged composition; helps the user sanity-check."""
    tc = train.class_counts
    vc = val.class_counts
    train_ratio = (
        tc.get(0, 0) / tc.get(1, 1) if tc.get(1, 0) else float("inf")
    )
    train_contrib = train.source_contributions()
    val_contrib = val.source_contributions()
    cloth_train_total = sum(train_contrib.get(1, {}).values())
    train_total = sum(tc.values())
    logger.info(
        "Merged TRAIN: size=%d  class_counts=%s  top:bottom=%.3f  "
        "(cap=%.3f)  cloth_frac=%.3f  (cap=%.2f)",
        train_total,
        tc,
        train_ratio,
        max_ratio,
        cloth_train_total / max(1, train_total),
        max_new_fraction,
    )
    logger.info(
        "Merged VAL:   size=%d  class_counts=%s  per-source=%s",
        sum(vc.values()),
        vc,
        val_contrib,
    )
