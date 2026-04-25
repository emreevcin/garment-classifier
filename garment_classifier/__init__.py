"""Top-level package for the offline-first garment classifier.

This package fine-tunes ``facebook/dinov2-large`` with LoRA adapters for
binary garment classification (Topwear vs Bottomwear). All weights are
loaded from a local ``./weights/`` directory; no network access is
performed at runtime.

The public API re-exports the classes that callers should depend on:

* :class:`GarmentModel` -- the DINOv2 + LoRA + classification head module.
* :class:`FashionDataset` -- the original Fashion Product Images dataset.
* :class:`ClothDataset` -- the VITON-HD-style clean-garment dataset.
* :class:`MergedDataset` -- source-agnostic merge of multiple datasets,
  used for refinement training.
* :class:`Trainer` -- the training/validation loop abstraction.
* :class:`GarmentInference` -- the high-level inference interface.

Internal modules (``cli``, ``config``) are intentionally not re-exported;
they are implementation details and should be imported from their
submodules when needed.

Example:
    >>> from garment_classifier import GarmentInference
    >>> infer = GarmentInference("weights/checkpoint.pt")
    >>> result = infer.predict("data/images/1163.jpg")
    >>> result["label"]
    'top'
"""

from garment_classifier.api import GarmentInference
from garment_classifier.cloth_dataset import ClothDataset
from garment_classifier.dataset import FashionDataset
from garment_classifier.merged_dataset import MergedDataset
from garment_classifier.model import GarmentModel
from garment_classifier.trainer import Trainer


__all__ = [
    "GarmentInference",
    "FashionDataset",
    "ClothDataset",
    "MergedDataset",
    "GarmentModel",
    "Trainer",
]

__version__ = "1.0.0"
