"""Lightweight student model: MobileNetV3-Small with a binary head.

This module is the v1.1.0 deployment-target architecture. While the
v1.0.0 :class:`~garment_classifier.model.GarmentModel` (DINOv2-large +
LoRA) remains the *teacher* and the long-term feature backbone for
future tasks (e.g. pose), the actual production classifier should be
this small, fast model -- ~10 MB on disk versus ~1.2 GB for DINOv2.

Design contracts:

* **Loaded from local weights only.** The pretrained MobileNetV3-Small
  ImageNet (V1) state dict is expected at
  :data:`~garment_classifier.config.MOBILENET_WEIGHTS_PATH`, populated
  once by ``scripts/download_assets.py``. The architecture is built
  with ``weights=None``; all parameters then come from the local file.
  No torchvision auto-download path is taken.
* **One-line head replacement.** torchvision's MobileNetV3-Small ends
  in ``classifier = Sequential(Linear(576, 1024), Hardswish, Dropout(0.2),
  Linear(1024, 1000))``. We replace ONLY the final ``Linear(1024, 1000)``
  with ``Linear(1024, NUM_CLASSES)`` -- preserving the existing dropout
  and Hardswish, which is the textbook fine-tuning recipe for this
  architecture.
* **Binary forward.** ``forward(pixel_values) -> Tensor[B, 2]``. The
  input tensor is the same one produced by the shared
  :class:`AutoImageProcessor`: 224x224 ImageNet-normalized RGB,
  byte-equivalent to MobileNetV3's IMAGENET1K_V1 transform.
* **Self-describing model_config.** Mirrors the v1.0.0 pattern so a
  checkpoint-only inference path can rebuild the model exactly.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small

from garment_classifier.config import (
    MOBILENET_WEIGHTS_PATH,
    NUM_CLASSES,
)


logger = logging.getLogger(__name__)


# Output dim of MobileNetV3-Small's penultimate Linear (Linear(576, 1024)).
# Hardcoded here -- changing it would require a different architecture.
_MOBILENET_HEAD_IN_FEATURES: int = 1024


class LightweightModel(nn.Module):
    """MobileNetV3-Small with a binary classification head.

    Args:
        num_classes: Number of output logits. Defaults to
            :data:`~garment_classifier.config.NUM_CLASSES` (= 2).
        weights_path: Path to a local MobileNetV3-Small ImageNet state
            dict file. Defaults to
            :data:`~garment_classifier.config.MOBILENET_WEIGHTS_PATH`.

    Raises:
        FileNotFoundError: If ``weights_path`` does not exist. The
            error message points the caller to
            ``scripts/download_assets.py`` for one-shot offline setup.
        RuntimeError: If the local state dict is structurally
            incompatible with the torchvision MobileNetV3-Small
            architecture (missing keys, shape mismatch).
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        weights_path: Path = MOBILENET_WEIGHTS_PATH,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.weights_path = Path(weights_path)

        if not self.weights_path.is_file():
            raise FileNotFoundError(
                f"MobileNetV3-Small weights not found at "
                f"{self.weights_path}. Run "
                "`python scripts/download_assets.py` once with network "
                "access to populate the weights/ directory."
            )

        # Build the architecture WITHOUT torchvision-managed weights.
        # All parameters are then loaded from the local state dict --
        # this is what enforces the offline-first contract. Passing
        # ``weights=None`` also avoids the (otherwise default-ish)
        # auto-download path that would silently violate it.
        self.backbone: nn.Module = mobilenet_v3_small(weights=None)

        state_dict = self._load_local_state_dict(self.weights_path)
        # ``strict=True`` is the right default here: we *built* the
        # exact same architecture torchvision saved, so any key drift
        # is a real problem worth surfacing now (e.g. user pointed at
        # a V2 state dict by mistake).
        try:
            self.backbone.load_state_dict(state_dict, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                "Failed to load MobileNetV3-Small state dict from "
                f"{self.weights_path}: {exc}. The file may be from a "
                "different MobileNet variant (e.g. V3-Large or V2). "
                "Re-run scripts/download_assets.py to refresh."
            ) from exc

        # Replace ONLY the final classifier Linear.
        # MobileNetV3-Small classifier layout:
        #   [0] Linear(576, 1024)
        #   [1] Hardswish()
        #   [2] Dropout(p=0.2)
        #   [3] Linear(1024, 1000)
        # Index [3] is the only piece tied to the 1000-class ImageNet
        # head; [0..2] are general-purpose feature transformations
        # worth keeping for fine-tuning.
        classifier = self.backbone.classifier
        if not isinstance(classifier, nn.Sequential):
            raise RuntimeError(
                "Unexpected MobileNetV3-Small classifier layout: "
                f"{type(classifier).__name__}. torchvision API change?"
            )
        original_final = classifier[-1]
        if not isinstance(original_final, nn.Linear):
            raise RuntimeError(
                "Final classifier layer is not nn.Linear; got "
                f"{type(original_final).__name__}."
            )
        if original_final.in_features != _MOBILENET_HEAD_IN_FEATURES:
            raise RuntimeError(
                "MobileNetV3-Small classifier head input width changed "
                f"from {_MOBILENET_HEAD_IN_FEATURES} to "
                f"{original_final.in_features}. Re-check the torchvision "
                "version pin."
            )
        classifier[-1] = nn.Linear(
            _MOBILENET_HEAD_IN_FEATURES, self.num_classes
        )

        # Snapshot for checkpoint persistence -- mirrors the
        # ``model_config`` field on v1.0.0 GarmentModel checkpoints
        # so downstream tooling (compare.py, LightweightInference) can
        # treat both checkpoint families uniformly at the envelope
        # level.
        self._model_config: Dict[str, Any] = {
            "architecture": "mobilenet_v3_small",
            "num_classes": self.num_classes,
            "head_in_features": _MOBILENET_HEAD_IN_FEATURES,
            "pretrained": "imagenet1k_v1",
        }

        logger.info(
            "LightweightModel: MobileNetV3-Small loaded from %s, "
            "head replaced with Linear(%d, %d).",
            self.weights_path,
            _MOBILENET_HEAD_IN_FEATURES,
            self.num_classes,
        )

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Classify a batch of preprocessed images.

        Args:
            pixel_values: Shape ``(B, 3, 224, 224)``, ``dtype=float32``,
                produced by the shared
                :func:`~garment_classifier.config.load_image_processor`
                (256-shortest-edge resize -> 224 center-crop ->
                ImageNet mean/std normalize). Byte-equivalent to
                MobileNetV3's IMAGENET1K_V1 transform.

        Returns:
            torch.Tensor: Shape ``(B, num_classes)`` raw logits.
        """
        return self.backbone(pixel_values)

    # ------------------------------------------------------------------
    # Checkpoint helpers
    # ------------------------------------------------------------------

    def get_model_config(self) -> Dict[str, Any]:
        """Return the snapshot used to rebuild this model from a checkpoint."""
        return dict(self._model_config)

    @staticmethod
    def _load_local_state_dict(path: Path) -> Dict[str, torch.Tensor]:
        """Load a MobileNet state dict file with safe deserialization.

        Mirrors the safe-load pattern used in
        :class:`garment_classifier.api.GarmentInference`:
        ``weights_only=True`` first, with a logged fallback for older
        PyTorch builds that do not support the keyword.

        Args:
            path: ``.pth`` file produced by
                ``scripts/download_assets.py:download_mobilenet_v3_small``.

        Returns:
            dict[str, Tensor]: The parameter state dict.
        """
        try:
            return torch.load(
                path, map_location="cpu", weights_only=True
            )
        except TypeError:
            logger.warning(
                "torch.load on this PyTorch version does not support "
                "weights_only=True. Falling back to unrestricted "
                "deserialization for %s.",
                path,
            )
        except Exception as exc:
            logger.warning(
                "Safe load (weights_only=True) failed for %s: %s. "
                "Falling back to unrestricted deserialization.",
                path,
                exc,
            )
        return torch.load(path, map_location="cpu", weights_only=False)
