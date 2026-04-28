"""Inference API for :class:`LightweightModel` checkpoints.

This module is the v1.1.0 counterpart to
:class:`~garment_classifier.api.GarmentInference`. It loads checkpoints
produced by :class:`~garment_classifier.lightweight_trainer.LightweightTrainer`
(envelope key: ``student_state_dict``) and exposes the same
``predict() -> {"label", "confidence", "latency"}`` contract.

The two inference classes are intentionally non-interchangeable:
:class:`GarmentInference` requires ``lora_state_dict`` /
``head_state_dict`` (rejecting student checkpoints), and this class
requires ``student_state_dict`` (rejecting DINO checkpoints). The
contract isolation is what lets downstream tooling
(:mod:`garment_classifier.compare`) route a checkpoint to the right
loader by inspecting the file once.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

from garment_classifier.config import (
    LABEL_MAP,
    get_device,
    load_image_processor,
)
from garment_classifier.lightweight_model import LightweightModel


logger = logging.getLogger(__name__)


class LightweightInference:
    """Run single-image predictions from a lightweight student checkpoint.

    Args:
        checkpoint_path: Path to a ``.pt`` file produced by
            :class:`~garment_classifier.lightweight_trainer.LightweightTrainer`.
        device: Optional explicit ``torch.device``. Defaults to
            :func:`~garment_classifier.config.get_device`.

    Raises:
        FileNotFoundError: If ``checkpoint_path`` does not exist.
        RuntimeError: If the checkpoint is missing required keys, or
            if its ``label_map`` disagrees with the canonical
            ``{0: "top", 1: "bottom"}`` anchor.
    """

    REQUIRED_KEYS = (
        "student_state_dict",
        "label_map",
        "model_config",
    )

    _CANONICAL_LABEL_MAP: Dict[int, str] = {0: "top", 1: "bottom"}

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        device: Optional[torch.device] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found at {self.checkpoint_path}. "
                "Train a lightweight model first via "
                "`garment-train-lightweight` or `garment-train-distillation`."
            )

        checkpoint = self._safe_load_checkpoint(self.checkpoint_path)

        missing_keys = [
            k for k in self.REQUIRED_KEYS if k not in checkpoint
        ]
        if missing_keys:
            raise RuntimeError(
                f"Checkpoint at {self.checkpoint_path} is missing "
                f"required keys: {missing_keys}. Was it produced by "
                "LightweightTrainer? (Note: GarmentInference checkpoints "
                "from v1.0.0 are NOT compatible with this loader.)"
            )

        # Triple-anchored label-map validation -- identical contract
        # to v1.0.0 GarmentInference, so a coordinated swap of
        # LABEL_MAP and SUBCATEGORY_TO_LABEL elsewhere in the package
        # is still caught here.
        saved_label_map = {
            int(k): v for k, v in checkpoint["label_map"].items()
        }
        if saved_label_map != LABEL_MAP:
            raise RuntimeError(
                "Checkpoint label_map disagrees with the package's "
                f"LABEL_MAP. Checkpoint: {saved_label_map}. "
                f"Package: {LABEL_MAP}."
            )
        if saved_label_map != self._CANONICAL_LABEL_MAP:
            raise RuntimeError(
                "Checkpoint label_map does not match the canonical "
                f"semantic anchor {self._CANONICAL_LABEL_MAP}. "
                f"Checkpoint: {saved_label_map}."
            )
        if LABEL_MAP != self._CANONICAL_LABEL_MAP:
            raise RuntimeError(
                "Package LABEL_MAP has drifted from the canonical "
                f"anchor {self._CANONICAL_LABEL_MAP}. Got: {LABEL_MAP}."
            )
        self._label_map: Dict[int, str] = saved_label_map

        # Reconstruct using the embedded model_config so that future
        # student variants (e.g. different num_classes) load correctly.
        model_config = checkpoint["model_config"]
        self.model = LightweightModel(
            num_classes=model_config["num_classes"],
        )
        self.model.load_state_dict(
            checkpoint["student_state_dict"], strict=True
        )

        self.device: torch.device = device or get_device()
        self.model.to(self.device)
        self.model.eval()

        # Shared preprocessor: identical to training and to the v1.0.0
        # inference path. This is what makes the student / teacher
        # comparison fair at evaluation time.
        self._processor = load_image_processor()

        self._warm_up()

        logger.info(
            "LightweightInference loaded checkpoint %s on device %s",
            self.checkpoint_path,
            self.device,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        """Classify a single image.

        Args:
            image_path: Filesystem path to a JPEG/PNG/etc.

        Returns:
            dict: ``{"label": "top" | "bottom", "confidence": float,
            "latency": float}`` -- same schema as
            :class:`~garment_classifier.api.GarmentInference.predict`.
            ``latency`` is the model forward-pass time in seconds with
            explicit accelerator synchronization on both sides.

        Raises:
            FileNotFoundError: If ``image_path`` does not exist.
            RuntimeError: If the image cannot be decoded, or if the
                model produces an unexpected output shape.
        """
        self.model.eval()

        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")

        try:
            with Image.open(path) as raw:
                raw.load()
                image = raw.convert("RGB")
        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            SyntaxError,
            EOFError,
            Image.DecompressionBombError,
        ) as exc:
            raise RuntimeError(
                f"Failed to load image at {path}: {exc}"
            ) from exc

        processed = self._processor(images=image, return_tensors="pt")
        pixel_values = processed["pixel_values"].to(self.device)

        self._sync_device()
        start = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(pixel_values)
        self._sync_device()
        latency = time.perf_counter() - start

        if logits.ndim != 2 or logits.shape[0] != 1:
            raise RuntimeError(
                f"Unexpected logits shape {tuple(logits.shape)} "
                "(expected (1, num_classes))."
            )

        probs = F.softmax(logits, dim=-1).squeeze(0)
        confidence_tensor, predicted_idx_tensor = probs.max(dim=-1)
        predicted_idx = int(predicted_idx_tensor.item())
        confidence = float(confidence_tensor.item())

        if predicted_idx not in self._label_map:
            raise RuntimeError(
                f"Model produced label index {predicted_idx} which is "
                f"not in label_map {self._label_map}."
            )

        return {
            "label": self._label_map[predicted_idx],
            "confidence": confidence,
            "latency": latency,
        }

    # ------------------------------------------------------------------
    # Internals (mirrored from GarmentInference for behavior parity)
    # ------------------------------------------------------------------

    def _sync_device(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            return
        if self.device.type == "mps":
            mps_module = getattr(torch, "mps", None)
            if mps_module is not None and hasattr(mps_module, "synchronize"):
                mps_module.synchronize()

    @staticmethod
    def _safe_load_checkpoint(path: Path) -> Dict[str, Any]:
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
                "Safe checkpoint load failed for %s: %s. Falling back "
                "to unrestricted deserialization.",
                path,
                exc,
            )
        return torch.load(path, map_location="cpu", weights_only=False)

    def _warm_up(self) -> None:
        try:
            dummy_image = Image.new("RGB", (224, 224))
            processed = self._processor(
                images=dummy_image, return_tensors="pt"
            )
            pixel_values = processed["pixel_values"].to(self.device)
            self._sync_device()
            with torch.inference_mode():
                self.model(pixel_values)
            self._sync_device()
        except Exception as exc:
            logger.warning(
                "Inference warm-up failed (%s). The first predict() "
                "call may report inflated latency.",
                exc,
            )
