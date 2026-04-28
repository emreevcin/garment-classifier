"""Production inference API for MobileNetV3-Small garment classification.

Single public class: :class:`LightweightInference`.

Usage::

    from garment_classifier import LightweightInference
    from PIL import Image

    infer = LightweightInference("weights/checkpoint_lightweight.pt")
    result = infer.predict(Image.open("shirt.jpg"))
    # {"label": "top", "confidence": 0.9997}
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from garment_classifier.config import LABEL_MAP, get_device
from garment_classifier.lightweight_model import LightweightModel


logger = logging.getLogger(__name__)

# Preprocessing pipeline — byte-equivalent to MobileNetV3 IMAGENET1K_V1
# transforms and to the DINOv2 AutoImageProcessor used during training.
# Requires no downloaded files.
_PREPROCESS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


class LightweightInference:
    """Load a MobileNetV3-Small checkpoint and classify garment images.

    Args:
        checkpoint_path: Path to a ``.pt`` file produced by
            ``garment-train-lightweight`` or ``garment-train-distillation``.
        device: Optional explicit ``torch.device``. Defaults to
            :func:`~garment_classifier.config.get_device`.

    Raises:
        FileNotFoundError: If ``checkpoint_path`` does not exist.
        RuntimeError: If the checkpoint is missing required keys, or if its
            ``label_map`` disagrees with the canonical ``{0: "top", 1: "bottom"}``.
    """

    REQUIRED_KEYS = ("student_state_dict", "label_map", "model_config")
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
                "Train a model first via `garment-train-lightweight` or "
                "`garment-train-distillation`."
            )

        checkpoint = self._safe_load_checkpoint(self.checkpoint_path)

        missing = [k for k in self.REQUIRED_KEYS if k not in checkpoint]
        if missing:
            raise RuntimeError(
                f"Checkpoint at {self.checkpoint_path} is missing required "
                f"keys: {missing}."
            )

        # Triple-anchor label-map validation.
        saved_map = {int(k): v for k, v in checkpoint["label_map"].items()}
        if saved_map != LABEL_MAP:
            raise RuntimeError(
                f"Checkpoint label_map {saved_map} disagrees with "
                f"package LABEL_MAP {LABEL_MAP}."
            )
        if saved_map != self._CANONICAL_LABEL_MAP:
            raise RuntimeError(
                f"Checkpoint label_map {saved_map} does not match "
                f"canonical anchor {self._CANONICAL_LABEL_MAP}."
            )
        if LABEL_MAP != self._CANONICAL_LABEL_MAP:
            raise RuntimeError(
                f"Package LABEL_MAP has drifted from canonical anchor "
                f"{self._CANONICAL_LABEL_MAP}."
            )
        self._label_map: Dict[int, str] = saved_map

        model_config = checkpoint["model_config"]
        self.model = LightweightModel(num_classes=model_config["num_classes"])
        self.model.load_state_dict(checkpoint["student_state_dict"], strict=True)

        self.device: torch.device = device or get_device()
        self.model.to(self.device)
        self.model.eval()

        logger.info(
            "LightweightInference loaded %s on %s",
            self.checkpoint_path,
            self.device,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(
        self,
        image: Union[Image.Image, np.ndarray],
    ) -> Dict[str, Any]:
        """Classify a single garment image.

        Args:
            image: A PIL ``Image`` (any mode, converted to RGB internally)
                or a NumPy array of shape ``(H, W, 3)`` with ``uint8`` values.

        Returns:
            ``{"label": "top" | "bottom", "confidence": float}``

        Raises:
            TypeError: If ``image`` is neither a PIL Image nor a NumPy array.
            RuntimeError: If the model produces an unexpected output shape.
        """
        self.model.eval()

        if isinstance(image, np.ndarray):
            pil_image = Image.fromarray(image.astype(np.uint8)).convert("RGB")
        elif isinstance(image, Image.Image):
            pil_image = image.convert("RGB")
        else:
            raise TypeError(
                f"image must be a PIL Image or numpy ndarray, got "
                f"{type(image).__name__}."
            )

        pixel_values = _PREPROCESS(pil_image).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            logits = self.model(pixel_values)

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
                f"Model produced label index {predicted_idx} not in "
                f"label_map {self._label_map}."
            )

        return {
            "label": self._label_map[predicted_idx],
            "confidence": confidence,
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_load_checkpoint(path: Path) -> Dict[str, Any]:
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            logger.warning(
                "weights_only=True not supported on this PyTorch version; "
                "falling back for %s.",
                path,
            )
        except Exception as exc:
            logger.warning(
                "Safe load failed for %s: %s. Falling back.", path, exc
            )
        return torch.load(path, map_location="cpu", weights_only=False)
