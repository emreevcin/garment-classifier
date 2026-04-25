"""High-level inference interface for trained garment classifiers.

This module defines :class:`GarmentInference`, the public API for
making predictions from a trained checkpoint:

>>> infer = GarmentInference("weights/checkpoint.pt")
>>> infer.predict("data/images/1163.jpg")
{'label': 'top', 'confidence': 0.987, 'latency': 0.041}

Design contracts enforced here:

* **Single source of truth for preprocessing.** The same
  :class:`AutoImageProcessor` used during training (loaded via
  :func:`garment_classifier.config.load_image_processor`) is used at
  inference, guaranteeing byte-identical preprocessing.
* **Self-describing checkpoint.** The model is reconstructed from the
  ``model_config`` dict embedded in the checkpoint -- not from
  module-level defaults -- so a checkpoint trained with non-default
  LoRA rank/alpha/target_modules still loads correctly.
* **Latency = forward pass only.** Disk I/O and preprocessing are
  excluded; the timer wraps only the ``model(pixel_values)`` call,
  with explicit accelerator synchronization where applicable.
* **Eval mode + no_grad.** The model is set to ``eval()`` once at
  construction, and prediction runs inside ``torch.inference_mode()``.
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
from garment_classifier.model import GarmentModel


logger = logging.getLogger(__name__)


class GarmentInference:
    """Load a trained checkpoint and run single-image predictions.

    Args:
        checkpoint_path: Path to a ``.pt`` file produced by
            :class:`~garment_classifier.trainer.Trainer`.
        device: Optional explicit ``torch.device``. Defaults to the
            value returned by :func:`get_device`.

    Raises:
        FileNotFoundError: If ``checkpoint_path`` does not exist.
        RuntimeError: If the checkpoint is missing required keys, if
            its ``label_map`` disagrees with the package's
            :data:`~garment_classifier.config.LABEL_MAP`, or if either
            map disagrees with the canonical
            ``{0: "top", 1: "bottom"}`` anchor (defense in depth
            against a coordinated swap of the package's LABEL_MAP and
            the dataset's SUBCATEGORY_TO_LABEL).
    """

    REQUIRED_KEYS = (
        "lora_state_dict",
        "head_state_dict",
        "label_map",
        "model_config",
    )

    # Canonical anchor literal: independent of any module-level
    # constant, this is the ONLY mapping that produces semantically
    # correct predictions given the dataset's Topwear=0, Bottomwear=1
    # filter contract. Hard-coding it here means a coordinated
    # corruption of LABEL_MAP and SUBCATEGORY_TO_LABEL elsewhere in
    # the package is still caught at inference time.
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
                "Train a model first via `python scripts/run_training.py`."
            )

        checkpoint = self._safe_load_checkpoint(self.checkpoint_path)

        missing_keys = [
            k for k in self.REQUIRED_KEYS if k not in checkpoint
        ]
        if missing_keys:
            raise RuntimeError(
                f"Checkpoint at {self.checkpoint_path} is missing "
                f"required keys: {missing_keys}. Was it produced by "
                "an older or incompatible Trainer version?"
            )

        # Triple-anchored label-map validation:
        #   (1) checkpoint must equal the package's LABEL_MAP,
        #   (2) checkpoint must equal the canonical literal anchor,
        #   (3) the package's LABEL_MAP must equal the canonical
        #       literal anchor.
        # All three checks must pass; any single one is insufficient
        # because a coordinated swap could leave (1) consistent while
        # silently inverting semantics.
        saved_label_map = {
            int(k): v for k, v in checkpoint["label_map"].items()
        }
        if saved_label_map != LABEL_MAP:
            raise RuntimeError(
                "Checkpoint label_map disagrees with the package's "
                f"LABEL_MAP. Checkpoint: {saved_label_map}. "
                f"Package: {LABEL_MAP}. Refusing to load to prevent "
                "silently mislabeled predictions."
            )
        if saved_label_map != self._CANONICAL_LABEL_MAP:
            raise RuntimeError(
                "Checkpoint label_map does not match the canonical "
                f"semantic anchor {self._CANONICAL_LABEL_MAP}. "
                f"Checkpoint: {saved_label_map}. The dataset filter "
                "contract requires 0='top', 1='bottom'."
            )
        if LABEL_MAP != self._CANONICAL_LABEL_MAP:
            raise RuntimeError(
                "Package LABEL_MAP has drifted from the canonical "
                f"anchor {self._CANONICAL_LABEL_MAP}. Got: "
                f"{LABEL_MAP}. This indicates a code-level "
                "regression; refusing to run inference."
            )
        self._label_map: Dict[int, str] = saved_label_map

        # Reconstruct the model with the EXACT hyperparameters used at
        # training time. Pulling them from the checkpoint (not from
        # module defaults) lets a checkpoint trained with a
        # non-default LoRA rank still load correctly here.
        model_config = checkpoint["model_config"]
        self.model = GarmentModel(
            num_classes=model_config["num_classes"],
            lora_rank=model_config["lora_rank"],
            lora_alpha=model_config["lora_alpha"],
            lora_dropout=model_config["lora_dropout"],
            target_modules=list(model_config["target_modules"]),
            head_hidden_dim=model_config["head_hidden_dim"],
            head_dropout=model_config["head_dropout"],
        )

        # Load adapter + head weights. ``load_lora_state_dict`` is the
        # hardened version that raises on key mismatch, so a
        # silently-zeroed adapter set is impossible.
        self.model.load_lora_state_dict(checkpoint["lora_state_dict"])
        self.model.load_head_state_dict(checkpoint["head_state_dict"])

        self.device: torch.device = device or get_device()
        self.model.to(self.device)
        self.model.eval()

        # Shared preprocessor: identical to training (refinement #3, #10).
        self._processor = load_image_processor()

        # Warm-up forward pass. CUDA / MPS pay a one-time per-process
        # initialization cost (kernel JIT, memory pool setup, MPS
        # graph compilation) on the FIRST forward pass. Without this
        # warm-up, the latency reported for the first ``predict()``
        # call would be inflated by an order of magnitude relative to
        # subsequent calls -- a serious problem for latency reporting
        # in a research context.
        self._warm_up()

        logger.info(
            "GarmentInference loaded checkpoint %s on device %s",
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
            "latency": float}``.

            **``confidence`` is the raw softmax probability of the
            predicted class -- it is NOT a calibrated probability.**
            Modern neural networks trained with cross-entropy (and
            especially with class-weighted loss as we do here) are
            well-known to be over-confident: a reported 0.95 should
            not be interpreted as "95% chance of being correct" in
            evaluation contexts. For thesis-grade uncertainty
            quantification, perform temperature scaling on a held-out
            calibration set and apply it post-hoc; this method
            intentionally does not do so.

            ``latency`` is the model forward-pass time in seconds
            (preprocessing, disk I/O, and softmax all excluded), with
            explicit accelerator synchronization where applicable.

        Raises:
            FileNotFoundError: If ``image_path`` does not exist.
            RuntimeError: If the image cannot be opened/decoded, or if
                the model produces an unexpected output shape.
        """
        # Idempotently re-enter eval mode. ``self.model.eval()`` was
        # already called in ``__init__``, but a caller could have
        # mutated ``infer.model.train()`` between predict calls. Eval
        # is the only correct mode here, so we enforce it on every
        # call (cheap; no parameter changes).
        self.model.eval()

        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")

        # I/O + preprocessing OUTSIDE the latency timer.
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

        # Forward pass ONLY (refinement #15). Sync the accelerator on
        # both sides so the wall-clock window matches the actual
        # GPU/MPS work, not just the kernel launch.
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
    # Internals
    # ------------------------------------------------------------------

    def _sync_device(self) -> None:
        """Block until pending work on the active device finishes.

        Required for accurate latency measurement on CUDA / MPS, where
        kernel launches return immediately. A no-op on CPU.
        """
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            return
        if self.device.type == "mps":
            mps_module = getattr(torch, "mps", None)
            if mps_module is not None and hasattr(mps_module, "synchronize"):
                mps_module.synchronize()

    @staticmethod
    def _safe_load_checkpoint(path: Path) -> Dict[str, Any]:
        """Load a checkpoint with the safest deserialization available.

        Prefers ``weights_only=True`` (introduced in PyTorch 2.4 and
        the default in 2.6+), which restricts unpickling to a
        well-known allowlist of types -- tensors, primitives,
        list/tuple/dict/set. This blocks arbitrary code execution
        even if the checkpoint file is tampered with, e.g. by an
        attacker with write access to ``./weights/``.

        Falls back to ``weights_only=False`` only if the safe path
        rejects the file (older PyTorch, or a checkpoint produced by
        a future trainer with non-allowlisted contents) -- with a
        loud warning so the trust assumption is visible.

        Args:
            path: Checkpoint file path.

        Returns:
            dict: The loaded checkpoint payload.
        """
        try:
            return torch.load(
                path, map_location="cpu", weights_only=True
            )
        except TypeError:
            # ``weights_only`` keyword does not exist on this torch
            # version. Fall through to the legacy load path with a
            # warning.
            logger.warning(
                "torch.load on this PyTorch version does not support "
                "weights_only=True. Falling back to unrestricted "
                "deserialization for %s.",
                path,
            )
        except Exception as exc:  # pickle errors, allowlist failures
            logger.warning(
                "Safe checkpoint load (weights_only=True) failed for "
                "%s: %s. Falling back to unrestricted deserialization. "
                "This is only safe if you fully trust the file's "
                "origin.",
                path,
                exc,
            )
        return torch.load(path, map_location="cpu", weights_only=False)

    def _warm_up(self) -> None:
        """Run one dummy forward pass to amortize one-time init costs.

        Uses a 224x224 black RGB image fed through the SAME processor
        and model path that ``predict`` will use, ensuring all lazy
        kernel compilation, MPS graph caching, and CUDA memory pool
        initialization happens before the first user-visible
        ``predict()`` call. The processor is invoked here so the
        warm-up tensor matches the processor's true output shape
        regardless of its configuration.
        """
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
        except Exception as exc:  # warm-up is best-effort
            logger.warning(
                "Inference warm-up forward pass failed (%s). The "
                "first predict() call may report inflated latency.",
                exc,
            )
