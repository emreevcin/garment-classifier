"""Training loop for :class:`GarmentModel`.

This module defines :class:`Trainer`, which:

* Wraps a model + train/val DataLoaders.
* Uses AdamW with CosineAnnealingLR over the full training horizon.
* Consumes the dataset's :attr:`FashionDataset.class_weights` so the
  imbalanced Topwear/Bottomwear distribution is impossible to forget.
* Performs a one-shot gradient-flow sanity check on the first
  optimizer step (refinement #16) -- guarantees that LoRA adapters
  are actually receiving gradients before we run a full epoch.
* Logs scalar metrics per epoch to a CSV
  (epoch, train_loss, val_loss, accuracy, f1).
* Saves the confusion matrix once at the end of training (or, if
  ``save_confusion_matrix_per_epoch=True``, after each epoch).
* Persists a fully-self-describing checkpoint dict so
  :class:`GarmentInference` can reconstruct the model unambiguously.
"""

from __future__ import annotations

import csv
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from garment_classifier.config import (
    BATCH_SIZE,
    CHECKPOINT_PATH,
    CONFUSION_MATRIX_PATH,
    LABEL_MAP,
    LEARNING_RATE,
    METRICS_LOG,
    MIN_PER_CLASS_F1,
    NUM_EPOCHS,
    NUM_WORKERS,
    WEIGHT_DECAY,
    get_device,
)
from garment_classifier.dataset import FashionDataset
from garment_classifier.model import GarmentModel


logger = logging.getLogger(__name__)


def _seed_worker(_worker_id: int) -> None:
    """Deterministically seed Python and NumPy inside a DataLoader worker.

    PyTorch already seeds ``torch`` itself per worker (base seed +
    worker_id), but does not propagate that seed to ``random`` or
    ``numpy.random``. Without this hook, any worker-side use of those
    RNGs (e.g. inside transforms or augmentations a future contributor
    might add) would draw from non-deterministic state and break
    cross-process reproducibility.

    The ``_worker_id`` parameter is required by PyTorch's
    ``worker_init_fn`` contract but is unused -- the seed is derived
    from ``torch.initial_seed()``, which PyTorch sets to a unique
    deterministic value per worker.
    """
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class Trainer:
    """Trainer for :class:`GarmentModel` on :class:`FashionDataset`.

    Args:
        model: The :class:`GarmentModel` instance to train. The trainer
            moves it to the device returned by :func:`get_device`.
        train_dataset: Training split (already produced by
            :func:`train_val_split`).
        val_dataset: Validation split.
        num_epochs: Number of epochs. Defaults to
            :data:`~garment_classifier.config.NUM_EPOCHS`.
        batch_size: Per-step batch size. Defaults to
            :data:`~garment_classifier.config.BATCH_SIZE`.
        learning_rate: AdamW learning rate. Defaults to
            :data:`~garment_classifier.config.LEARNING_RATE`.
        weight_decay: AdamW weight decay. Defaults to
            :data:`~garment_classifier.config.WEIGHT_DECAY`.
        num_workers: DataLoader worker count. Defaults to
            :data:`~garment_classifier.config.NUM_WORKERS`.
        metrics_log_path: Where to write the per-epoch scalar metrics
            CSV. Defaults to
            :data:`~garment_classifier.config.METRICS_LOG`.
        confusion_matrix_path: Where to write the final confusion
            matrix JSON. Defaults to
            :data:`~garment_classifier.config.CONFUSION_MATRIX_PATH`.
        checkpoint_path: Where to save the trained checkpoint dict.
            Defaults to
            :data:`~garment_classifier.config.CHECKPOINT_PATH`.
        save_confusion_matrix_per_epoch: If ``True``, additionally
            saves ``confusion_matrix_epoch_{n}.json`` next to
            ``confusion_matrix_path`` after each epoch.
        save_optimizer_state: If ``True``, the optimizer state_dict is
            included in the checkpoint (resume support). Defaults to
            ``False`` to keep checkpoints small.
    """

    def __init__(
        self,
        model: GarmentModel,
        train_dataset: FashionDataset,
        val_dataset: FashionDataset,
        num_epochs: int = NUM_EPOCHS,
        batch_size: int = BATCH_SIZE,
        learning_rate: float = LEARNING_RATE,
        weight_decay: float = WEIGHT_DECAY,
        num_workers: int = NUM_WORKERS,
        metrics_log_path: Path = METRICS_LOG,
        confusion_matrix_path: Path = CONFUSION_MATRIX_PATH,
        checkpoint_path: Path = CHECKPOINT_PATH,
        save_confusion_matrix_per_epoch: bool = False,
        save_optimizer_state: bool = False,
        min_per_class_f1: float = MIN_PER_CLASS_F1,
    ) -> None:
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.num_workers = num_workers
        self.metrics_log_path = Path(metrics_log_path)
        self.confusion_matrix_path = Path(confusion_matrix_path)
        self.checkpoint_path = Path(checkpoint_path)
        self.save_confusion_matrix_per_epoch = save_confusion_matrix_per_epoch
        self.save_optimizer_state = save_optimizer_state
        self.min_per_class_f1 = float(min_per_class_f1)

        # Ensure parent directories exist for everything we will write.
        self.metrics_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.confusion_matrix_path.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        self.device: torch.device = get_device()
        self.model.to(self.device)

        # Class-weighted loss: the dataset surfaces the imbalance ratio
        # so the trainer cannot silently train an unbalanced model.
        class_weights = self.train_dataset.class_weights.to(self.device)
        self.criterion: nn.Module = nn.CrossEntropyLoss(weight=class_weights)
        logger.info(
            "CrossEntropyLoss using class weights %s for class counts %s",
            class_weights.tolist(),
            self.train_dataset.class_counts,
        )

        # Optimizer over the model's TRAINABLE params (LoRA + head).
        trainable_params = self.model.trainable_parameters()
        if not trainable_params:
            raise RuntimeError(
                "Model exposes zero trainable parameters; AdamW would "
                "no-op. Verify GarmentModel construction."
            )
        self.optimizer = AdamW(
            trainable_params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        # A dedicated CPU Generator owns the shuffle order. Seeding
        # it from torch's currently-active state propagates the
        # set_seed() call made at CLI startup, so two runs invoked
        # with the same --seed produce byte-identical batch orders.
        # Combined with ``_seed_worker``, this closes the cross-process
        # nondeterminism gap (Risk 6).
        shuffle_generator = torch.Generator()
        shuffle_generator.manual_seed(int(torch.initial_seed()))

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=(self.device.type == "cuda"),
            drop_last=False,
            worker_init_fn=_seed_worker,
            generator=shuffle_generator,
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=(self.device.type == "cuda"),
            drop_last=False,
            worker_init_fn=_seed_worker,
        )

        # Cosine schedule over the FULL training horizon (one step per
        # batch). Computed after DataLoader construction so the step
        # count is exact, and snapshotted so a checkpoint reader can
        # see exactly how the LR was scheduled. ``len(train_loader)``
        # depends on ``batch_size`` and ``len(train_dataset)``, so any
        # change to either re-derives the value here at construction.
        if len(self.train_loader) == 0:
            raise RuntimeError(
                "Train DataLoader produced zero batches. Cannot "
                "configure CosineAnnealingLR."
            )
        self._planned_train_steps: int = (
            self.num_epochs * len(self.train_loader)
        )
        self._actual_train_steps: int = 0
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=self._planned_train_steps
        )

        # One-shot gradient-flow sanity flag (refinement #16).
        self._gradient_check_done: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self) -> None:
        """Run the full training loop and persist artifacts.

        Side effects:
            * Writes per-epoch scalar metrics to ``metrics_log_path``.
            * Writes the final confusion matrix to
              ``confusion_matrix_path`` (and per-epoch copies if
              ``save_confusion_matrix_per_epoch`` is ``True``).
            * Saves the trained checkpoint to ``checkpoint_path``.
        """
        self._init_metrics_log()

        last_confusion: Optional[np.ndarray] = None
        last_f1_per_class: Optional[list] = None
        last_predictions_multiclass: bool = False

        for epoch in range(1, self.num_epochs + 1):
            train_loss = self._train_one_epoch(epoch)
            val_loss, accuracy, f1_macro, f1_per_class, cm = self._validate(
                epoch
            )
            last_confusion = cm
            last_f1_per_class = f1_per_class
            # Degeneracy signal: confusion-matrix column sums reveal
            # which predicted classes were produced at all. If only
            # one column is non-zero, the model is single-class.
            pred_column_sums = cm.sum(axis=0)
            last_predictions_multiclass = (
                int((pred_column_sums > 0).sum()) >= 2
            )

            self._append_metrics_row(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                accuracy=accuracy,
                f1_macro=f1_macro,
                f1_per_class=f1_per_class,
            )

            if self.save_confusion_matrix_per_epoch:
                self._save_confusion_matrix(
                    cm,
                    self.confusion_matrix_path.with_name(
                        f"confusion_matrix_epoch_{epoch}.json"
                    ),
                )

            logger.info(
                "epoch %d/%d  train_loss=%.4f  val_loss=%.4f  "
                "acc=%.4f  f1_macro=%.4f  f1_per_class=%s",
                epoch,
                self.num_epochs,
                train_loss,
                val_loss,
                accuracy,
                f1_macro,
                [round(x, 4) for x in f1_per_class],
            )

        if last_confusion is not None:
            self._save_confusion_matrix(
                last_confusion, self.confusion_matrix_path
            )

        # Minority-class collapse detection. Run after the final
        # epoch, on the last val pass, so transient early-epoch
        # degeneracy does not kill a converging run. Two signals
        # failing at end-of-training means the model is effectively
        # single-class and the training was a failure.
        if last_f1_per_class is not None:
            self._assert_no_class_collapse(
                f1_per_class=last_f1_per_class,
                predictions_multiclass=last_predictions_multiclass,
            )

        # Scheduler-step accounting (Risk 2). If the realized step count
        # differs from ``T_max``, the cosine schedule was either
        # truncated or wrapped, which changes the effective LR profile
        # in a way that is easy to overlook. Surface it loudly.
        if self._actual_train_steps != self._planned_train_steps:
            logger.warning(
                "Cosine scheduler step mismatch: planned T_max=%d, "
                "actual steps=%d. The LR profile differs from the "
                "configured cosine schedule.",
                self._planned_train_steps,
                self._actual_train_steps,
            )

        self._save_checkpoint()

    # ------------------------------------------------------------------
    # Epoch loops
    # ------------------------------------------------------------------

    def _train_one_epoch(self, epoch: int) -> float:
        """Run one training epoch and return the mean batch loss."""
        self.model.train()
        loss_sum = 0.0
        sample_count = 0

        progress = tqdm(
            self.train_loader,
            desc=f"train {epoch}/{self.num_epochs}",
            leave=False,
        )
        for batch in progress:
            pixel_values = batch["pixel_values"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(pixel_values)
            loss = self.criterion(logits, labels)
            loss.backward()

            # First-step gradient-flow sanity check (refinement #16).
            if not self._gradient_check_done:
                self._assert_gradients_flowing()
                self._gradient_check_done = True

            self.optimizer.step()
            self.scheduler.step()
            self._actual_train_steps += 1

            batch_size = labels.size(0)
            loss_sum += loss.item() * batch_size
            sample_count += batch_size
            progress.set_postfix(loss=loss.item())

        if sample_count == 0:
            raise RuntimeError(
                "Training epoch processed zero samples. "
                "Train DataLoader is empty."
            )
        return loss_sum / sample_count

    @torch.no_grad()
    def _validate(
        self, epoch: int
    ) -> "tuple[float, float, float, list[float], np.ndarray]":
        """Run one validation pass and return loss + metrics + matrix.

        Returns:
            Tuple of ``(val_loss, accuracy, f1_macro, f1_per_class, cm)``.
            ``f1_per_class`` is a list of length ``len(LABEL_MAP)``
            ordered by ``sorted(LABEL_MAP.keys())``.
        """
        self.model.eval()
        loss_sum = 0.0
        sample_count = 0
        all_preds: list[int] = []
        all_labels: list[int] = []

        progress = tqdm(
            self.val_loader,
            desc=f"val   {epoch}/{self.num_epochs}",
            leave=False,
        )
        for batch in progress:
            pixel_values = batch["pixel_values"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)

            logits = self.model(pixel_values)
            loss = self.criterion(logits, labels)
            preds = logits.argmax(dim=-1)

            batch_size = labels.size(0)
            loss_sum += loss.item() * batch_size
            sample_count += batch_size
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

        if sample_count == 0:
            raise RuntimeError(
                "Validation pass processed zero samples. "
                "Val DataLoader is empty."
            )

        ordered_labels = sorted(LABEL_MAP.keys())
        val_loss = loss_sum / sample_count
        accuracy = float(accuracy_score(all_labels, all_preds))
        # macro = unweighted mean over per-class F1. Symmetric in
        # ``pos_label`` and robust to imbalance -- the right default
        # for a thesis-grade scalar on this dataset. Per-class F1s are
        # also logged for transparency.
        f1_macro = float(
            f1_score(
                all_labels,
                all_preds,
                labels=ordered_labels,
                average="macro",
                zero_division=0,
            )
        )
        f1_per_class = [
            float(x)
            for x in f1_score(
                all_labels,
                all_preds,
                labels=ordered_labels,
                average=None,
                zero_division=0,
            )
        ]
        cm = confusion_matrix(
            all_labels, all_preds, labels=ordered_labels
        )
        return val_loss, accuracy, f1_macro, f1_per_class, cm

    # ------------------------------------------------------------------
    # Sanity checks
    # ------------------------------------------------------------------

    def _assert_no_class_collapse(
        self,
        f1_per_class: list,
        predictions_multiclass: bool,
    ) -> None:
        """Fail loudly if the final model is effectively single-class.

        Checks two independent collapse signals on the last val pass:

        * Any per-class F1 below :attr:`min_per_class_f1`. The
          majority class's F1 can mask a minority-class F1 of 0, so
          we check each class independently.
        * Zero predictions for at least one class (detected via
          confusion-matrix column sums). A model that never outputs
          one of the labels is the textbook "always predicts X"
          failure.

        Raises:
            RuntimeError: If either signal indicates collapse.
        """
        if not predictions_multiclass:
            raise RuntimeError(
                "Minority-class collapse: final val predictions "
                "contain only one class. Model is effectively "
                "single-class (always predicting the majority). "
                "Check data balance and training stability."
            )
        below = [
            (LABEL_MAP[i], f1)
            for i, f1 in enumerate(f1_per_class)
            if f1 < self.min_per_class_f1
        ]
        if below:
            raise RuntimeError(
                "Minority-class collapse: final val F1 below "
                f"threshold {self.min_per_class_f1:.2f} for class(es): "
                f"{below}. The model has drifted toward the majority "
                "class. Review class balance, class weights, and the "
                "training loss curve."
            )
        logger.info(
            "Class-collapse check passed: per-class F1 = %s",
            [round(x, 4) for x in f1_per_class],
        )

    def _assert_gradients_flowing(self) -> None:
        """Verify gradients reach BOTH the LoRA adapters and the head.

        Run exactly once, immediately after the first ``loss.backward()``
        call. The check is split across two trainable subsystems:

        * ``lora_*`` parameters in the wrapped backbone.
        * ``head.*`` parameters in the classification head.

        Both must receive at least one non-zero gradient on the first
        step. The earlier (weaker) version of this check broke on the
        first non-zero-gradient parameter, which meant a working head
        + a fully broken LoRA path would still pass -- the most
        dangerous failure mode given that a head trained on a frozen
        backbone is still a (worse) classifier.

        Raises:
            RuntimeError: If either subsystem has no parameter with a
                non-zero gradient.
        """
        lora_ok = False
        head_ok = False
        for name, param in self.model.named_parameters():
            if not param.requires_grad or param.grad is None:
                continue
            if not torch.is_floating_point(param.grad):
                continue
            if param.grad.abs().sum().item() <= 0:
                continue
            if "lora_" in name:
                lora_ok = True
            elif name.startswith("head."):
                head_ok = True
            if lora_ok and head_ok:
                break

        if not lora_ok:
            raise RuntimeError(
                "Gradient-flow sanity check failed: no LoRA parameter "
                "received a non-zero gradient on the first step. The "
                "forward pass is bypassing the wrapped attention "
                "blocks -- training would silently freeze LoRA at its "
                "random initialization."
            )
        if not head_ok:
            raise RuntimeError(
                "Gradient-flow sanity check failed: no classification "
                "head parameter received a non-zero gradient on the "
                "first step. The loss is not reaching the head."
            )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _init_metrics_log(self) -> None:
        """Create (or overwrite) the metrics CSV with a header row.

        Columns are kept scalar-only per refinement #12. ``f1_macro``
        is the headline metric (symmetric, imbalance-robust); per-class
        F1 columns (``f1_<class>``) are included for transparency in
        thesis reporting.
        """
        per_class_headers = [
            f"f1_{LABEL_MAP[i]}" for i in sorted(LABEL_MAP.keys())
        ]
        with self.metrics_log_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "epoch",
                    "train_loss",
                    "val_loss",
                    "accuracy",
                    "f1_macro",
                    *per_class_headers,
                ]
            )

    def _append_metrics_row(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        accuracy: float,
        f1_macro: float,
        f1_per_class: list,
    ) -> None:
        """Append one epoch's scalar metrics to the CSV."""
        with self.metrics_log_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    epoch,
                    f"{train_loss:.6f}",
                    f"{val_loss:.6f}",
                    f"{accuracy:.6f}",
                    f"{f1_macro:.6f}",
                    *(f"{x:.6f}" for x in f1_per_class),
                ]
            )

    def _save_confusion_matrix(
        self, cm: np.ndarray, path: Path
    ) -> None:
        """Write a confusion matrix as JSON with explicit axis metadata.

        sklearn's :func:`~sklearn.metrics.confusion_matrix` returns
        ``C[i, j] = #(true=i, pred=j)``. The serialized JSON makes this
        explicit via ``rows`` and ``columns`` keys so a downstream
        consumer can never confuse the axes (e.g., transpose by
        accident when computing per-class precision/recall).
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        labels_sorted = sorted(LABEL_MAP.keys())
        payload: Dict[str, Any] = {
            "labels": [LABEL_MAP[i] for i in labels_sorted],
            "label_indices": labels_sorted,
            "rows": "true",
            "columns": "predicted",
            "matrix": cm.astype(int).tolist(),
        }
        with path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    def _save_checkpoint(self) -> None:
        """Persist the trained checkpoint as a single ``.pt`` file.

        Format follows refinement #11:

        ::

            {
              "lora_state_dict": ...,
              "head_state_dict": ...,
              "label_map": {0: "top", 1: "bottom"},
              "config_snapshot": {...},   # training hyperparameters
              "model_config": {...},      # model-shaping hyperparameters
              "optimizer_state_dict": ... # optional
            }
        """
        checkpoint: Dict[str, Any] = {
            "lora_state_dict": self.model.lora_state_dict(),
            "head_state_dict": self.model.head_state_dict(),
            "label_map": dict(LABEL_MAP),
            "config_snapshot": {
                "num_epochs": self.num_epochs,
                "batch_size": self.batch_size,
                "learning_rate": self.learning_rate,
                "weight_decay": self.weight_decay,
                "train_class_counts": self.train_dataset.class_counts,
                "val_class_counts": self.val_dataset.class_counts,
                # Scheduler accounting (Risk 2): both planned and
                # realized step counts are persisted so a checkpoint
                # reader can reconstruct the LR schedule exactly.
                "planned_train_steps": self._planned_train_steps,
                "actual_train_steps": self._actual_train_steps,
            },
            "model_config": self.model.get_model_config(),
        }
        if self.save_optimizer_state:
            checkpoint["optimizer_state_dict"] = self.optimizer.state_dict()

        torch.save(checkpoint, self.checkpoint_path)
        logger.info("Saved checkpoint to %s", self.checkpoint_path)
