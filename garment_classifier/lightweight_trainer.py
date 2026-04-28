"""Trainer for :class:`LightweightModel`, with optional KD from a teacher.

This module is the v1.1.0 training-loop counterpart to v1.0.0's
:class:`~garment_classifier.trainer.Trainer`. It mirrors the same
patterns -- AdamW + CosineAnnealingLR over the full horizon,
class-weighted cross-entropy via the dataset's
:attr:`~garment_classifier.dataset.FashionDataset.class_weights`,
deterministic DataLoader workers, scheduler-step accounting, metrics
CSV with the v1.0.0 column layout -- but is decoupled from any
LoRA-specific helpers so it can train a plain MobileNet end-to-end.

Two execution modes share a single epoch loop:

* **Baseline (Task 1).** Constructed with ``teacher=None``. Pure
  cross-entropy. Trains MobileNetV3-Small directly on tops/bottoms
  (Task 1 of the supervisor brief).
* **Knowledge distillation (Task 3).** Constructed with a frozen
  ``teacher`` GarmentModel and a :class:`DistillationConfig`. Loss is
  ``alpha*CE + (1-alpha)*T^2*KL`` (see
  :func:`garment_classifier.distillation.distillation_loss`).

Importantly, the teacher is fed the SAME pixel tensor as the student
on every step -- we deliberately reuse a single dataloader and a
single :class:`AutoImageProcessor`, which is the cheapest way to
guarantee preprocessing identity (the #1 distillation pitfall).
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
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from garment_classifier.config import (
    BATCH_SIZE,
    LABEL_MAP,
    LEARNING_RATE,
    LIGHTWEIGHT_CHECKPOINT_PATH,
    METRICS_LOG,
    MIN_PER_CLASS_F1,
    NUM_EPOCHS,
    NUM_WORKERS,
    RESULTS_DIR,
    WEIGHT_DECAY,
    get_device,
)
from garment_classifier.distillation import (
    DistillationConfig,
    distillation_loss,
    teacher_forward,
)
from garment_classifier.lightweight_model import LightweightModel


logger = logging.getLogger(__name__)


def _seed_worker(_worker_id: int) -> None:
    """Deterministically seed Python and NumPy inside a DataLoader worker.

    Mirrors ``garment_classifier.trainer._seed_worker`` -- duplicated
    here only to avoid importing v1.0.0's trainer from the v1.1.0
    module (keeps the dependency direction one-way: v1.1.0 modules may
    import config / inference, not v1.0.0 trainer internals).
    """
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class LightweightTrainer:
    """Train :class:`LightweightModel`, optionally via KD from a teacher.

    Args:
        model: The :class:`LightweightModel` instance to train. Moved
            to the device returned by
            :func:`~garment_classifier.config.get_device`.
        train_dataset: Training split. Must expose ``.class_counts``
            and ``.class_weights`` (the v1.0.0 datasets all do).
        val_dataset: Validation split.
        teacher: Optional frozen teacher (typically a
            :class:`~garment_classifier.model.GarmentModel`). When
            provided, ``distillation`` must also be set; the loss
            switches to :func:`distillation_loss`. The teacher is
            forced into ``eval()`` mode and its parameters into
            ``requires_grad=False``.
        distillation: Required iff ``teacher`` is provided.
        num_epochs / batch_size / learning_rate / weight_decay /
        num_workers: Standard hyperparameters with defaults pulled
            from :mod:`garment_classifier.config`.
        metrics_log_path: Per-epoch scalar metrics CSV. Defaults to
            :data:`~garment_classifier.config.METRICS_LOG`. Callers
            should override per-run to avoid clobbering v1.0.0's log.
        confusion_matrix_path: Final confusion-matrix JSON. Defaults
            to ``results/confusion_matrix_lightweight.json``.
        checkpoint_path: Where to save the trained checkpoint.
            Defaults to
            :data:`~garment_classifier.config.LIGHTWEIGHT_CHECKPOINT_PATH`.
        save_optimizer_state: If ``True``, the optimizer state dict is
            included in the checkpoint. Default ``False``.
        min_per_class_f1: End-of-training per-class F1 floor. Defaults
            to :data:`~garment_classifier.config.MIN_PER_CLASS_F1`.

    Raises:
        ValueError: If exactly one of ``teacher`` / ``distillation``
            is provided (both or neither is required).
    """

    def __init__(
        self,
        model: LightweightModel,
        train_dataset: Dataset,
        val_dataset: Dataset,
        teacher: Optional[nn.Module] = None,
        distillation: Optional[DistillationConfig] = None,
        num_epochs: int = NUM_EPOCHS,
        batch_size: int = BATCH_SIZE,
        learning_rate: float = LEARNING_RATE,
        weight_decay: float = WEIGHT_DECAY,
        num_workers: int = NUM_WORKERS,
        metrics_log_path: Path = METRICS_LOG,
        confusion_matrix_path: Optional[Path] = None,
        checkpoint_path: Path = LIGHTWEIGHT_CHECKPOINT_PATH,
        save_optimizer_state: bool = False,
        min_per_class_f1: float = MIN_PER_CLASS_F1,
    ) -> None:
        if (teacher is None) ^ (distillation is None):
            raise ValueError(
                "teacher and distillation must be provided together "
                "(both for KD mode, neither for plain baseline mode)."
            )

        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.teacher = teacher
        self.distillation = distillation

        self.num_epochs = int(num_epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.num_workers = int(num_workers)
        self.metrics_log_path = Path(metrics_log_path)
        self.confusion_matrix_path = Path(
            confusion_matrix_path
            if confusion_matrix_path is not None
            else RESULTS_DIR / "confusion_matrix_lightweight.json"
        )
        self.checkpoint_path = Path(checkpoint_path)
        self.save_optimizer_state = bool(save_optimizer_state)
        self.min_per_class_f1 = float(min_per_class_f1)

        self.metrics_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.confusion_matrix_path.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        self.device: torch.device = get_device()
        self.model.to(self.device)

        # Teacher: locked into eval mode + no grads. Done here exactly
        # once; ``_compute_loss`` then re-asserts via
        # :func:`teacher_forward`.
        if self.teacher is not None:
            self.teacher.to(self.device)
            self.teacher.eval()
            for p in self.teacher.parameters():
                p.requires_grad_(False)

        # Class-weighted CE: mirrors v1.0.0 trainer pattern. Falls back
        # to uniform weights if the dataset does not expose
        # ``class_weights`` (e.g. a custom test dataset).
        class_weights_attr = getattr(train_dataset, "class_weights", None)
        if class_weights_attr is None:
            class_weights = None
            logger.warning(
                "Train dataset does not expose .class_weights; using "
                "unweighted cross-entropy."
            )
        else:
            class_weights = class_weights_attr.to(self.device)
            logger.info(
                "CrossEntropyLoss using class weights %s for class counts %s",
                class_weights.tolist(),
                getattr(train_dataset, "class_counts", "unknown"),
            )
        self._class_weights: Optional[torch.Tensor] = class_weights
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)

        # Optimizer over the student's trainable parameters. For
        # MobileNet, all are trainable by default.
        trainable_params = [
            p for p in self.model.parameters() if p.requires_grad
        ]
        if not trainable_params:
            raise RuntimeError(
                "LightweightModel exposes zero trainable parameters; "
                "AdamW would no-op."
            )
        self.optimizer = AdamW(
            trainable_params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        # Deterministic shuffle (matches v1.0.0 trainer pattern).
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

        self._gradient_check_done: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self) -> None:
        """Run the full training loop and persist artifacts.

        Side effects mirror v1.0.0 :class:`Trainer.fit`:

        * Per-epoch metrics CSV at :attr:`metrics_log_path`.
        * Final confusion matrix JSON at :attr:`confusion_matrix_path`.
        * Self-describing checkpoint at :attr:`checkpoint_path`.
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

        if last_f1_per_class is not None:
            self._assert_no_class_collapse(
                f1_per_class=last_f1_per_class,
                predictions_multiclass=last_predictions_multiclass,
            )

        if self._actual_train_steps != self._planned_train_steps:
            logger.warning(
                "Cosine scheduler step mismatch: planned T_max=%d, "
                "actual steps=%d.",
                self._planned_train_steps,
                self._actual_train_steps,
            )

        self._save_checkpoint()

    # ------------------------------------------------------------------
    # Epoch loops
    # ------------------------------------------------------------------

    def _train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        # Defensive: keep the teacher in eval even if a caller
        # intervened between epochs.
        if self.teacher is not None:
            self.teacher.eval()

        loss_sum = 0.0
        sample_count = 0

        progress = tqdm(
            self.train_loader,
            desc=f"train {epoch}/{self.num_epochs}",
            leave=False,
        )
        for batch in progress:
            pixel_values = batch["pixel_values"].to(
                self.device, non_blocking=True
            )
            labels = batch["label"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            student_logits = self.model(pixel_values)
            loss = self._compute_loss(
                student_logits=student_logits,
                pixel_values=pixel_values,
                labels=labels,
            )
            loss.backward()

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
                "Training epoch processed zero samples."
            )
        return loss_sum / sample_count

    @torch.no_grad()
    def _validate(
        self, epoch: int
    ) -> "tuple[float, float, float, list[float], np.ndarray]":
        """Validation pass identical in shape to v1.0.0 trainer.

        Validation loss is plain CE (not KD): the metric of interest at
        eval time is how well the student classifies on its own, not
        how closely it tracks the teacher.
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
            pixel_values = batch["pixel_values"].to(
                self.device, non_blocking=True
            )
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
                "Validation pass processed zero samples."
            )

        ordered_labels = sorted(LABEL_MAP.keys())
        val_loss = loss_sum / sample_count
        accuracy = float(accuracy_score(all_labels, all_preds))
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
    # Loss
    # ------------------------------------------------------------------

    def _compute_loss(
        self,
        student_logits: torch.Tensor,
        pixel_values: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Dispatch CE-only or KD loss depending on whether a teacher is set."""
        if self.teacher is None or self.distillation is None:
            return self.criterion(student_logits, labels)

        # KD branch. ``teacher_forward`` re-asserts eval mode and runs
        # under no_grad; the teacher tensor is then detached again
        # inside ``distillation_loss`` for defense in depth.
        teacher_logits = teacher_forward(self.teacher, pixel_values)
        return distillation_loss(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            labels=labels,
            cfg=self.distillation,
            class_weights=self._class_weights,
        )

    # ------------------------------------------------------------------
    # Sanity checks
    # ------------------------------------------------------------------

    def _assert_gradients_flowing(self) -> None:
        """Ensure at least one student parameter has a non-zero gradient.

        Generic version of v1.0.0's split lora-vs-head check: the
        student is a single-graph network, so a single non-zero
        gradient anywhere in ``self.model`` proves the loss reaches
        the model. Catches the "logits detached by mistake" failure
        mode that would otherwise produce a silently flat training
        curve.
        """
        for _, param in self.model.named_parameters():
            if not param.requires_grad or param.grad is None:
                continue
            if not torch.is_floating_point(param.grad):
                continue
            if param.grad.abs().sum().item() > 0:
                return
        raise RuntimeError(
            "Gradient-flow sanity check failed: no student parameter "
            "received a non-zero gradient on the first step. The loss "
            "is not reaching the student model."
        )

    def _assert_no_class_collapse(
        self,
        f1_per_class: list,
        predictions_multiclass: bool,
    ) -> None:
        if not predictions_multiclass:
            raise RuntimeError(
                "Minority-class collapse: final val predictions "
                "contain only one class. Student is effectively "
                "single-class."
            )
        below = [
            (LABEL_MAP[i], f1)
            for i, f1 in enumerate(f1_per_class)
            if f1 < self.min_per_class_f1
        ]
        if below:
            raise RuntimeError(
                "Minority-class collapse: final val F1 below threshold "
                f"{self.min_per_class_f1:.2f} for class(es): {below}."
            )
        logger.info(
            "Class-collapse check passed: per-class F1 = %s",
            [round(x, 4) for x in f1_per_class],
        )

    # ------------------------------------------------------------------
    # Persistence (output schema mirrors v1.0.0 trainer)
    # ------------------------------------------------------------------

    def _init_metrics_log(self) -> None:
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
        """Persist a v1.1.0 student checkpoint.

        Envelope intentionally mirrors v1.0.0's outer keys
        (``label_map``, ``config_snapshot``, ``model_config``) so
        downstream tooling can treat both checkpoint families
        uniformly. The student state lives under
        ``student_state_dict`` -- a NEW key that
        :class:`~garment_classifier.api.GarmentInference` will reject
        via its ``REQUIRED_KEYS`` contract, preventing accidental
        cross-loading. Only :class:`LightweightInference` accepts this
        envelope.
        """
        config_snapshot: Dict[str, Any] = {
            "num_epochs": self.num_epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "train_class_counts": getattr(
                self.train_dataset, "class_counts", None
            ),
            "val_class_counts": getattr(
                self.val_dataset, "class_counts", None
            ),
            "planned_train_steps": self._planned_train_steps,
            "actual_train_steps": self._actual_train_steps,
            "distillation": (
                {
                    "temperature": self.distillation.temperature,
                    "alpha": self.distillation.alpha,
                }
                if self.distillation is not None
                else None
            ),
        }
        checkpoint: Dict[str, Any] = {
            "student_state_dict": self.model.state_dict(),
            "label_map": dict(LABEL_MAP),
            "config_snapshot": config_snapshot,
            "model_config": self.model.get_model_config(),
        }
        if self.save_optimizer_state:
            checkpoint["optimizer_state_dict"] = self.optimizer.state_dict()

        torch.save(checkpoint, self.checkpoint_path)
        logger.info("Saved checkpoint to %s", self.checkpoint_path)
