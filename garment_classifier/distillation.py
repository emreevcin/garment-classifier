"""Knowledge-distillation primitives (pure functions, no model imports).

This module is intentionally model-agnostic: it depends only on
``torch`` and exposes:

* :class:`DistillationConfig` -- a frozen dataclass that validates the
  hyperparameters on construction so a misconfigured run fails before
  any GPU work happens.
* :func:`distillation_loss` -- the standard Hinton (2015) loss
  combining cross-entropy on hard labels with KL divergence between
  softened teacher / student distributions:

  .. math::

      L = \\alpha \\cdot \\mathrm{CE}(s, y)
        + (1 - \\alpha) \\cdot T^2 \\cdot
          \\mathrm{KL}\\bigl( \\mathrm{softmax}(s/T)
                             \\,\\Vert\\,
                             \\mathrm{softmax}(t/T) \\bigr)

  The :math:`T^2` factor preserves the gradient magnitude relative to
  the unscaled logits, as in the original paper.
* :func:`teacher_forward` -- a small helper that asserts the teacher
  is in eval mode and runs its forward pass under ``torch.no_grad()``.
  Centralizing this makes accidentally training the teacher impossible.

Pure-function form is deliberate: the loss is unit-testable against
hand-computed reference values without instantiating any model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from garment_classifier.config import (
    DISTILLATION_ALPHA,
    DISTILLATION_TEMPERATURE,
)


@dataclass(frozen=True)
class DistillationConfig:
    """Validated hyperparameters for knowledge distillation.

    Args:
        temperature: Softmax temperature ``T`` applied to both teacher
            and student logits before the KL term. Must be strictly
            positive. Defaults to
            :data:`~garment_classifier.config.DISTILLATION_TEMPERATURE`.
        alpha: Weight on the hard-label CE term in ``[0, 1]``. The KL
            term is weighted by ``1 - alpha``. Defaults to
            :data:`~garment_classifier.config.DISTILLATION_ALPHA`.

    Raises:
        ValueError: If ``temperature <= 0`` or ``alpha`` is outside
            ``[0, 1]``. Validation runs in ``__post_init__`` so a
            misconfigured run aborts immediately, not after model
            construction.
    """

    temperature: float = DISTILLATION_TEMPERATURE
    alpha: float = DISTILLATION_ALPHA

    def __post_init__(self) -> None:
        if not isinstance(self.temperature, (int, float)):
            raise ValueError(
                "DistillationConfig.temperature must be numeric, got "
                f"{type(self.temperature).__name__}."
            )
        if self.temperature <= 0:
            raise ValueError(
                "DistillationConfig.temperature must be > 0; got "
                f"{self.temperature}."
            )
        if not isinstance(self.alpha, (int, float)):
            raise ValueError(
                "DistillationConfig.alpha must be numeric, got "
                f"{type(self.alpha).__name__}."
            )
        if not (0.0 <= float(self.alpha) <= 1.0):
            raise ValueError(
                "DistillationConfig.alpha must be in [0, 1]; got "
                f"{self.alpha}."
            )


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    cfg: DistillationConfig,
    class_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute the combined CE + KL distillation loss.

    Args:
        student_logits: Shape ``(B, C)``. Raw (unsoftmaxed) student
            outputs. Gradients propagate through this tensor.
        teacher_logits: Shape ``(B, C)``. Raw teacher outputs. The
            caller is responsible for detaching them; this function
            additionally calls ``.detach()`` defensively to ensure no
            graph leaks into the teacher even if the caller forgot.
        labels: Shape ``(B,)``, ``dtype=long``. Ground-truth class
            indices.
        cfg: Validated :class:`DistillationConfig`.
        class_weights: Optional shape ``(C,)`` tensor of per-class
            weights for the CE term, matching the v1.0.0 trainer's
            class-weighted CE pattern. The KL term is intentionally
            unweighted -- weighting a symmetric divergence per-sample
            would distort its meaning.

    Returns:
        torch.Tensor: A scalar loss with gradients connected to
        ``student_logits``.

    Raises:
        ValueError: If shapes disagree or ``labels`` is the wrong
            dtype. Validating shapes here catches the
            ``(B, C)``-vs-``(B,)`` mismatch that would otherwise
            surface as an obscure broadcasting error in CE/KL.
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            "student_logits and teacher_logits must have the same "
            f"shape; got {tuple(student_logits.shape)} vs "
            f"{tuple(teacher_logits.shape)}."
        )
    if student_logits.ndim != 2:
        raise ValueError(
            "student_logits must be 2-D (batch, num_classes); got "
            f"shape {tuple(student_logits.shape)}."
        )
    if labels.ndim != 1 or labels.shape[0] != student_logits.shape[0]:
        raise ValueError(
            "labels must be 1-D with length = batch; got shape "
            f"{tuple(labels.shape)} vs batch={student_logits.shape[0]}."
        )
    if labels.dtype != torch.long:
        raise ValueError(
            f"labels must be torch.long; got {labels.dtype}."
        )

    # Defensive detach: the teacher must never receive gradients,
    # regardless of whether the caller wrapped its forward in
    # torch.no_grad(). Cheap idempotent op.
    teacher_logits = teacher_logits.detach()

    ce = F.cross_entropy(student_logits, labels, weight=class_weights)

    t = float(cfg.temperature)
    # ``log_target=False`` (default): the second arg is a probability
    # tensor, not a log-prob tensor -- matches our F.softmax(...) call.
    kl = F.kl_div(
        F.log_softmax(student_logits / t, dim=-1),
        F.softmax(teacher_logits / t, dim=-1),
        reduction="batchmean",
        log_target=False,
    )

    # T^2 scaling per Hinton 2015 -- preserves the gradient magnitude
    # of the soft-target term relative to the unscaled-logit case.
    return cfg.alpha * ce + (1.0 - cfg.alpha) * (t * t) * kl


@torch.no_grad()
def teacher_forward(
    teacher: nn.Module, pixel_values: torch.Tensor
) -> torch.Tensor:
    """Run a teacher forward pass safely under ``no_grad`` + eval-mode check.

    Args:
        teacher: The frozen teacher module. Must be in ``eval()`` mode;
            this is asserted so a stray ``teacher.train()`` call cannot
            silently corrupt distillation by enabling dropout / BN
            updates inside the teacher.
        pixel_values: Shape ``(B, 3, H, W)``. Same tensor that the
            student receives -- preprocessing identity is the single
            most important invariant of distillation.

    Returns:
        torch.Tensor: Raw teacher logits with no graph attached.

    Raises:
        RuntimeError: If ``teacher.training`` is ``True``.
    """
    if teacher.training:
        raise RuntimeError(
            "Teacher must be in eval() mode during distillation. "
            "Found teacher.training=True; refusing to compute teacher "
            "logits because dropout / BN running stats would mutate."
        )
    return teacher(pixel_values)
