"""Unit tests for :mod:`garment_classifier.distillation`.

These tests are pure-tensor tests (no model construction, no file
I/O) so they run anywhere -- CI without weights, developer laptop,
GPU box -- in milliseconds.

Coverage:

* :class:`DistillationConfig` validation (temperature > 0, alpha in
  [0, 1], type checks).
* :func:`distillation_loss` shape and dtype validation.
* :func:`distillation_loss` numerical correctness against a
  hand-computed reference value.
* :func:`teacher_forward` enforces eval mode.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from garment_classifier.distillation import (
    DistillationConfig,
    distillation_loss,
    teacher_forward,
)


# ---------------------------------------------------------------------------
# DistillationConfig validation
# ---------------------------------------------------------------------------


def test_distillation_config_defaults_are_valid() -> None:
    cfg = DistillationConfig()
    assert cfg.temperature > 0
    assert 0.0 <= cfg.alpha <= 1.0


@pytest.mark.parametrize("temperature", [0.0, -1.0, -0.001])
def test_distillation_config_rejects_nonpositive_temperature(
    temperature: float,
) -> None:
    with pytest.raises(ValueError, match="temperature"):
        DistillationConfig(temperature=temperature)


@pytest.mark.parametrize("alpha", [-0.001, 1.001, 2.0, -5.0])
def test_distillation_config_rejects_alpha_out_of_range(
    alpha: float,
) -> None:
    with pytest.raises(ValueError, match="alpha"):
        DistillationConfig(temperature=1.0, alpha=alpha)


def test_distillation_config_is_frozen() -> None:
    cfg = DistillationConfig()
    with pytest.raises(Exception):
        # Frozen dataclass: any attribute set should raise FrozenInstanceError.
        cfg.temperature = 8.0  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Loss: shape / dtype validation
# ---------------------------------------------------------------------------


def test_distillation_loss_rejects_shape_mismatch() -> None:
    student = torch.randn(4, 2)
    teacher = torch.randn(4, 3)  # wrong num_classes
    labels = torch.zeros(4, dtype=torch.long)
    with pytest.raises(ValueError, match="shape"):
        distillation_loss(student, teacher, labels, DistillationConfig())


def test_distillation_loss_rejects_non_2d_logits() -> None:
    student = torch.randn(4)  # 1-D
    teacher = torch.randn(4)
    labels = torch.zeros(4, dtype=torch.long)
    with pytest.raises(ValueError, match="2-D"):
        distillation_loss(student, teacher, labels, DistillationConfig())


def test_distillation_loss_rejects_non_long_labels() -> None:
    student = torch.randn(4, 2)
    teacher = torch.randn(4, 2)
    labels = torch.zeros(4, dtype=torch.float32)
    with pytest.raises(ValueError, match="torch.long"):
        distillation_loss(student, teacher, labels, DistillationConfig())


def test_distillation_loss_rejects_label_batch_mismatch() -> None:
    student = torch.randn(4, 2)
    teacher = torch.randn(4, 2)
    labels = torch.zeros(3, dtype=torch.long)
    with pytest.raises(ValueError, match="batch"):
        distillation_loss(student, teacher, labels, DistillationConfig())


# ---------------------------------------------------------------------------
# Loss: numerical correctness against hand-computed reference
# ---------------------------------------------------------------------------


def test_distillation_loss_matches_hand_computed_reference() -> None:
    """Verify the closed-form CE+KL value at T=2, alpha=0.5.

    Setup: 2 samples, 2 classes, simple integer logits so the
    softmax / log-softmax values are tractable. We compute the
    expected loss two ways: directly via PyTorch's primitives
    (CE + KL_div with the same args our function uses), and via
    our function. The two must agree to within 1e-6.

    This is not testing PyTorch -- it is testing that our function
    composes the CE and KL terms with the correct alpha, T, and
    T^2 factors.
    """
    student = torch.tensor([[2.0, 0.0], [0.0, 1.0]])
    teacher = torch.tensor([[1.0, 0.5], [0.5, 1.0]])
    labels = torch.tensor([0, 1], dtype=torch.long)
    cfg = DistillationConfig(temperature=2.0, alpha=0.5)

    expected_ce = torch.nn.functional.cross_entropy(student, labels).item()
    expected_kl = torch.nn.functional.kl_div(
        torch.nn.functional.log_softmax(student / 2.0, dim=-1),
        torch.nn.functional.softmax(teacher / 2.0, dim=-1),
        reduction="batchmean",
        log_target=False,
    ).item()
    expected = 0.5 * expected_ce + 0.5 * (2.0 * 2.0) * expected_kl

    actual = distillation_loss(student, teacher, labels, cfg).item()
    assert math.isclose(actual, expected, rel_tol=0, abs_tol=1e-6)


def test_distillation_loss_alpha_one_is_pure_ce() -> None:
    """alpha=1 collapses the loss to plain weighted-CE (no teacher term)."""
    student = torch.tensor([[2.0, 0.0], [0.0, 1.0]])
    teacher = torch.tensor([[100.0, -100.0], [-100.0, 100.0]])  # noisy teacher
    labels = torch.tensor([0, 1], dtype=torch.long)
    cfg = DistillationConfig(temperature=4.0, alpha=1.0)
    actual = distillation_loss(student, teacher, labels, cfg).item()
    expected = torch.nn.functional.cross_entropy(student, labels).item()
    assert math.isclose(actual, expected, rel_tol=0, abs_tol=1e-6)


def test_distillation_loss_alpha_zero_is_pure_kl_scaled() -> None:
    """alpha=0 collapses the loss to T^2 * KL only."""
    student = torch.tensor([[2.0, 0.0], [0.0, 1.0]])
    teacher = torch.tensor([[1.0, 0.5], [0.5, 1.0]])
    labels = torch.tensor([0, 1], dtype=torch.long)
    t = 3.0
    cfg = DistillationConfig(temperature=t, alpha=0.0)
    actual = distillation_loss(student, teacher, labels, cfg).item()
    kl = torch.nn.functional.kl_div(
        torch.nn.functional.log_softmax(student / t, dim=-1),
        torch.nn.functional.softmax(teacher / t, dim=-1),
        reduction="batchmean",
        log_target=False,
    ).item()
    assert math.isclose(actual, (t * t) * kl, rel_tol=0, abs_tol=1e-6)


def test_distillation_loss_propagates_student_gradients() -> None:
    """Loss must remain differentiable wrt the student logits."""
    student = torch.randn(4, 2, requires_grad=True)
    teacher = torch.randn(4, 2)
    labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    loss = distillation_loss(student, teacher, labels, DistillationConfig())
    loss.backward()
    assert student.grad is not None
    assert torch.all(torch.isfinite(student.grad))


def test_distillation_loss_does_not_propagate_teacher_gradients() -> None:
    """Teacher logits must NEVER receive gradients, even if requires_grad."""
    student = torch.randn(4, 2, requires_grad=True)
    teacher = torch.randn(4, 2, requires_grad=True)
    labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    loss = distillation_loss(student, teacher, labels, DistillationConfig())
    loss.backward()
    assert teacher.grad is None


# ---------------------------------------------------------------------------
# teacher_forward: eval-mode enforcement
# ---------------------------------------------------------------------------


class _ConstantTeacher(nn.Module):
    """Trivial teacher returning a fixed (B, 2) logit tensor."""

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return torch.zeros(pixel_values.shape[0], 2)


def test_teacher_forward_runs_in_eval_mode() -> None:
    teacher = _ConstantTeacher().eval()
    out = teacher_forward(teacher, torch.zeros(2, 3, 4, 4))
    assert out.shape == (2, 2)


def test_teacher_forward_rejects_train_mode() -> None:
    teacher = _ConstantTeacher().train()
    with pytest.raises(RuntimeError, match="eval"):
        teacher_forward(teacher, torch.zeros(2, 3, 4, 4))


def test_teacher_forward_returns_detached_tensor() -> None:
    """Output of teacher_forward should not have a grad_fn."""
    teacher = _ConstantTeacher().eval()
    out = teacher_forward(teacher, torch.zeros(2, 3, 4, 4))
    assert not out.requires_grad
