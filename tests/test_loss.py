"""Tests for AffordanceLoss and compute_metrics."""

import torch
import pytest
from cmad.models.loss import AffordanceLoss, compute_metrics
from cmad.common.constants import AFFORDANCE_CLASSES


def test_affordance_loss_mse():
    criterion = AffordanceLoss(loss_type="mse")
    preds = torch.full((2, 512, 18), 0.5, requires_grad=True)
    targets = torch.zeros(2, 512, 18)

    loss, class_losses = criterion(preds, targets)
    assert torch.isclose(loss, torch.tensor(0.25))
    assert len(class_losses) == 18
    assert all(aff in class_losses for aff in AFFORDANCE_CLASSES)
    assert pytest.approx(class_losses["grasp"], 1e-4) == 0.25

    # Check backpropagation
    loss.backward()
    assert preds.grad is not None
    assert not torch.isnan(preds.grad).any()


def test_affordance_loss_smooth_l1():
    criterion = AffordanceLoss(loss_type="smooth_l1")
    preds = torch.ones(2, 100, 18) * 0.5
    targets = torch.zeros(2, 100, 18)
    loss, class_losses = criterion(preds, targets)
    # For diff = 0.5 < 1.0, smooth L1 is 0.5 * (0.5)^2 = 0.125
    assert torch.isclose(loss, torch.tensor(0.125))


def test_compute_metrics():
    preds = torch.tensor([[[0.8, 0.2], [0.5, 0.5]]])
    targets = torch.tensor([[[1.0, 0.0], [0.5, 0.5]]])
    metrics = compute_metrics(preds, targets)
    assert "mse" in metrics
    assert "mae" in metrics
    assert "rmse" in metrics
    assert metrics["mae"] > 0
