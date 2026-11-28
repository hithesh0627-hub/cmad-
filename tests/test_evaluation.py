"""Tests for Phase 8: Evaluation metrics and utilities."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────────────────
# Unit tests for compute_metrics (extracted from evaluate.py logic)
# ──────────────────────────────────────────────────────────────────────────────

def compute_metrics_local(preds: torch.Tensor, targets: torch.Tensor) -> dict:
    """Local copy of evaluate.py compute_metrics for unit testing without file I/O."""
    from cmad.common.constants import AFFORDANCE_CLASSES

    mse  = F.mse_loss(preds, targets).item()
    mae  = torch.mean(torch.abs(preds - targets)).item()
    rmse = mse ** 0.5

    per_class: dict = {}
    for i, name in enumerate(AFFORDANCE_CLASSES):
        per_class[name] = F.mse_loss(preds[..., i], targets[..., i]).item()

    return {"mse": mse, "mae": mae, "rmse": rmse, "per_class_mse": per_class}


def test_metrics_perfect_prediction():
    """MSE, MAE, RMSE all zero when preds == targets."""
    B, N, C = 4, 128, 18
    t = torch.rand(B, N, C)
    m = compute_metrics_local(t, t)

    assert m["mse"]  < 1e-10
    assert m["mae"]  < 1e-10
    assert m["rmse"] < 1e-10


def test_metrics_worst_case():
    """MSE should be ~1.0 when preds=0, targets=1."""
    B, N, C = 2, 128, 18
    preds   = torch.zeros(B, N, C)
    targets = torch.ones(B, N, C)
    m = compute_metrics_local(preds, targets)

    assert abs(m["mse"] - 1.0) < 1e-5
    assert abs(m["mae"] - 1.0) < 1e-5
    assert abs(m["rmse"] - 1.0) < 1e-5


def test_metrics_rmse_is_sqrt_mse():
    """RMSE must equal sqrt(MSE) for any inputs."""
    B, N, C = 3, 64, 18
    preds   = torch.rand(B, N, C)
    targets = torch.rand(B, N, C)
    m = compute_metrics_local(preds, targets)

    assert abs(m["rmse"] - m["mse"] ** 0.5) < 1e-7


def test_metrics_per_class_count():
    """Per-class dict must have exactly 18 entries."""
    from cmad.common.constants import AFFORDANCE_CLASSES

    preds   = torch.rand(2, 128, 18)
    targets = torch.rand(2, 128, 18)
    m = compute_metrics_local(preds, targets)

    assert len(m["per_class_mse"]) == 18
    assert set(m["per_class_mse"].keys()) == set(AFFORDANCE_CLASSES)


def test_metrics_per_class_non_negative():
    """All per-class MSE values must be non-negative."""
    preds   = torch.rand(4, 256, 18)
    targets = torch.rand(4, 256, 18)
    m = compute_metrics_local(preds, targets)

    for name, val in m["per_class_mse"].items():
        assert val >= 0.0, f"Negative per-class MSE for {name}: {val}"


def test_metrics_mae_leq_rmse_bounded():
    """For bounded inputs in [0,1], MSE <= 1, MAE <= 1."""
    preds   = torch.rand(2, 512, 18).clamp(0, 1)
    targets = torch.rand(2, 512, 18).clamp(0, 1)
    m = compute_metrics_local(preds, targets)

    assert m["mse"] <= 1.0 + 1e-6
    assert m["mae"] <= 1.0 + 1e-6


def test_teacher_model_loads_for_eval():
    """Teacher model can be instantiated and passes forward in eval mode."""
    from cmad.models.pointnet2.teacher import PointNet2AffordanceTeacher

    teacher = PointNet2AffordanceTeacher(in_channels=3, num_classes=18, feature_dim=128, dropout=0.0)
    teacher.eval()

    pts = torch.rand(1, 2048, 3)
    with torch.no_grad():
        out = teacher(pts)

    hm = out["pred_heatmaps"]
    assert hm.shape == (1, 2048, 18)
    assert hm.min() >= 0.0 - 1e-6
    assert hm.max() <= 1.0 + 1e-6


def test_student_model_loads_for_eval():
    """Student model can be instantiated and passes forward in eval mode."""
    from cmad.models.student import CMADStudent

    student = CMADStudent(num_affordances=18, num_semantic_classes=23, image_size=224)
    student.eval()

    depth = torch.rand(1, 1, 224, 224)
    pxc   = torch.rand(1, 2048, 2) * 223
    sem   = torch.randint(0, 23, (1,))
    with torch.no_grad():
        out = student(depth, pxc, sem)

    assert out["pred_heatmaps"].shape == (1, 2048, 18)

