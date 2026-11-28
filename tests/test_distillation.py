"""Tests for Phase 7: Distillation loss module."""

import pytest
import torch


def make_tensors(B=2, N=2048, device="cpu"):
    student_heatmaps = torch.rand(B, N, 18, device=device, requires_grad=True)
    gt_affordances   = torch.rand(B, N, 18, device=device)
    student_spatial  = torch.rand(B, N, 128, device=device, requires_grad=True)
    teacher_spatial  = torch.rand(B, N, 128, device=device)
    student_global   = torch.rand(B, 1024, device=device, requires_grad=True)
    teacher_global   = torch.rand(B, 1024, device=device)
    return student_heatmaps, gt_affordances, student_spatial, teacher_spatial, student_global, teacher_global


def test_distillation_loss_forward():
    """DistillationLoss returns scalar loss and correct component keys."""
    from cmad.models.distillation import DistillationLoss

    crit = DistillationLoss(lambda_affordance=1.0, lambda_spatial=0.5, lambda_global=0.5)
    t = make_tensors()
    total, comps = crit(*t)

    assert total.ndim == 0, "Loss must be scalar"
    assert total.item() > 0
    assert "loss_total" in comps
    assert "loss_affordance" in comps
    assert "loss_spatial" in comps
    assert "loss_global" in comps


def test_distillation_loss_backward():
    """Loss must be differentiable w.r.t. student outputs."""
    from cmad.models.distillation import DistillationLoss

    crit = DistillationLoss()
    t = make_tensors()
    total, _ = crit(*t)
    total.backward()

    assert t[0].grad is not None, "No grad for student_heatmaps"
    assert t[2].grad is not None, "No grad for student_spatial"
    assert t[4].grad is not None, "No grad for student_global"


def test_distillation_loss_zero_when_equal():
    """When student == teacher and student == gt, loss must be near zero."""
    from cmad.models.distillation import DistillationLoss

    crit = DistillationLoss()
    B, N = 2, 128

    # Identical tensors
    perfect = torch.full((B, N, 18), 0.5)
    sp_perf = torch.full((B, N, 128), 1.0)
    gp_perf = torch.full((B, 1024), 1.0)

    total, comps = crit(
        perfect, perfect,
        sp_perf, sp_perf,
        gp_perf, gp_perf,
    )
    assert comps["loss_affordance"] < 1e-6
    # Spatial / global losses are on normalized vectors, so MSE between normalized identical = 0
    assert comps["loss_spatial"] < 1e-5
    assert comps["loss_global"] < 1e-5


def test_distillation_loss_lambda_weights():
    """Component weights should scale correctly."""
    from cmad.models.distillation import DistillationLoss

    t1 = make_tensors()
    t2 = make_tensors()

    crit1 = DistillationLoss(lambda_affordance=1.0, lambda_spatial=0.0, lambda_global=0.0)
    crit2 = DistillationLoss(lambda_affordance=0.0, lambda_spatial=1.0, lambda_global=0.0)

    total1, comps1 = crit1(*t1)
    total2, comps2 = crit2(*t1)

    # With lambda_spatial=0 / lambda_global=0, total == affordance component
    assert abs(total1.item() - comps1["loss_affordance"]) < 1e-5
    # With lambda_affordance=0, total == spatial component
    assert abs(total2.item() - comps2["loss_spatial"]) < 1e-5


def test_per_class_mse():
    """per_class_mse must return 18 affordance class keys."""
    from cmad.models.distillation import DistillationLoss
    from cmad.common.constants import AFFORDANCE_CLASSES

    crit = DistillationLoss()
    student_hm = torch.rand(2, 128, 18)
    gt_hm      = torch.rand(2, 128, 18)

    pc = crit.per_class_mse(student_hm, gt_hm)
    assert set(pc.keys()) == set(AFFORDANCE_CLASSES)
    for k, v in pc.items():
        assert v >= 0.0, f"Negative MSE for {k}"


def test_no_nan_in_loss():
    """Loss must not produce NaN on typical random inputs."""
    from cmad.models.distillation import DistillationLoss

    crit = DistillationLoss()
    t = make_tensors()
    total, comps = crit(*t)

    assert not torch.isnan(total), "NaN in total distillation loss"
    for k, v in comps.items():
        assert not (v != v), f"NaN in component {k}"

