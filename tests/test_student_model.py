"""Tests for Phase 6: Lightweight student model."""

import pytest
import torch


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def make_student(**kwargs):
    from cmad.models.student import CMADStudent
    defaults = dict(
        num_affordances=18,
        num_semantic_classes=23,
        image_size=224,
        base_channels=32,
        query_dim=128,
        global_dim=1024,
    )
    defaults.update(kwargs)
    return CMADStudent(**defaults)


def make_batch(B=2, N=2048, H=224, W=224, device="cpu"):
    depth_map    = torch.rand(B, 1, H, W, device=device)
    pixel_coords = torch.rand(B, N, 2, device=device) * (H - 1)
    semantic_cls = torch.randint(0, 23, (B,), device=device)
    return depth_map, pixel_coords, semantic_cls


# ──────────────────────────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_student_forward_output_shapes():
    """Student forward pass must return correctly shaped tensors."""
    student = make_student()
    student.eval()

    B, N = 2, 2048
    depth, pxc, sem = make_batch(B=B, N=N)

    with torch.no_grad():
        out = student(depth, pxc, sem)

    assert out["pred_heatmaps"].shape == (B, N, 18), f"pred_heatmaps shape wrong: {out['pred_heatmaps'].shape}"
    assert out["pred_global"].shape   == (B, 1024),  f"pred_global shape wrong: {out['pred_global'].shape}"
    assert out["spatial_feat"].shape  == (B, N, 128), f"spatial_feat shape wrong: {out['spatial_feat'].shape}"
    assert out["aff_maps"].shape      == (B, 18, 224, 224), f"aff_maps shape wrong: {out['aff_maps'].shape}"


def test_student_heatmaps_in_01():
    """Predicted heatmaps must be in [0, 1] (sigmoid output)."""
    student = make_student()
    student.eval()

    B, N = 2, 2048
    depth, pxc, sem = make_batch(B=B, N=N)

    with torch.no_grad():
        out = student(depth, pxc, sem)

    hm = out["pred_heatmaps"]
    assert hm.min() >= 0.0 - 1e-6, f"Heatmap min {hm.min():.6f} < 0"
    assert hm.max() <= 1.0 + 1e-6, f"Heatmap max {hm.max():.6f} > 1"


def test_student_no_nan():
    """No NaN values in any output."""
    student = make_student()
    student.eval()

    B, N = 2, 2048
    depth, pxc, sem = make_batch(B=B, N=N)

    with torch.no_grad():
        out = student(depth, pxc, sem)

    for key, val in out.items():
        assert not torch.isnan(val).any(), f"NaN in student output '{key}'"
        assert not torch.isinf(val).any(), f"Inf in student output '{key}'"


def test_student_parameter_count():
    """Student must have fewer parameters than teacher (1,404,114)."""
    student = make_student()
    n_params = student.count_parameters()
    teacher_params = 1_404_114

    assert n_params > 0, "Student has no parameters."
    assert n_params < teacher_params, (
        f"Student ({n_params:,}) must have fewer params than teacher ({teacher_params:,})"
    )
    # Print for documentation
    print(f"\n  Student parameters: {n_params:,} ({n_params / teacher_params * 100:.1f}% of teacher)")


def test_student_no_semantic_class():
    """Forward pass with semantic_cls=None must succeed."""
    student = make_student()
    student.eval()

    B, N = 1, 2048
    depth, pxc, _ = make_batch(B=B, N=N)

    with torch.no_grad():
        out = student(depth, pxc, semantic_cls=None)

    assert out["pred_heatmaps"].shape == (B, N, 18)


def test_student_batch_size_1():
    """BatchNorm must work correctly with batch size 1 during eval."""
    student = make_student()
    student.eval()

    depth, pxc, sem = make_batch(B=1, N=2048)
    with torch.no_grad():
        out = student(depth, pxc, sem)

    assert out["pred_heatmaps"].shape == (1, 2048, 18)
    assert not torch.isnan(out["pred_heatmaps"]).any()


def test_depth_encoder_output_shapes():
    """DepthEncoder sub-module shape check."""
    from cmad.models.student import DepthEncoder

    enc = DepthEncoder(in_channels=1, base_channels=32, global_dim=1024)
    enc.eval()

    depth = torch.rand(2, 1, 224, 224)
    with torch.no_grad():
        spatial, global_f = enc(depth)

    assert spatial.shape == (2, 128, 56, 56), f"spatial shape: {spatial.shape}"  # stride-4
    assert global_f.shape == (2, 1024), f"global shape: {global_f.shape}"


def test_affordance_query_module():
    """AffordanceQueryModule output shape and value range."""
    from cmad.models.student import AffordanceQueryModule

    aqm = AffordanceQueryModule(num_affordances=18, query_dim=128, global_dim=1024)
    aqm.eval()

    global_feat = torch.rand(3, 1024)
    with torch.no_grad():
        out = aqm(global_feat)

    assert out.shape == (3, 18, 128), f"AffordanceQueryModule output shape: {out.shape}"
    assert not torch.isnan(out).any()

