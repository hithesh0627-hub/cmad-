"""PointNet++ Teacher forward-pass and parameter validation tests."""

import pytest
import torch
from pathlib import Path

from cmad.models.pointnet2.teacher import PointNet2AffordanceTeacher
from cmad.utils.device import get_device


def test_pointnet2_parameter_count():
    model = PointNet2AffordanceTeacher(in_channels=3, num_classes=18, feature_dim=128)
    param_count = model.count_parameters()
    print(f"PointNet++ Parameter Count: {param_count:,}")
    # PointNet++ segmentation standard size is ~1.4M params
    assert 1_000_000 < param_count < 2_500_000


def test_pointnet2_forward_pass_cpu():
    model = PointNet2AffordanceTeacher(in_channels=3, num_classes=18, feature_dim=128)
    model.eval()

    B, N = 2, 512
    xyz = torch.randn(B, N, 3, dtype=torch.float32)

    with torch.no_grad():
        out = model(xyz)

    assert "pred_logits" in out
    assert "pred_heatmaps" in out
    assert "point_features" in out
    assert "global_feature" in out

    assert out["pred_logits"].shape == (B, N, 18)
    assert out["pred_heatmaps"].shape == (B, N, 18)
    assert out["point_features"].shape == (B, N, 128)
    assert out["global_feature"].shape == (B, 1024)

    # Check bounds of predicted heatmaps
    assert (out["pred_heatmaps"] >= 0.0).all() and (out["pred_heatmaps"] <= 1.0).all()
    # Check no NaNs or Infs
    assert not torch.isnan(out["pred_heatmaps"]).any()
    assert not torch.isinf(out["pred_heatmaps"]).any()


def test_pointnet2_forward_pass_mps():
    if not (torch.backends.mps.is_available() and torch.backends.mps.is_built()):
        pytest.skip("MPS not available on this device")

    device = torch.device("mps")
    model = PointNet2AffordanceTeacher(in_channels=3, num_classes=18, feature_dim=128).to(device)
    model.eval()

    B, N = 2, 512
    xyz = torch.randn(B, N, 3, device=device)

    with torch.no_grad():
        out = model(xyz)

    assert out["pred_heatmaps"].device.type == "mps"
    assert out["pred_heatmaps"].shape == (B, N, 18)
    assert not torch.isnan(out["pred_heatmaps"]).any()


def test_pointnet2_save_and_load_checkpoint(tmp_path: Path):
    model = PointNet2AffordanceTeacher(in_channels=3, num_classes=18, feature_dim=128)
    ckpt_path = tmp_path / "teacher_test.pt"

    torch.save({"model_state_dict": model.state_dict(), "feature_dim": 128}, ckpt_path)

    new_model = PointNet2AffordanceTeacher(in_channels=3, num_classes=18, feature_dim=128)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    new_model.load_state_dict(state["model_state_dict"])

    xyz = torch.randn(1, 256, 3)
    model.eval()
    new_model.eval()
    with torch.no_grad():
        out1 = model(xyz)
        out2 = new_model(xyz)

    assert torch.allclose(out1["pred_heatmaps"], out2["pred_heatmaps"], atol=1e-5)


def test_invalid_input_shape():
    model = PointNet2AffordanceTeacher()
    with pytest.raises(ValueError):
        # 2D instead of 3D
        model(torch.randn(10, 3))

