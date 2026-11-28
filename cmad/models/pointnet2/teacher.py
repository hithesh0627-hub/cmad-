"""PointNet++ SSG (Single Scale Grouping) 3D Affordance Teacher Network.

Architecture:
- Hierarchical Encoder (Set Abstraction):
    SA1: N=2048 -> 512 centroids, radius=0.2, MLP=[64, 64, 128]
    SA2: 512 -> 128 centroids, radius=0.4, MLP=[128, 128, 256]
    SA3: 128 -> Global (1 centroid), MLP=[256, 512, 1024]
- Hierarchical Decoder (Feature Propagation):
    FP3: 1 -> 128 centroids, MLP=[256, 256]
    FP2: 128 -> 512 centroids, MLP=[256, 128]
    FP1: 512 -> 2048 points, MLP=[128, 128, 128]
- Head:
    Pointwise Classifier: Conv1d(128, 128) -> Dropout(0.5) -> Conv1d(128, 18) -> Sigmoid()

Extracts dense per-point spatial representations (128-dim) and predicts 18 continuous affordance heatmaps.
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from cmad.models.pointnet2.layers import PointNetFeaturePropagation, PointNetSetAbstraction


class PointNet2AffordanceTeacher(nn.Module):
    """3D Geometric Teacher model based on PointNet++ SSG for dense affordance prediction and spatial feature extraction."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 18,
        feature_dim: int = 128,
        dropout: float = 0.5,
    ):
        """
        Args:
            in_channels: Point feature input dimension (3 for xyz only, or 3 + C)
            num_classes: Number of affordance classes (default: 18)
            feature_dim: Bottleneck per-point spatial feature dimension for distillation
            dropout: Dropout probability in prediction head
        """
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.feature_dim = feature_dim

        # Encoder: Hierarchical Set Abstraction Layers
        extra_dim = in_channels - 3
        self.sa1 = PointNetSetAbstraction(
            npoint=512, radius=0.2, nsample=32, in_channel=extra_dim + 3, mlp=[64, 64, 128]
        )
        self.sa2 = PointNetSetAbstraction(
            npoint=128, radius=0.4, nsample=64, in_channel=128 + 3, mlp=[128, 128, 256]
        )
        self.sa3 = PointNetSetAbstraction(
            npoint=None, radius=None, nsample=None, in_channel=256 + 3, mlp=[256, 512, 1024], group_all=True
        )

        # Decoder: Hierarchical Feature Propagation Layers
        self.fp3 = PointNetFeaturePropagation(in_channel=1024 + 256, mlp=[256, 256])
        self.fp2 = PointNetFeaturePropagation(in_channel=256 + 128, mlp=[256, 128])
        self.fp1 = PointNetFeaturePropagation(in_channel=128 + extra_dim, mlp=[128, 128, feature_dim])

        # Prediction Head
        self.conv1 = nn.Conv1d(feature_dim, feature_dim, 1)
        self.bn1 = nn.BatchNorm1d(feature_dim)
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(feature_dim, num_classes, 1)

    def forward(
        self,
        xyz: torch.Tensor,
        features: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            xyz: (B, N, 3) 3D point cloud coordinates (normalized in [-1, 1])
            features: Optional (B, N, C) point features (e.g. normals)
            
        Returns:
            Dictionary containing:
                'pred_logits': (B, N, num_classes) raw unnormalized logits
                'pred_heatmaps': (B, N, num_classes) predicted affordance probabilities in [0, 1]
                'point_features': (B, N, feature_dim) per-point dense spatial representations for distillation
                'global_feature': (B, 1024) global shape latent vector
        """
        if xyz.ndim != 3 or xyz.shape[-1] != 3:
            raise ValueError(f"Input xyz must have shape (B, N, 3), got {xyz.shape}")

        B, N, _ = xyz.shape

        # Set Abstraction forward pass
        l0_xyz = xyz
        l0_points = features

        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)  # l3_points: [B, 1, 1024]

        global_feature = l3_points.squeeze(1)  # [B, 1024]

        # Feature Propagation forward pass
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l0_points = self.fp1(l0_xyz, l1_xyz, l0_points, l1_points)  # [B, N, feature_dim]

        point_features = l0_points  # Dense per-point spatial features

        # Head classification
        x = point_features.permute(0, 2, 1)  # [B, feature_dim, N]
        x = self.drop1(F.relu(self.bn1(self.conv1(x))))
        logits = self.conv2(x).permute(0, 2, 1)  # [B, N, num_classes]

        heatmaps = torch.sigmoid(logits)

        return {
            "pred_logits": logits,
            "pred_heatmaps": heatmaps,
            "point_features": point_features,
            "global_feature": global_feature,
        }

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

