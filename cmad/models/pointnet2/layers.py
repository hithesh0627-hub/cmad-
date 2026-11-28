"""PointNet++ Set Abstraction and Feature Propagation Layers.

Implements:
- PointNetSetAbstraction: Single-scale grouping layer (FPS + Ball Query + Shared MLP + MaxPool)
- PointNetFeaturePropagation: Inverse distance weighted interpolation + Shared MLP
"""

from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from cmad.models.pointnet2.modules import (
    index_points,
    sample_and_group,
    sample_and_group_all,
    square_distance,
)


class PointNetSetAbstraction(nn.Module):
    """PointNet++ Set Abstraction (SA) Module for hierarchical spatial downsampling."""

    def __init__(
        self,
        npoint: Optional[int],
        radius: float,
        nsample: int,
        in_channel: int,
        mlp: List[int],
        group_all: bool = False,
    ):
        """
        Args:
            npoint: Number of centroids to sample (None if group_all=True)
            radius: Ball query search radius
            nsample: Number of points to sample per local neighborhood
            in_channel: Input feature dimension (+3 for relative xyz)
            mlp: List of output channel dimensions for shared MLP layers
            group_all: Whether to pool all points into a single global vector
        """
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.group_all = group_all
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()

        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            last_channel = out_channel

    def forward(
        self,
        xyz: torch.Tensor,
        points: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            xyz: (B, N, 3) coordinates
            points: (B, N, C) point features
            
        Returns:
            new_xyz: (B, npoint, 3) centroid coordinates
            new_points: (B, npoint, mlp[-1]) aggregated features
        """
        if self.group_all:
            new_xyz, new_points = sample_and_group_all(xyz, points)
        else:
            assert self.npoint is not None
            new_xyz, new_points = sample_and_group(self.npoint, self.radius, self.nsample, xyz, points)

        # new_points: [B, npoint, nsample, C + 3]
        new_points = new_points.permute(0, 3, 2, 1)  # [B, C+3, nsample, npoint]
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            new_points = F.relu(bn(conv(new_points)))

        new_points = torch.max(new_points, 2)[0]  # [B, out_channel, npoint]
        new_points = new_points.permute(0, 2, 1)  # [B, npoint, out_channel]
        return new_xyz, new_points


class PointNetFeaturePropagation(nn.Module):
    """PointNet++ Feature Propagation (FP) Module for hierarchical upsampling via inverse-distance interpolation."""

    def __init__(self, in_channel: int, mlp: List[int]):
        """
        Args:
            in_channel: Input concatenated feature dimension (skip features + upsampled features)
            mlp: List of output channel dimensions
        """
        super().__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()

        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            last_channel = out_channel

    def forward(
        self,
        xyz1: torch.Tensor,
        xyz2: torch.Tensor,
        points1: Optional[torch.Tensor],
        points2: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            xyz1: (B, N, 3) denser target point coordinates
            xyz2: (B, S, 3) sparser source centroid coordinates
            points1: (B, N, C1) skip features from earlier Set Abstraction stage (or None)
            points2: (B, S, C2) features from current stage to be upsampled
            
        Returns:
            new_points: (B, N, mlp[-1]) upsampled and refined features
        """
        B, N, _ = xyz1.shape
        _, S, _ = xyz2.shape

        if S == 1:
            interpolated_points = points2.repeat(1, N, 1)
        else:
            dists = square_distance(xyz1, xyz2)  # [B, N, S]
            dists, idx = dists.sort(dim=-1)
            dists, idx = dists[:, :, :3], idx[:, :, :3]  # 3 nearest neighbors

            dist_recip = 1.0 / (dists + 1e-8)
            norm = torch.sum(dist_recip, dim=2, keepdim=True)
            weight = dist_recip / norm

            interpolated_points = torch.sum(
                index_points(points2, idx) * weight.view(B, N, 3, 1), dim=2
            )

        if points1 is not None:
            new_points = torch.cat([points1, interpolated_points], dim=-1)
        else:
            new_points = interpolated_points

        new_points = new_points.permute(0, 2, 1)  # [B, C_in, N]
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            new_points = F.relu(bn(conv(new_points)))
        new_points = new_points.permute(0, 2, 1)  # [B, N, C_out]

        return new_points

