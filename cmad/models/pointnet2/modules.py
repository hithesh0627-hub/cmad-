"""Pure PyTorch implementations of PointNet++ geometric modules.

Provides:
- square_distance: Pairwise Euclidean distances.
- farthest_point_sample: Farthest Point Sampling (FPS).
- query_ball_point: Ball query for local neighborhood grouping.
- index_points: Gather points by indices.

Designed for Apple Silicon MPS, CUDA, and CPU without custom C++/CUDA extensions.
"""

from typing import Tuple
import torch
import torch.nn as nn


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Calculate squared Euclidean distance between two point clouds.
    
    Args:
        src: (B, N, C) source points
        dst: (B, M, C) destination points
        
    Returns:
        dist: (B, N, M) squared pairwise distances
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2.0 * torch.matmul(src, dst.transpose(1, 2))
    dist += torch.sum(src ** 2, dim=-1).unsqueeze(-1)
    dist += torch.sum(dst ** 2, dim=-1).unsqueeze(1)
    return dist


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather points from point cloud using indices.
    
    Args:
        points: (B, N, C) input points
        idx: (B, S) or (B, S, K) sample indices
        
    Returns:
        indexed_points: (B, S, C) or (B, S, K, C) gathered points
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long, device=device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """Farthest Point Sampling (FPS) algorithm.
    
    Args:
        xyz: (B, N, 3) point coordinates
        npoint: Number of centroids to sample
        
    Returns:
        centroids: (B, npoint) sampled point indices
    """
    device = xyz.device
    B, N, _ = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distance = torch.ones(B, N, device=device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
    batch_indices = torch.arange(B, dtype=torch.long, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]

    return centroids


def query_ball_point(radius: float, nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    """Ball query grouping.
    
    Args:
        radius: Local search radius
        nsample: Maximum number of points in each local ball
        xyz: (B, N, 3) all points
        new_xyz: (B, S, 3) query centroids
        
    Returns:
        group_idx: (B, S, nsample) indices of points within local sphere
    """
    device = xyz.device
    B, N, _ = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long, device=device).view(1, 1, N).repeat([B, S, 1])
    sqrdists = square_distance(new_xyz, xyz)
    group_idx[sqrdists > radius ** 2] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat([1, 1, nsample])
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    return group_idx


def sample_and_group(
    npoint: int,
    radius: float,
    nsample: int,
    xyz: torch.Tensor,
    points: torch.Tensor | None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample centroids using FPS and group local neighborhoods.
    
    Args:
        npoint: Number of centroids
        radius: Neighborhood ball radius
        nsample: Number of samples in neighborhood
        xyz: (B, N, 3) point coordinates
        points: (B, N, D) point feature vectors (or None)
        
    Returns:
        new_xyz: (B, npoint, 3) centroid coordinates
        new_points: (B, npoint, nsample, 3 + D) grouped relative coordinates and features
    """
    fps_idx = farthest_point_sample(xyz, npoint)  # [B, npoint]
    new_xyz = index_points(xyz, fps_idx)          # [B, npoint, 3]
    idx = query_ball_point(radius, nsample, xyz, new_xyz)  # [B, npoint, nsample]
    grouped_xyz = index_points(xyz, idx)          # [B, npoint, nsample, 3]
    grouped_xyz_norm = grouped_xyz - new_xyz.view(xyz.shape[0], npoint, 1, 3)  # Normalized relative coordinates

    if points is not None:
        grouped_points = index_points(points, idx)
        new_points = torch.cat([grouped_xyz_norm, grouped_points], dim=-1)  # [B, npoint, nsample, 3 + D]
    else:
        new_points = grouped_xyz_norm

    return new_xyz, new_points


def sample_and_group_all(xyz: torch.Tensor, points: torch.Tensor | None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Group all points into a single global centroid at origin.
    
    Args:
        xyz: (B, N, 3) point coordinates
        points: (B, N, D) features
        
    Returns:
        new_xyz: (B, 1, 3) origin coordinates
        new_points: (B, 1, N, 3 + D) global grouped points
    """
    device = xyz.device
    B, N, _ = xyz.shape
    new_xyz = torch.zeros(B, 1, 3, device=device)
    grouped_xyz = xyz.view(B, 1, N, 3)
    if points is not None:
        new_points = torch.cat([grouped_xyz, points.view(B, 1, N, -1)], dim=-1)
    else:
        new_points = grouped_xyz
    return new_xyz, new_points
