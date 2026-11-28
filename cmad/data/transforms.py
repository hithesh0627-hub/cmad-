"""Coordinate frame conventions and spatial transformation utilities for CMAD.

Conventions:
- Canonical Object Frame:
    X: Right (+X) / Left (-X)
    Y: Up (+Y) / Down (-Y)
    Z: Forward (+Z) / Backward (-Z)
    Shapes are centered at origin and scaled into the unit sphere (max ||p|| <= 1.0).

- Camera / View Projection Frame:
    Orthographic or weak-perspective projection onto 2D image plane [H, W].
    Image coordinates: u in [0, W-1], v in [0, H-1].
"""

import numpy as np
import torch
from typing import Tuple, Union


def project_points_to_2d(
    points: Union[np.ndarray, torch.Tensor],
    image_size: int = 224,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 0.0,
    scale: float = 0.85,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically project 3D point cloud onto a 2D image plane.
    
    Args:
        points: (N, 3) point coordinates in canonical frame.
        image_size: Height/Width of projection image in pixels.
        azimuth_deg: Rotation around Y (up) axis in degrees.
        elevation_deg: Rotation around X axis in degrees.
        scale: Viewport scale factor ensuring full bounding within frame.
        
    Returns:
        pixel_coords: (N, 2) pixel coordinates (u, v) in image plane.
        depths: (N,) depth values along optical axis (z-depth).
    """
    is_torch = isinstance(points, torch.Tensor)
    if is_torch:
        pts = points.detach().cpu().numpy()
    else:
        pts = np.asarray(points, dtype=np.float32)

    rad_azim = np.radians(azimuth_deg)
    rad_elev = np.radians(elevation_deg)

    cos_a, sin_a = np.cos(rad_azim), np.sin(rad_azim)
    cos_e, sin_e = np.cos(rad_elev), np.sin(rad_elev)

    # Rotation around Y (azimuth)
    R_y = np.array([
        [cos_a, 0.0, sin_a],
        [0.0, 1.0, 0.0],
        [-sin_a, 0.0, cos_a]
    ], dtype=np.float32)

    # Rotation around X (elevation)
    R_x = np.array([
        [1.0, 0.0, 0.0],
        [0.0, cos_e, -sin_e],
        [0.0, sin_e, cos_e]
    ], dtype=np.float32)

    R_cam = R_x @ R_y
    cam_pts = pts @ R_cam.T

    x_cam = cam_pts[:, 0]
    y_cam = cam_pts[:, 1]
    depths = cam_pts[:, 2]

    # Map [-1, 1] to pixel range [0, image_size - 1]
    # In standard computer vision, image v grows downward
    u = (x_cam * scale + 1.0) * 0.5 * (image_size - 1)
    v = (1.0 - (y_cam * scale + 1.0) * 0.5) * (image_size - 1)

    u = np.clip(u, 0, image_size - 1)
    v = np.clip(v, 0, image_size - 1)
    pixel_coords = np.stack([u, v], axis=-1)

    return pixel_coords, depths


def render_projected_depth_and_features(
    points: np.ndarray,
    features: np.ndarray,
    image_size: int = 224,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 0.0,
    point_radius: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render 2D feature and depth maps via z-buffered splatting.
    
    Args:
        points: (N, 3) 3D points.
        features: (N, C) per-point features (e.g. affordance labels or coordinates).
        image_size: Image dimension (H = W).
        azimuth_deg: Azimuth camera angle.
        elevation_deg: Elevation camera angle.
        point_radius: Splat radius in pixels.
        
    Returns:
        rendered_features: (C, H, W) feature map.
        depth_map: (1, H, W) depth buffer.
    """
    coords, depths = project_points_to_2d(
        points, image_size=image_size, azimuth_deg=azimuth_deg, elevation_deg=elevation_deg
    )
    N, C = features.shape
    rendered = np.zeros((C, image_size, image_size), dtype=np.float32)
    depth_buffer = np.full((image_size, image_size), fill_value=np.inf, dtype=np.float32)

    # Sort front-to-back (smaller z is closer to virtual camera)
    sort_idx = np.argsort(depths)
    coords_sorted = coords[sort_idx]
    depths_sorted = depths[sort_idx]
    feats_sorted = features[sort_idx]

    for i in range(N):
        u_c, v_c = int(round(coords_sorted[i, 0])), int(round(coords_sorted[i, 1]))
        z = depths_sorted[i]
        feat = feats_sorted[i]

        u_min = max(0, u_c - point_radius)
        u_max = min(image_size, u_c + point_radius + 1)
        v_min = max(0, v_c - point_radius)
        v_max = min(image_size, v_c + point_radius + 1)

        for v in range(v_min, v_max):
            for u in range(u_min, u_max):
                if z < depth_buffer[v, u] + 0.05:  # Soft depth threshold
                    depth_buffer[v, u] = z
                    rendered[:, v, u] = feat

    # Normalize depth map to [0, 1] for visual representation
    valid_mask = ~np.isinf(depth_buffer)
    depth_out = np.zeros((1, image_size, image_size), dtype=np.float32)
    if valid_mask.any():
        d_min = depth_buffer[valid_mask].min()
        d_max = depth_buffer[valid_mask].max()
        if d_max > d_min:
            depth_out[0, valid_mask] = (depth_buffer[valid_mask] - d_min) / (d_max - d_min)
        else:
            depth_out[0, valid_mask] = 1.0

    return rendered, depth_out

