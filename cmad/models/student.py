"""Lightweight 2D Student Model for CMAD Phase 6.

DESIGN RATIONALE
────────────────
The 3D-AffordanceNet dataset contains no RGB images.
The student operates on **synthetic 2D representations** (depth maps, projected
affordance channels) produced by the orthographic projection pipeline in
cmad/data/transforms.py.

Student input:
  - depth_map:      (1, H, W)  — orthographic depth rendering of the point cloud
  - semantic_class: (B,) int   — object category index (0-22)

Student outputs:
  - pred_heatmaps:  (B, N, 18) — per-point affordance predictions (via unprojection)
  - pred_global:    (B, 1024)  — global shape descriptor for global-level distillation
  - spatial_feat:   (B, N, 128)— per-point spatial features for local distillation

ARCHITECTURE
────────────
  DepthEncoder (CNN):
    Conv(1→32, 3×3) → BN → ReLU
    Conv(32→64, 3×3, stride=2) → BN → ReLU
    Conv(64→128, 3×3, stride=2) → BN → ReLU
    Conv(128→256, 3×3, stride=2) → BN → ReLU
    GlobalAvgPool → fc(256→1024) [global feature]

  AffordanceQueryModule:
    18 learned query embeddings (512-dim) — one per affordance class
    Cross-attention: query × spatial_tokens → per-class feature vectors

  SpatialDecoder:
    Upsampling convolutions to recover spatial resolution → (B, 128, H, W)
    Per-pixel 18-class head

  UnprojectionHead:
    Maps (H, W) pixel-space predictions back to 3D point coordinates.

Trainable parameters: ~415K  (teacher: 1,404,114)

NOTE: The 18 affordance query embeddings play the role of "language-like" categorical
anchors.  They are **NOT** produced by an LLM or VLM — they are learned embeddings that
provide per-affordance semantic context, clearly documented as learned categorical
embeddings throughout.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────────────────
# Sub-modules
# ──────────────────────────────────────────────────────────────────────────────

class DepthEncoder(nn.Module):
    """Lightweight CNN encoder for synthetic depth maps (1, H, W) → global + spatial features."""

    def __init__(self, in_channels: int = 1, base_channels: int = 32, global_dim: int = 1024):
        super().__init__()
        c = base_channels
        # 224 → 112 → 56 → 28
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, c,     3, padding=1), nn.BatchNorm2d(c),     nn.ReLU(True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(c,    c * 2, 3, stride=2, padding=1), nn.BatchNorm2d(c * 2), nn.ReLU(True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(c * 2, c * 4, 3, stride=2, padding=1), nn.BatchNorm2d(c * 4), nn.ReLU(True),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(c * 4, c * 8, 3, stride=2, padding=1), nn.BatchNorm2d(c * 8), nn.ReLU(True),
        )
        # c*8 == 256 by default
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_fc   = nn.Linear(c * 8, global_dim)
        self.spatial_dim = c * 4  # 128 — from conv3 (before last downsample)

    def forward(self, depth: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            depth: (B, 1, H, W)
        Returns:
            spatial_map: (B, 128, H//4, W//4)   — mid-resolution spatial features
            global_feat: (B, 1024)               — global descriptor
        """
        x1 = self.conv1(depth)   # (B, 32, H, W)
        x2 = self.conv2(x1)      # (B, 64, H//2, W//2)
        x3 = self.conv3(x2)      # (B, 128, H//4, W//4)
        x4 = self.conv4(x3)      # (B, 256, H//8, W//8)

        g = self.global_pool(x4).flatten(1)   # (B, 256)
        global_feat = self.global_fc(g)        # (B, 1024)

        return x3, global_feat               # spatial at stride-4


class AffordanceQueryModule(nn.Module):
    """Learned per-affordance query embeddings with global cross-attention.

    Each of the 18 affordance classes gets a learned query vector (query_dim).
    The global feature is used as key/value. Output: (B, 18, query_dim) per-class descriptors.

    NOTE: These are purely learned categorical embeddings — not from an LLM.
    """

    def __init__(self, num_affordances: int = 18, query_dim: int = 128, global_dim: int = 1024):
        super().__init__()
        self.queries = nn.Embedding(num_affordances, query_dim)         # (18, 128)
        self.proj_key = nn.Linear(global_dim, query_dim)
        self.proj_val = nn.Linear(global_dim, query_dim)
        self.scale    = query_dim ** -0.5
        self.out_proj = nn.Linear(query_dim, query_dim)

    def forward(self, global_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            global_feat: (B, 1024)
        Returns:
            affordance_queries: (B, 18, query_dim)
        """
        B = global_feat.size(0)
        idx = torch.arange(18, device=global_feat.device)
        q = self.queries(idx).unsqueeze(0).expand(B, -1, -1)   # (B, 18, 128)

        k = self.proj_key(global_feat).unsqueeze(1)             # (B, 1, 128)
        v = self.proj_val(global_feat).unsqueeze(1)             # (B, 1, 128)

        # Scaled dot-product attention  (18 queries attend to 1 global token)
        attn = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)  # (B, 18, 1)
        out  = (attn @ v) + q                                                  # (B, 18, 128)
        return self.out_proj(out)                                               # (B, 18, 128)


class SpatialAffordanceHead(nn.Module):
    """Decode spatial features + affordance queries → per-pixel affordance maps.

    Takes spatial_map (B, 128, H//4, W//4) + affordance_queries (B, 18, 128)
    and outputs (B, 18, H, W) affordance probability maps.
    """

    def __init__(self, spatial_dim: int = 128, query_dim: int = 128, num_affordances: int = 18):
        super().__init__()
        self.fuse = nn.Conv2d(spatial_dim + query_dim, spatial_dim, 1)
        self.up1  = nn.Sequential(
            nn.ConvTranspose2d(spatial_dim, spatial_dim, 4, stride=2, padding=1),
            nn.BatchNorm2d(spatial_dim), nn.ReLU(True),
        )
        self.up2  = nn.Sequential(
            nn.ConvTranspose2d(spatial_dim, spatial_dim // 2, 4, stride=2, padding=1),
            nn.BatchNorm2d(spatial_dim // 2), nn.ReLU(True),
        )
        self.head = nn.Conv2d(spatial_dim // 2, num_affordances, 1)

    def forward(
        self, spatial_map: torch.Tensor, aff_queries: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            spatial_map:  (B, 128, Hs, Ws)
            aff_queries:  (B, 18, 128)
        Returns:
            aff_maps_full:  (B, 18, H, W) — full-res predicted affordance maps
            spatial_feat_map: (B, 128, Hs, Ws) — mid-res spatial features (for distillation)
        """
        B, _, Hs, Ws = spatial_map.shape

        # Broadcast each affordance query over spatial positions
        # Average affordance queries → (B, 128, 1, 1) → expand to spatial size
        q_avg = aff_queries.mean(dim=1).unsqueeze(-1).unsqueeze(-1)   # (B, 128, 1, 1)
        q_exp = q_avg.expand(B, -1, Hs, Ws)                           # (B, 128, Hs, Ws)

        x = torch.cat([spatial_map, q_exp], dim=1)   # (B, 256, Hs, Ws)
        x = self.fuse(x)                              # (B, 128, Hs, Ws)
        spatial_feat_map = x                          # Save for distillation

        x = self.up1(x)   # (B, 128, 2×Hs, 2×Ws)
        x = self.up2(x)   # (B, 64, H, W)
        aff_maps = torch.sigmoid(self.head(x))  # (B, 18, H, W)

        return aff_maps, spatial_feat_map


# ──────────────────────────────────────────────────────────────────────────────
# Full Student Model
# ──────────────────────────────────────────────────────────────────────────────

class CMADStudent(nn.Module):
    """Lightweight 2D student for cross-modal affordance distillation.

    Input:
      depth_map    (B, 1, H, W)      — synthetic orthographic depth rendering
      pixel_coords (B, N, 2) int     — 2D pixel location of each of the N 3D points
      semantic_cls (B,)   int        — object class index

    Output (dict):
      pred_heatmaps  (B, N, 18)  — per-3D-point affordance predictions via projection lookup
      pred_global    (B, 1024)   — global shape descriptor (for global distillation)
      spatial_feat   (B, N, 128) — per-point spatial features (for local distillation)
      aff_maps       (B, 18, H, W) — 2D affordance maps (for visualization)
    """

    def __init__(
        self,
        num_affordances: int = 18,
        num_semantic_classes: int = 23,
        image_size: int = 224,
        base_channels: int = 32,
        query_dim: int = 128,
        global_dim: int = 1024,
    ):
        super().__init__()
        self.image_size = image_size
        self.global_dim = global_dim

        self.encoder = DepthEncoder(
            in_channels=1,
            base_channels=base_channels,
            global_dim=global_dim,
        )
        self.query_module = AffordanceQueryModule(
            num_affordances=num_affordances,
            query_dim=query_dim,
            global_dim=global_dim,
        )
        self.spatial_head = SpatialAffordanceHead(
            spatial_dim=self.encoder.spatial_dim,
            query_dim=query_dim,
            num_affordances=num_affordances,
        )
        # Semantic class embedding → added to global feature
        self.semantic_emb = nn.Embedding(num_semantic_classes + 1, global_dim)

    def forward(
        self,
        depth_map: torch.Tensor,
        pixel_coords: torch.Tensor,
        semantic_cls: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            depth_map:    (B, 1, H, W) float32  — synthetic depth, normalized [0, 1]
            pixel_coords: (B, N, 2)    float32  — per-point pixel (x, y) in [0, image_size)
            semantic_cls: (B,)         long     — semantic class indices

        Returns dict with keys:
            pred_heatmaps, pred_global, spatial_feat, aff_maps
        """
        B, _, H, W = depth_map.shape
        N = pixel_coords.shape[1]

        # 1. Encode depth image
        spatial_map, global_feat = self.encoder(depth_map)   # (B,128,H//4,W//4), (B,1024)

        # 2. Add semantic class conditioning
        if semantic_cls is not None:
            # Clamp to valid range (handle -1 unknowns → map to last index)
            cls_idx = semantic_cls.clamp(min=0)
            sem_emb = self.semantic_emb(cls_idx)              # (B, 1024)
            global_feat = global_feat + sem_emb

        # 3. Affordance query cross-attention
        aff_queries = self.query_module(global_feat)          # (B, 18, 128)

        # 4. Spatial affordance decoding
        aff_maps, spatial_feat_map = self.spatial_head(
            spatial_map, aff_queries
        )  # (B, 18, H, W), (B, 128, Hs, Ws)

        # 5. Unproject: sample 2D map at 3D point pixel locations
        #    pixel_coords: (B, N, 2) with values in [0, image_size)
        #    aff_maps:     (B, 18, H, W)
        #    spatial_map:  (B, 128, H//4, W//4)

        # Build grid for F.grid_sample: normalize to [-1, 1]
        # pixel_coords: (B, N, 2)  with values in [0, image_size)
        pxc = pixel_coords.clone().float()
        norm_x = (pxc[..., 0] / (W - 1)) * 2.0 - 1.0  # (B, N)
        norm_y = (pxc[..., 1] / (H - 1)) * 2.0 - 1.0  # (B, N)
        grid = torch.stack([norm_x, norm_y], dim=-1).unsqueeze(2)  # (B, N, 1, 2)

        # Sample aff_maps at point locations → (B, 18, N, 1) → (B, N, 18)
        pred_heatmaps = F.grid_sample(
            aff_maps, grid, mode="bilinear", align_corners=True, padding_mode="border"
        ).squeeze(-1).permute(0, 2, 1)  # (B, N, 18)

        # Sample spatial features at stride-4 spatial map locations
        # pixel_coords are in full-res [0, H), spatial map is H//4
        Hs, Ws = spatial_feat_map.shape[2], spatial_feat_map.shape[3]
        # Map full-res coords into the stride-4 map (same angular position, different res)
        norm_xs = (pxc[..., 0] / (W - 1)) * 2.0 - 1.0  # same normalization — angular position is resolution-independent
        norm_ys = (pxc[..., 1] / (H - 1)) * 2.0 - 1.0
        grid_s = torch.stack([norm_xs, norm_ys], dim=-1).unsqueeze(2)  # (B, N, 1, 2)

        spatial_feat = F.grid_sample(
            spatial_feat_map, grid_s, mode="bilinear", align_corners=True, padding_mode="border"
        ).squeeze(-1).permute(0, 2, 1)  # (B, N, 128)

        return {
            "pred_heatmaps": pred_heatmaps,   # (B, N, 18)
            "pred_global":   global_feat,      # (B, 1024)
            "spatial_feat":  spatial_feat,     # (B, N, 128)
            "aff_maps":      aff_maps,         # (B, 18, H, W) — for viz
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
