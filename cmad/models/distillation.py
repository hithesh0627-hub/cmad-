"""Knowledge Distillation Loss and Training Utilities for CMAD Phase 7.

L_total = λ1 · L_affordance + λ2 · L_spatial + λ3 · L_global

  L_affordance: MSE(student_heatmaps, gt_heatmaps)   — ground-truth supervision
  L_spatial:    MSE(student_spatial,  teacher_spatial) — per-point feature mimicry
  L_global:     MSE(student_global,   teacher_global)  — global descriptor alignment

Teacher is frozen; only student parameters are optimized.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    """Composite distillation loss combining affordance supervision and feature mimicry."""

    def __init__(
        self,
        lambda_affordance: float = 1.0,
        lambda_spatial: float = 0.5,
        lambda_global: float = 0.5,
    ):
        """
        Args:
            lambda_affordance: Weight for ground-truth affordance supervision loss.
            lambda_spatial:    Weight for per-point teacher→student spatial distillation.
            lambda_global:     Weight for global descriptor distillation.
        """
        super().__init__()
        self.lambda_affordance = lambda_affordance
        self.lambda_spatial    = lambda_spatial
        self.lambda_global     = lambda_global

    def forward(
        self,
        student_heatmaps: torch.Tensor,    # (B, N, 18)
        gt_affordances:   torch.Tensor,    # (B, N, 18)
        student_spatial:  torch.Tensor,    # (B, N, 128)
        teacher_spatial:  torch.Tensor,    # (B, N, 128)
        student_global:   torch.Tensor,    # (B, 1024)
        teacher_global:   torch.Tensor,    # (B, 1024)
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute composite loss.

        Returns:
            total_loss: scalar tensor
            components: dict of float values for logging
        """
        # Ground-truth affordance supervision
        l_aff = F.mse_loss(student_heatmaps, gt_affordances)

        # Per-point feature distillation  (normalize features to unit sphere first)
        st_sp_n = F.normalize(student_spatial, dim=-1)
        tc_sp_n = F.normalize(teacher_spatial, dim=-1)
        l_spatial = F.mse_loss(st_sp_n, tc_sp_n)

        # Global feature distillation
        st_g_n = F.normalize(student_global, dim=-1)
        tc_g_n = F.normalize(teacher_global, dim=-1)
        l_global = F.mse_loss(st_g_n, tc_g_n)

        total = (
            self.lambda_affordance * l_aff
            + self.lambda_spatial  * l_spatial
            + self.lambda_global   * l_global
        )

        return total, {
            "loss_total":     total.item(),
            "loss_affordance": l_aff.item(),
            "loss_spatial":   l_spatial.item(),
            "loss_global":    l_global.item(),
        }

    def per_class_mse(
        self,
        student_heatmaps: torch.Tensor,
        gt_affordances:   torch.Tensor,
    ) -> Dict[str, float]:
        """Compute per-affordance-class MSE for metric logging."""
        from cmad.common.constants import AFFORDANCE_CLASSES

        per_class = {}
        for i, name in enumerate(AFFORDANCE_CLASSES):
            mse = F.mse_loss(student_heatmaps[..., i], gt_affordances[..., i]).item()
            per_class[name] = mse
        return per_class

