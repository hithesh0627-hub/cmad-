"""Loss functions and metrics for 3D affordance teacher training."""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from cmad.common.constants import AFFORDANCE_CLASSES


class AffordanceLoss(nn.Module):
    """Loss function for continuous affordance prediction on 3D point clouds."""

    def __init__(self, loss_type: str = "mse"):
        """
        Args:
            loss_type: 'mse' (Mean Squared Error) or 'smooth_l1' (Huber/Smooth L1)
        """
        super().__init__()
        self.loss_type = loss_type.lower()
        if self.loss_type not in ("mse", "smooth_l1"):
            raise ValueError(f"Unsupported loss_type: {loss_type}. Choose 'mse' or 'smooth_l1'")

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute total loss and per-class loss breakdown.
        
        Args:
            predictions: (B, N, 18) predicted heatmaps in [0, 1]
            targets: (B, N, 18) ground-truth continuous heatmaps in [0, 1]
            
        Returns:
            total_loss: Scalar torch.Tensor with gradients
            per_class_losses: Dictionary mapping each of 18 affordance names to float loss
        """
        if predictions.shape != targets.shape:
            raise ValueError(f"Shape mismatch: preds {predictions.shape} vs targets {targets.shape}")

        if self.loss_type == "mse":
            per_element = F.mse_loss(predictions, targets, reduction="none")  # (B, N, 18)
        else:
            per_element = F.smooth_l1_loss(predictions, targets, reduction="none")

        total_loss = per_element.mean()

        # Compute per-class breakdown without gradient tracking
        per_class_tensor = per_element.mean(dim=(0, 1)).detach()  # (18,)
        per_class_dict = {
            AFFORDANCE_CLASSES[i]: per_class_tensor[i].item()
            for i in range(len(AFFORDANCE_CLASSES))
        }

        return total_loss, per_class_dict


def compute_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> Dict[str, float]:
    """Compute validation metrics across batch.
    
    Args:
        predictions: (B, N, 18)
        targets: (B, N, 18)
        
    Returns:
        Dictionary of MSE, MAE, and RMSE
    """
    with torch.no_grad():
        diff = predictions - targets
        mse = torch.mean(diff ** 2).item()
        mae = torch.mean(torch.abs(diff)).item()
        rmse = float(torch.sqrt(torch.mean(diff ** 2)).item())

    return {
        "mse": mse,
        "mae": mae,
        "rmse": rmse,
    }

