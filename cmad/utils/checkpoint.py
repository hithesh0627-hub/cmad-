"""Checkpoint manager for saving, loading, and tracking top-k model checkpoints."""

import logging
from pathlib import Path
from typing import Any, Dict, Optional
import torch

logger = logging.getLogger("cmad.checkpoint")


class CheckpointManager:
    """Manages model state serialization with best metric tracking."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        max_to_keep: int = 3,
        mode: str = "max",
    ):
        """
        Args:
            checkpoint_dir: Path to store saved checkpoint weights.
            max_to_keep: Top-K checkpoints to preserve.
            mode: 'max' (higher metric is better, e.g. mIoU) or 'min' (lower is better, e.g. loss).
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.max_to_keep = max_to_keep
        self.mode = mode
        self.best_metric = float("-inf") if mode == "max" else float("inf")
        self.saved_checkpoints: list[tuple[float, Path]] = []

    def save(
        self,
        state: Dict[str, Any],
        epoch: int,
        metric: Optional[float] = None,
        is_best: bool = False,
        prefix: str = "checkpoint",
    ) -> Path:
        """Save training state checkpoint.
        
        Args:
            state: Dictionary containing model, optimizer, scheduler, epoch, etc.
            epoch: Current training epoch.
            metric: Validation metric evaluated at this epoch.
            is_best: Explicit override to save as best.pt.
            prefix: Filename prefix.
            
        Returns:
            Saved checkpoint path.
        """
        filename = f"{prefix}_epoch_{epoch:03d}.pt"
        if metric is not None:
            filename = f"{prefix}_epoch_{epoch:03d}_metric_{metric:.4f}.pt"
            
        save_path = self.checkpoint_dir / filename
        torch.save(state, save_path)
        logger.info("Saved checkpoint: %s", save_path)
        
        # Track best
        if metric is not None:
            improved = (metric > self.best_metric) if self.mode == "max" else (metric < self.best_metric)
            if improved:
                self.best_metric = metric
                best_path = self.checkpoint_dir / "best_model.pt"
                torch.save(state, best_path)
                logger.info("New best checkpoint (metric: %.4f) saved to %s", metric, best_path)
                
            self.saved_checkpoints.append((metric, save_path))
            reverse = self.mode == "max"
            self.saved_checkpoints.sort(key=lambda x: x[0], reverse=reverse)
            
            # Prune older, lower-performing checkpoints
            if len(self.saved_checkpoints) > self.max_to_keep:
                to_remove = self.saved_checkpoints[self.max_to_keep :]
                self.saved_checkpoints = self.saved_checkpoints[: self.max_to_keep]
                for _, path_to_del in to_remove:
                    if path_to_del.exists() and path_to_del.name != "best_model.pt":
                        path_to_del.unlink()
                        logger.debug("Pruned older checkpoint: %s", path_to_del)
        elif is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(state, best_path)
            
        # Always update latest.pt
        latest_path = self.checkpoint_dir / "latest.pt"
        torch.save(state, latest_path)
        return save_path

    def load(
        self,
        checkpoint_path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> Dict[str, Any]:
        """Load state dictionary from file."""
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {path}")
        logger.info("Loading checkpoint from %s (map_location=%s)", path, map_location)
        return torch.load(path, map_location=map_location, weights_only=True)

