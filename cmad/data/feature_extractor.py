"""Teacher Feature Extractor for CMAD Phase 5.

Runs the frozen PointNet++ teacher in inference mode over dataset splits
and caches per-shape features to disk for use in student distillation.

Cached outputs per shape:
  - point_features:  (N, 128) float32 — dense per-point spatial embeddings
  - global_feature:  (1024,)  float32 — global shape descriptor
  - pred_heatmaps:   (N, 18)  float32 — teacher predicted affordance values in [0,1]
  - gt_affordances:  (N, 18)  float32 — ground-truth affordance labels
  - shape_id:        str
  - semantic_class:  str

Cache format: one .pt file per split  →  outputs/feature_cache/{split}_features.pt
Each file is a list[dict] matching the above schema.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from cmad.common.constants import AFFORDANCE_CLASSES
from cmad.data.adapter import CMADDatasetAdapter
from cmad.models.pointnet2.teacher import PointNet2AffordanceTeacher
from cmad.utils.device import get_device

logger = logging.getLogger("cmad.feature_extractor")


# ──────────────────────────────────────────────────────────────────────────────
# Cache management helpers
# ──────────────────────────────────────────────────────────────────────────────

def _cache_path(cache_dir: Path, split: str) -> Path:
    return cache_dir / f"{split}_features.pt"


def load_cached_features(cache_dir: str | Path, split: str) -> Optional[List[Dict]]:
    """Load a previously cached feature file, or return None if absent."""
    path = _cache_path(Path(cache_dir), split)
    if not path.is_file():
        return None
    logger.info("Loading cached features for split=%s from %s", split, path)
    data = torch.load(path, map_location="cpu", weights_only=False)
    logger.info("  Loaded %d cached shapes.", len(data))
    return data


def _already_cached(existing: Optional[List[Dict]], shape_id: str) -> bool:
    if existing is None:
        return False
    cached_ids = {item["shape_id"] for item in existing}
    return shape_id in cached_ids


# ──────────────────────────────────────────────────────────────────────────────
# Core extraction
# ──────────────────────────────────────────────────────────────────────────────

class TeacherFeatureExtractor:
    """Wraps a frozen teacher model and runs batched feature extraction."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: Optional[torch.device] = None,
        batch_size: int = 16,
    ):
        """
        Args:
            checkpoint_path: Path to best_model.pt saved by CheckpointManager.
            device: torch.device; auto-detected if None.
            batch_size: Shapes per batch during inference.
        """
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Teacher checkpoint not found: {self.checkpoint_path}")

        self.device = device or get_device("auto")
        self.batch_size = batch_size

        logger.info("Loading teacher from: %s", self.checkpoint_path)
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)

        # Reconstruct model from checkpoint metadata if present
        model_cfg = ckpt.get("model_config", {})
        self.model = PointNet2AffordanceTeacher(
            in_channels=model_cfg.get("in_channels", 3),
            num_classes=model_cfg.get("num_classes", 18),
            feature_dim=model_cfg.get("feature_dim", 128),
            dropout=0.0,  # Disable dropout at inference
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        vm = ckpt.get("val_metrics") or {}
        val_mse = vm.get("val_mse", ckpt.get("metric", float("nan")))
        logger.info(
            "Teacher loaded on %s (epoch=%s, val_mse=%.6f)",
            self.device,
            ckpt.get("epoch", "?"),
            val_mse,
        )

    # ------------------------------------------------------------------
    @torch.inference_mode()
    def extract_split(
        self,
        pkl_path: str | Path,
        manifest_path: Optional[str | Path],
        num_points: int = 2048,
        resume: Optional[List[Dict]] = None,
    ) -> List[Dict]:
        """Extract features for all shapes in a split.

        Args:
            pkl_path: Dataset pickle file path.
            manifest_path: Optional manifest JSON to restrict shapes.
            num_points: Points per shape.
            resume: Existing list of cached dicts (shapes already processed are skipped).

        Returns:
            List of feature dicts for all shapes in this split.
        """
        dataset = CMADDatasetAdapter(
            pkl_path=pkl_path,
            manifest_path=manifest_path,
            num_points=num_points,
            render_2d=False,
            deterministic_sampling=True,
        )

        already_done: set[str] = set()
        accumulated: List[Dict] = list(resume) if resume else []
        if resume:
            already_done = {item["shape_id"] for item in resume}
            logger.info("Resuming extraction — %d shapes already cached.", len(already_done))

        # Filter to un-cached shapes only
        indices = [
            i for i in range(len(dataset))
            if dataset.data[i]["shape_id"] not in already_done
        ]
        logger.info("Extracting features for %d remaining shapes.", len(indices))

        # Subset DataLoader
        from torch.utils.data import Subset
        subset = Subset(dataset, indices)

        def _collate(batch):
            shape_ids = [item["shape_id"] for item in batch]
            semantic_classes = [item["semantic_class"] for item in batch]
            points = torch.stack([item["points"] for item in batch])          # (B, N, 3)
            affordances = torch.stack([item["affordances"] for item in batch])  # (B, N, 18)
            return shape_ids, semantic_classes, points, affordances

        loader = DataLoader(
            subset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,          # Pickle-based dataset: no multiprocessing
            collate_fn=_collate,
            pin_memory=False,
        )

        total_batches = len(loader)
        for batch_idx, (shape_ids, semantic_classes, points, affordances) in enumerate(loader):
            points = points.to(self.device)  # (B, N, 3)

            outputs = self.model(points)

            # Move features to CPU numpy
            pf = outputs["point_features"].cpu().numpy().astype(np.float32)   # (B, N, 128)
            gf = outputs["global_feature"].cpu().numpy().astype(np.float32)   # (B, 1024)
            ph = outputs["pred_heatmaps"].cpu().numpy().astype(np.float32)    # (B, N, 18)
            gt = affordances.numpy().astype(np.float32)                        # (B, N, 18)

            B = len(shape_ids)
            for i in range(B):
                accumulated.append({
                    "shape_id": shape_ids[i],
                    "semantic_class": semantic_classes[i],
                    "point_features": pf[i],   # (N, 128)
                    "global_feature": gf[i],   # (1024,)
                    "pred_heatmaps": ph[i],    # (N, 18)
                    "gt_affordances": gt[i],   # (N, 18)
                })

            if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == total_batches:
                logger.info(
                    "  Progress: batch %d/%d  (total cached: %d)",
                    batch_idx + 1,
                    total_batches,
                    len(accumulated),
                )

        return accumulated


# ──────────────────────────────────────────────────────────────────────────────
# Cache statistics helper
# ──────────────────────────────────────────────────────────────────────────────

def describe_cache(cache: List[Dict]) -> Dict:
    """Compute summary statistics over a loaded feature cache."""
    n = len(cache)
    if n == 0:
        return {"n_shapes": 0}

    pf_shape = cache[0]["point_features"].shape   # (N, 128)
    gf_shape = cache[0]["global_feature"].shape   # (1024,)
    ph_shape = cache[0]["pred_heatmaps"].shape    # (N, 18)

    # Per-class mean predicted heatmap
    all_preds = np.stack([c["pred_heatmaps"].mean(axis=0) for c in cache])  # (n, 18)
    all_gt = np.stack([c["gt_affordances"].mean(axis=0) for c in cache])    # (n, 18)
    per_class_pred = all_preds.mean(axis=0)
    per_class_gt = all_gt.mean(axis=0)

    # NaN check
    any_nan = any(
        np.isnan(c["point_features"]).any() or
        np.isnan(c["global_feature"]).any() or
        np.isnan(c["pred_heatmaps"]).any()
        for c in cache
    )

    return {
        "n_shapes": n,
        "point_features_shape": pf_shape,
        "global_feature_shape": gf_shape,
        "pred_heatmaps_shape": ph_shape,
        "any_nan": any_nan,
        "per_class_pred_mean": {
            AFFORDANCE_CLASSES[i]: float(per_class_pred[i])
            for i in range(len(AFFORDANCE_CLASSES))
        },
        "per_class_gt_mean": {
            AFFORDANCE_CLASSES[i]: float(per_class_gt[i])
            for i in range(len(AFFORDANCE_CLASSES))
        },
    }

