"""Memory-efficient PyTorch Dataset Adapter for 3D-AffordanceNet with lazy loading and 2D/3D projection."""

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
from torch.utils.data import Dataset

from cmad.common.constants import (
    AFFORDANCE_CLASSES,
    AFFORDANCE_TO_IDX,
    DEFAULT_NUM_POINTS,
    SEMANTIC_CLASSES,
)
from cmad.data.parser import AffordanceSampleValidator, extract_point_cloud_and_labels
from cmad.data.transforms import project_points_to_2d, render_projected_depth_and_features

logger = logging.getLogger("cmad.dataset_adapter")


class CMADDatasetAdapter(Dataset):
    """PyTorch Dataset Adapter connecting 3D point cloud affordances with 2D virtual projections."""

    def __init__(
        self,
        pkl_path: Union[str, Path],
        manifest_path: Optional[Union[str, Path]] = None,
        num_points: int = DEFAULT_NUM_POINTS,
        render_2d: bool = False,
        image_size: int = 224,
        camera_azimuth: float = 45.0,
        camera_elevation: float = 25.0,
        deterministic_sampling: bool = True,
        max_samples: Optional[int] = None,
    ):
        """
        Args:
            pkl_path: Path to dataset pickle file (e.g. data/full-shape/full_shape_val_data.pkl).
            num_points: Points to sample per shape (default: 2048).
            render_2d: Whether to synthesize paired 2D multi-channel projections.
            image_size: 2D projection dimension.
            camera_azimuth: Virtual camera azimuth angle in degrees.
            camera_elevation: Virtual camera elevation angle in degrees.
            deterministic_sampling: Ensure deterministic point subsampling by sample index.
            max_samples: Subsample dataset for quick smoke testing / profiling.
        """
        self.pkl_path = Path(pkl_path)
        if not self.pkl_path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {self.pkl_path}")

        self.num_points = num_points
        self.render_2d = render_2d
        self.image_size = image_size
        self.camera_azimuth = camera_azimuth
        self.camera_elevation = camera_elevation
        self.deterministic_sampling = deterministic_sampling

        logger.info("Loading dataset pickle into memory: %s", self.pkl_path)
        with open(self.pkl_path, "rb") as f:
            raw_data = pickle.load(f)

        self.data: List[Dict[str, Any]] = raw_data
        
        # If manifest_path is provided, filter dataset strictly to shape IDs in the manifest
        if manifest_path is not None:
            import json
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest_data = json.load(f)
            manifest_ids = set(s["shape_id"] for s in manifest_data["samples"])
            self.data = [s for s in self.data if s["shape_id"] in manifest_ids]
            logger.info("Filtered dataset to %d shapes matching manifest %s", len(self.data), manifest_path)

        if max_samples is not None:
            self.data = self.data[:max_samples]

        self.semantic_to_idx = {name: i for i, name in enumerate(SEMANTIC_CLASSES)}

        # Perform upfront validation on sample 0
        valid, msg = AffordanceSampleValidator.validate_full_shape_sample(self.data[0], 0)
        if not valid:
            raise ValueError(f"Dataset validation failed: {msg}")

        logger.info("Successfully loaded and validated %d samples from %s", len(self.data), self.pkl_path.name)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        raw_sample = self.data[idx]
        seed = (idx * 10007) if self.deterministic_sampling else None

        # Extract points and stacked affordances (N, 18)
        coords, affordances = extract_point_cloud_and_labels(
            raw_sample, num_points=self.num_points, seed=seed
        )

        semantic_class_str = raw_sample["semantic class"]
        semantic_class_idx = self.semantic_to_idx.get(semantic_class_str, -1)

        item: Dict[str, Any] = {
            "shape_id": raw_sample["shape_id"],
            "semantic_class": semantic_class_str,
            "semantic_class_idx": torch.tensor(semantic_class_idx, dtype=torch.long),
            "points": torch.from_numpy(coords),  # (N, 3) float32
            "affordances": torch.from_numpy(affordances),  # (N, 18) float32
        }

        if self.render_2d:
            # Render depth map (1, H, W) and projected affordance maps (18, H, W)
            rendered_aff, depth_map = render_projected_depth_and_features(
                points=coords,
                features=affordances,
                image_size=self.image_size,
                azimuth_deg=self.camera_azimuth,
                elevation_deg=self.camera_elevation,
            )
            item["rendered_depth"] = torch.from_numpy(depth_map)
            item["rendered_affordance"] = torch.from_numpy(rendered_aff)
            
            # Map coordinates to 2D pixel coordinates for projection supervision
            pixel_coords, _ = project_points_to_2d(
                coords,
                image_size=self.image_size,
                azimuth_deg=self.camera_azimuth,
                elevation_deg=self.camera_elevation,
            )
            item["pixel_coords"] = torch.from_numpy(pixel_coords.astype(np.float32))

        return item

