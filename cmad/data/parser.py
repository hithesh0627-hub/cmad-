"""Robust parser and validator for 3D-AffordanceNet pickle files."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from cmad.common.constants import AFFORDANCE_CLASSES, DEFAULT_NUM_POINTS

logger = logging.getLogger("cmad.dataset_parser")


class AffordanceSampleValidator:
    """Explicitly validates the structural and numerical integrity of an affordance sample."""

    @staticmethod
    def validate_full_shape_sample(sample: Dict[str, Any], idx: int = 0) -> Tuple[bool, Optional[str]]:
        """Validate sample keys, shapes, dtypes, and value bounds."""
        for key in ("shape_id", "semantic class", "affordance", "full_shape"):
            if key not in sample:
                return False, f"Sample {idx} missing key: '{key}'"

        fs = sample["full_shape"]
        if "coordinate" not in fs or "label" not in fs:
            return False, f"Sample {idx} full_shape missing 'coordinate' or 'label'"

        coords = fs["coordinate"]
        if not isinstance(coords, np.ndarray):
            return False, f"Sample {idx} coordinate is not a numpy array: {type(coords)}"

        if coords.ndim != 2 or coords.shape[1] != 3:
            return False, f"Sample {idx} coordinate invalid shape: {coords.shape}, expected (N, 3)"

        if np.isnan(coords).any() or np.isinf(coords).any():
            return False, f"Sample {idx} coordinates contain NaN or Inf values"

        labels = fs["label"]
        if not isinstance(labels, dict):
            return False, f"Sample {idx} label is not a dictionary"

        num_pts = coords.shape[0]
        for aff in AFFORDANCE_CLASSES:
            if aff not in labels:
                return False, f"Sample {idx} missing affordance label: '{aff}'"
            arr = labels[aff]
            if not isinstance(arr, np.ndarray):
                return False, f"Sample {idx} label['{aff}'] is not numpy array"
            if arr.shape[0] != num_pts:
                return False, f"Sample {idx} label['{aff}'] shape {arr.shape} does not match point count {num_pts}"
            if np.isnan(arr).any() or np.isinf(arr).any():
                return False, f"Sample {idx} label['{aff}'] contains NaN or Inf"
            if (arr < -1e-4).any() or (arr > 1.0001).any():
                return False, f"Sample {idx} label['{aff}'] out of bounds [0, 1]: min={arr.min()}, max={arr.max()}"

        return True, None


def extract_point_cloud_and_labels(
    sample: Dict[str, Any],
    num_points: Optional[int] = DEFAULT_NUM_POINTS,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract coordinates and stacked affordance heatmap array with deterministic subsampling.
    
    Args:
        sample: Validated sample dictionary.
        num_points: Target point count. If None or equal to original, no sampling.
        seed: Deterministic random seed for point index selection.
        
    Returns:
        coords: (num_points, 3) float32 coordinates.
        affordances: (num_points, 18) float32 heatmap values in [0, 1].
    """
    coords = sample["full_shape"]["coordinate"].astype(np.float32)
    labels_dict = sample["full_shape"]["label"]

    # Stack all 18 affordances in canonical order
    aff_list = []
    for aff in AFFORDANCE_CLASSES:
        lbl = labels_dict[aff].astype(np.float32).reshape(-1, 1)
        aff_list.append(lbl)
    affordances = np.concatenate(aff_list, axis=1)  # (N, 18)

    orig_n = coords.shape[0]
    if num_points is not None and num_points != orig_n:
        rng = np.random.RandomState(seed) if seed is not None else np.random
        if orig_n > num_points:
            indices = rng.choice(orig_n, size=num_points, replace=False)
        else:
            indices = rng.choice(orig_n, size=num_points, replace=True)
        coords = coords[indices]
        affordances = affordances[indices]

    return coords, affordances

