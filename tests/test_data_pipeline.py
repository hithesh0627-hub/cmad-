"""Unit and integration tests for dataset parser, adapter, manifests, and transforms."""

import pytest
import numpy as np
import torch
from pathlib import Path

from cmad.data.parser import AffordanceSampleValidator, extract_point_cloud_and_labels
from cmad.data.adapter import CMADDatasetAdapter
from cmad.data.transforms import project_points_to_2d, render_projected_depth_and_features
from cmad.common.constants import AFFORDANCE_CLASSES


@pytest.fixture
def dummy_sample():
    coords = np.random.uniform(-0.5, 0.5, size=(2048, 3)).astype(np.float32)
    labels = {aff: np.zeros((2048, 1), dtype=np.float32) for aff in AFFORDANCE_CLASSES}
    labels["grasp"][:100] = 0.85
    return {
        "shape_id": "test_shape_001",
        "semantic class": "Chair",
        "affordance": list(AFFORDANCE_CLASSES),
        "full_shape": {
            "coordinate": coords,
            "label": labels,
        },
    }


def test_validator_success(dummy_sample):
    valid, msg = AffordanceSampleValidator.validate_full_shape_sample(dummy_sample)
    assert valid is True
    assert msg is None


def test_validator_corrupted_data(dummy_sample):
    # Corrupt with NaN
    dummy_sample["full_shape"]["coordinate"][0, 0] = np.nan
    valid, msg = AffordanceSampleValidator.validate_full_shape_sample(dummy_sample)
    assert valid is False
    assert "NaN or Inf" in msg


def test_point_subsampling(dummy_sample):
    coords, affs = extract_point_cloud_and_labels(dummy_sample, num_points=512, seed=42)
    assert coords.shape == (512, 3)
    assert affs.shape == (512, 18)

    # Verify deterministic sampling
    coords_2, affs_2 = extract_point_cloud_and_labels(dummy_sample, num_points=512, seed=42)
    assert np.array_equal(coords, coords_2)
    assert np.array_equal(affs, affs_2)


def test_point_cloud_projection():
    points = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)

    coords_2d, depths = project_points_to_2d(points, image_size=224, azimuth_deg=0.0, elevation_deg=0.0)
    assert coords_2d.shape == (4, 2)
    assert depths.shape == (4,)
    assert (coords_2d >= 0).all() and (coords_2d <= 223).all()


def test_render_depth_and_features():
    points = np.random.uniform(-0.8, 0.8, size=(100, 3)).astype(np.float32)
    feats = np.random.uniform(0.0, 1.0, size=(100, 18)).astype(np.float32)
    rendered_feats, depth_map = render_projected_depth_and_features(
        points, feats, image_size=64, azimuth_deg=45.0, elevation_deg=30.0
    )
    assert rendered_feats.shape == (18, 64, 64)
    assert depth_map.shape == (1, 64, 64)
    assert depth_map.min() >= 0.0 and depth_map.max() <= 1.0


def test_dataset_adapter_integration():
    dataset = CMADDatasetAdapter(
        pkl_path="data/full-shape/full_shape_val_data.pkl",
        num_points=1024,
        render_2d=True,
        image_size=112,
        max_samples=10,
    )
    assert len(dataset) == 10
    item = dataset[0]

    assert "shape_id" in item
    assert "semantic_class" in item
    assert item["points"].shape == (1024, 3)
    assert item["affordances"].shape == (1024, 18)
    assert item["rendered_depth"].shape == (1, 112, 112)
    assert item["rendered_affordance"].shape == (18, 112, 112)
    assert item["pixel_coords"].shape == (1024, 2)

