"""Tests for Phase 5: Teacher feature extraction module."""

import numpy as np
import pytest
import torch


# ──────────────────────────────────────────────────────────────────────────────
# Unit: describe_cache
# ──────────────────────────────────────────────────────────────────────────────

def _make_fake_cache(n: int = 4) -> list:
    """Create a fake feature cache without touching real data."""
    from cmad.common.constants import AFFORDANCE_CLASSES

    cache = []
    for i in range(n):
        cache.append({
            "shape_id":        f"fake_{i:04d}",
            "semantic_class":  "Chair",
            "point_features":  np.random.rand(2048, 128).astype(np.float32),
            "global_feature":  np.random.rand(1024).astype(np.float32),
            "pred_heatmaps":   np.clip(np.random.rand(2048, 18).astype(np.float32), 0, 1),
            "gt_affordances":  np.clip(np.random.rand(2048, 18).astype(np.float32), 0, 1),
        })
    return cache


def test_describe_cache_basic():
    from cmad.data.feature_extractor import describe_cache

    cache = _make_fake_cache(4)
    stats = describe_cache(cache)

    assert stats["n_shapes"] == 4
    assert stats["any_nan"] is False
    assert stats["point_features_shape"] == (2048, 128)
    assert stats["global_feature_shape"] == (1024,)
    assert stats["pred_heatmaps_shape"] == (2048, 18)
    assert len(stats["per_class_pred_mean"]) == 18
    assert len(stats["per_class_gt_mean"]) == 18


def test_describe_cache_empty():
    from cmad.data.feature_extractor import describe_cache

    stats = describe_cache([])
    assert stats["n_shapes"] == 0


def test_describe_cache_nan_detection():
    from cmad.data.feature_extractor import describe_cache

    cache = _make_fake_cache(2)
    cache[1]["point_features"][0, 0] = float("nan")
    stats = describe_cache(cache)
    assert stats["any_nan"] is True


def test_cache_already_cached():
    """Test that _already_cached logic works for resume support."""
    from cmad.data.feature_extractor import _already_cached

    cache = _make_fake_cache(3)
    assert _already_cached(cache, "fake_0000") is True
    assert _already_cached(cache, "not_in_cache") is False
    assert _already_cached(None, "any") is False


def test_cache_shapes_per_class():
    """Per-class means should be in [0, 1] since we clip predictions."""
    from cmad.data.feature_extractor import describe_cache
    from cmad.common.constants import AFFORDANCE_CLASSES

    cache = _make_fake_cache(8)
    stats = describe_cache(cache)

    for name in AFFORDANCE_CLASSES:
        v = stats["per_class_pred_mean"][name]
        assert 0.0 <= v <= 1.0, f"Class {name} mean out of range: {v}"

