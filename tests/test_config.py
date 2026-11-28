"""Tests for CMAD configuration management."""

import pytest
from pathlib import Path

from cmad.core.config import CMADConfig, DatasetConfig, HardwareConfig


def test_default_config():
    cfg = CMADConfig()
    assert cfg.experiment_name == "cmad_baseline"
    assert cfg.dataset.num_points == 2048
    assert cfg.dataset.num_classes == 18
    assert cfg.dataset.num_semantic_categories == 23
    assert cfg.hardware.device == "auto"
    assert cfg.training.batch_size == 16


def test_load_yaml_configs():
    default_cfg = CMADConfig.from_yaml("configs/default.yaml")
    assert default_cfg.experiment_name == "cmad_default_mps"
    assert default_cfg.dataset.num_points == 2048
    assert default_cfg.dataset.num_classes == 18
    assert default_cfg.hardware.device == "auto"

    smoke_cfg = CMADConfig.from_yaml("configs/smoke_test.yaml")
    assert smoke_cfg.experiment_name == "cmad_smoke_test"
    assert smoke_cfg.dataset.num_points == 512
    assert smoke_cfg.hardware.device == "cpu"
    assert smoke_cfg.training.epochs == 2


def test_save_and_reload_yaml(tmp_path: Path):
    temp_yaml = tmp_path / "test_config.yaml"
    cfg = CMADConfig(experiment_name="custom_experiment")
    cfg.dataset.num_points = 1024
    cfg.training.learning_rate = 0.0005
    cfg.save_yaml(temp_yaml)

    loaded = CMADConfig.from_yaml(temp_yaml)
    assert loaded.experiment_name == "custom_experiment"
    assert loaded.dataset.num_points == 1024
    assert loaded.training.learning_rate == 0.0005


def test_nonexistent_yaml():
    with pytest.raises(FileNotFoundError):
        CMADConfig.from_yaml("nonexistent_path.yaml")

