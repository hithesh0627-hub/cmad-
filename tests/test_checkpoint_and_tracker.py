"""Tests for CheckpointManager and ExperimentTracker."""

import json
from pathlib import Path
import torch
import pytest

from cmad.utils.checkpoint import CheckpointManager
from cmad.utils.tracker import ExperimentTracker


def test_checkpoint_save_and_load(tmp_path: Path):
    ckpt_dir = tmp_path / "checkpoints"
    mgr = CheckpointManager(checkpoint_dir=ckpt_dir, max_to_keep=2, mode="max")

    dummy_state_1 = {"epoch": 1, "loss": 0.5, "mIoU": 0.40}
    dummy_state_2 = {"epoch": 2, "loss": 0.3, "mIoU": 0.55}
    dummy_state_3 = {"epoch": 3, "loss": 0.2, "mIoU": 0.50}

    mgr.save(dummy_state_1, epoch=1, metric=0.40)
    mgr.save(dummy_state_2, epoch=2, metric=0.55)
    mgr.save(dummy_state_3, epoch=3, metric=0.50)

    # Best model should be epoch 2 (mIoU 0.55)
    best_loaded = mgr.load(ckpt_dir / "best_model.pt")
    assert best_loaded["epoch"] == 2
    assert best_loaded["mIoU"] == 0.55

    # Latest model should be epoch 3
    latest_loaded = mgr.load(ckpt_dir / "latest.pt")
    assert latest_loaded["epoch"] == 3

    # Check top-k pruning: epoch 1 should have been pruned since max_to_keep=2
    epoch_1_files = list(ckpt_dir.glob("*epoch_001*"))
    assert len(epoch_1_files) == 0


def test_experiment_tracker(tmp_path: Path):
    log_dir = tmp_path / "logs"
    tracker = ExperimentTracker(log_dir=log_dir, experiment_name="test_run")

    cfg = {"lr": 0.001, "batch_size": 16}
    tracker.log_config(cfg)
    assert (log_dir / "test_run" / "config.json").exists()

    tracker.log_metrics(epoch=1, metrics={"train_loss": 0.45, "val_loss": 0.38})
    tracker.log_metrics(epoch=2, metrics={"train_loss": 0.32, "val_loss": 0.29})

    metrics_file = log_dir / "test_run" / "metrics.jsonl"
    assert metrics_file.exists()
    lines = metrics_file.read_text().strip().split("\n")
    assert len(lines) == 2
    rec1 = json.loads(lines[0])
    assert rec1["epoch"] == 1
    assert rec1["train_loss"] == 0.45

    summary = {"best_val_loss": 0.29, "total_epochs": 2}
    tracker.save_summary(summary)
    assert (log_dir / "test_run" / "summary.json").exists()

