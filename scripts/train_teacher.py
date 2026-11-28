#!/usr/bin/env python3
"""PointNet++ Teacher Training and Evaluation Pipeline for CMAD.

Supports:
- Configuration-driven training via YAML.
- Train / Val loop with MSE / Smooth L1 loss.
- 18 per-affordance-class metrics tracking.
- Early stopping and top-k checkpointing.
- Apple Silicon MPS acceleration with CPU fallback.
- Atomic checkpoint saving.
"""

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add repository root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from cmad.common.constants import AFFORDANCE_CLASSES
from cmad.data.adapter import CMADDatasetAdapter
from cmad.models.loss import AffordanceLoss, compute_metrics
from cmad.models.pointnet2.teacher import PointNet2AffordanceTeacher
from cmad.utils.checkpoint import CheckpointManager
from cmad.utils.device import get_device, get_memory_info, set_seed
from cmad.utils.logging import setup_logger
from cmad.utils.tracker import ExperimentTracker


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: AffordanceLoss,
    device: torch.device,
    max_grad_norm: float = 1.0,
) -> Tuple[float, Dict[str, float]]:
    """Execute one training epoch."""
    model.train()
    total_loss = 0.0
    class_loss_accum = {aff: 0.0 for aff in AFFORDANCE_CLASSES}
    total_batches = len(dataloader)

    for batch in dataloader:
        points = batch["points"].to(device)  # (B, N, 3)
        targets = batch["affordances"].to(device)  # (B, N, 18)

        optimizer.zero_grad()
        out = model(points)
        preds = out["pred_heatmaps"]

        loss, class_losses = criterion(preds, targets)
        loss.backward()

        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        optimizer.step()

        total_loss += loss.item()
        for aff, val in class_losses.items():
            class_loss_accum[aff] += val

    avg_loss = total_loss / max(1, total_batches)
    avg_class_losses = {aff: v / max(1, total_batches) for aff, v in class_loss_accum.items()}
    return avg_loss, avg_class_losses


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: AffordanceLoss,
    device: torch.device,
) -> Tuple[Dict[str, float], Dict[str, float], int]:
    """Execute validation evaluation over full split."""
    model.eval()
    total_loss = 0.0
    total_mae = 0.0
    total_rmse = 0.0
    class_loss_accum = {aff: 0.0 for aff in AFFORDANCE_CLASSES}
    total_batches = len(dataloader)
    total_shapes = 0

    for batch in dataloader:
        points = batch["points"].to(device)
        targets = batch["affordances"].to(device)
        B = points.shape[0]
        total_shapes += B

        out = model(points)
        preds = out["pred_heatmaps"]

        loss, class_losses = criterion(preds, targets)
        metrics = compute_metrics(preds, targets)

        total_loss += loss.item()
        total_mae += metrics["mae"]
        total_rmse += metrics["rmse"]
        for aff, val in class_losses.items():
            class_loss_accum[aff] += val

    avg_metrics = {
        "val_mse": total_loss / max(1, total_batches),
        "val_mae": total_mae / max(1, total_batches),
        "val_rmse": total_rmse / max(1, total_batches),
    }
    avg_class_losses = {aff: v / max(1, total_batches) for aff, v in class_loss_accum.items()}
    return avg_metrics, avg_class_losses, total_shapes


def main():
    parser = argparse.ArgumentParser(description="CMAD PointNet++ Teacher Training")
    parser.add_argument("--config", type=str, default="configs/teacher_train.yaml", help="Path to YAML config")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    # Load configuration
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    exp_name = cfg.get("experiment_name", "teacher_run")
    t_cfg = cfg["training"]
    d_cfg = cfg["dataset"]
    m_cfg = cfg["model"]
    h_cfg = cfg["hardware"]

    # Initialize Logger and Tracker
    log_dir = Path(t_cfg.get("log_dir", "outputs/teacher_training"))
    logger = setup_logger(name="cmad.train", log_dir=log_dir / exp_name)
    logger.info("Initializing CMAD Teacher Training: %s", exp_name)
    logger.info("Config:\n%s", yaml.dump(cfg, default_flow_style=False))

    tracker = ExperimentTracker(log_dir=log_dir, experiment_name=exp_name)
    tracker.log_config(cfg)

    # Set seed
    set_seed(t_cfg.get("seed", 42))

    # Device selection
    device = get_device(h_cfg.get("device", "auto"))
    logger.info("Active training device: %s", device)

    # Build Datasets
    logger.info("Loading training and validation datasets...")
    max_train = t_cfg.get("max_train_samples", None)
    max_val = t_cfg.get("max_val_samples", None)

    train_dataset = CMADDatasetAdapter(
        pkl_path=d_cfg["full_shape_train_path"],
        manifest_path=d_cfg.get("train_manifest", None),
        num_points=d_cfg.get("num_points", 2048),
        render_2d=False,
        max_samples=max_train,
    )

    val_dataset = CMADDatasetAdapter(
        pkl_path=d_cfg["full_shape_val_path"],
        manifest_path=d_cfg.get("val_manifest", None),
        num_points=d_cfg.get("num_points", 2048),
        render_2d=False,
        max_samples=max_val,
    )

    batch_size = t_cfg.get("batch_size", 4)
    eval_batch_size = t_cfg.get("eval_batch_size", 8)
    num_workers = h_cfg.get("num_workers", 0)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )

    logger.info("DataLoaders ready: Train=%d shapes (%d batches), Val=%d shapes (%d batches)",
                len(train_dataset), len(train_loader), len(val_dataset), len(val_loader))

    # Initialize Teacher Model
    model = PointNet2AffordanceTeacher(
        in_channels=m_cfg.get("in_channels", 3),
        num_classes=m_cfg.get("num_classes", 18),
        feature_dim=m_cfg.get("feature_dim", 128),
        dropout=m_cfg.get("dropout", 0.5),
    ).to(device)

    param_count = model.count_parameters()
    logger.info("Initialized PointNet2AffordanceTeacher with %s trainable parameters", f"{param_count:,}")

    # Loss and Optimizer
    criterion = AffordanceLoss(loss_type=cfg.get("loss", {}).get("loss_type", "mse"))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(t_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(t_cfg.get("weight_decay", 1e-4)),
    )

    epochs = t_cfg.get("epochs", 100)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=float(t_cfg.get("min_lr", 1e-5))
    )

    checkpoint_dir = Path(t_cfg.get("checkpoint_dir", "checkpoints/teacher"))
    ckpt_mgr = CheckpointManager(checkpoint_dir=checkpoint_dir, max_to_keep=3, mode="min")

    # Early stopping state
    patience = t_cfg.get("early_stopping_patience", 15)
    best_val_loss = float("inf")
    patience_counter = 0
    start_epoch = 1

    # Checkpoint recovery
    resume_path = args.resume or t_cfg.get("resume_checkpoint", None)
    if resume_path:
        r_p = Path(resume_path)
        if r_p.is_file():
            logger.info("Resuming training from checkpoint: %s", r_p)
            ckpt_data = torch.load(r_p, map_location=device, weights_only=True)
            model.load_state_dict(ckpt_data["model_state_dict"])
            if "optimizer_state_dict" in ckpt_data:
                optimizer.load_state_dict(ckpt_data["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt_data:
                scheduler.load_state_dict(ckpt_data["scheduler_state_dict"])
            start_epoch = ckpt_data.get("epoch", 0) + 1
            if "val_metrics" in ckpt_data and "val_mse" in ckpt_data["val_metrics"]:
                best_val_loss = ckpt_data["val_metrics"]["val_mse"]
            logger.info("Successfully recovered checkpoint state! Resuming from Epoch %d (Best Val MSE: %.5f)",
                        start_epoch, best_val_loss)
        else:
            logger.warning("Checkpoint path specified (%s) does not exist. Starting from scratch.", resume_path)

    start_training_time = time.time()
    logger.info("Beginning training loop from epoch %d to %d...", start_epoch, epochs)

    for epoch in range(start_epoch, epochs + 1):
        t_epoch_start = time.time()

        train_loss, train_class_losses = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            max_grad_norm=float(t_cfg.get("max_grad_norm", 1.0)),
        )

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        val_metrics, val_class_losses, evaluated_shapes = evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )

        epoch_duration = round(time.time() - t_epoch_start, 2)
        mem_info = get_memory_info(device)

        logger.info(
            "Epoch [%d/%d] (%.1fs) | Train Loss: %.5f | Val MSE: %.5f | Val MAE: %.5f | LR: %.6f | Mem: %s",
            epoch, epochs, epoch_duration, train_loss, val_metrics["val_mse"], val_metrics["val_mae"], current_lr, mem_info
        )

        # Log metrics to tracker
        step_metrics = {
            "train_loss": train_loss,
            "val_mse": val_metrics["val_mse"],
            "val_mae": val_metrics["val_mae"],
            "val_rmse": val_metrics["val_rmse"],
            "learning_rate": current_lr,
            "epoch_duration_sec": epoch_duration,
            "evaluated_shapes": evaluated_shapes,
            "memory": mem_info,
            "per_class_val_mse": val_class_losses,
        }
        tracker.log_metrics(epoch=epoch, metrics=step_metrics)

        # Checkpointing
        state_dict = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "val_metrics": val_metrics,
            "val_class_losses": val_class_losses,
            "config": cfg,
            "param_count": param_count,
        }

        ckpt_mgr.save(
            state=state_dict,
            epoch=epoch,
            metric=val_metrics["val_mse"],
            prefix="teacher",
        )

        # Early stopping check
        if val_metrics["val_mse"] < best_val_loss:
            best_val_loss = val_metrics["val_mse"]
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info("Early stopping triggered after %d epochs without improvement.", epoch)
                break

    total_training_duration = round(time.time() - start_training_time, 2)
    summary = {
        "experiment_name": exp_name,
        "epochs_completed": epoch,
        "best_val_mse": best_val_loss,
        "total_training_time_sec": total_training_duration,
        "device": str(device),
        "param_count": param_count,
    }
    tracker.save_summary(summary)
    logger.info("Training completed in %.1f seconds. Summary:\n%s", total_training_duration, json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

