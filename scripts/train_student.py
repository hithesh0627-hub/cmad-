"""Script: Train lightweight student model with knowledge distillation.

Usage:
    python scripts/train_student.py --config configs/student_train.yaml
    python scripts/train_student.py --config configs/student_smoke.yaml  # quick test
    python scripts/train_student.py --config configs/student_train.yaml --resume checkpoints/student/latest.pt

The student consumes:
  - Synthetic depth maps (from cmad.data.transforms projection pipeline)
  - Per-point pixel coordinates (from projection)
  - Semantic class indices
  - Pre-cached teacher features (point_features, global_feature) from Phase 5

Teacher is loaded but kept frozen. All teacher forward passes come from the cache.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))

from cmad.common.constants import AFFORDANCE_CLASSES
from cmad.core.config import load_config
from cmad.data.adapter import CMADDatasetAdapter
from cmad.data.feature_extractor import load_cached_features
from cmad.models.distillation import DistillationLoss
from cmad.models.student import CMADStudent
from cmad.utils.checkpoint import CheckpointManager
from cmad.utils.device import get_device, set_seed
from cmad.utils.logging import setup_logging

PROJECT_ROOT = Path(__file__).parent.parent
logger = logging.getLogger("cmad.train_student")


# ──────────────────────────────────────────────────────────────────────────────
# Cache-indexed dataset wrapper
# ──────────────────────────────────────────────────────────────────────────────

class CachedStudentDataset(torch.utils.data.Dataset):
    """Dataset that pairs 2D rendered projections with pre-cached teacher features."""

    def __init__(
        self,
        pkl_path: str,
        manifest_path: str,
        cache_path: str,
        num_points: int = 2048,
        image_size: int = 224,
        max_samples: int | None = None,
    ):
        self.adapter = CMADDatasetAdapter(
            pkl_path=pkl_path,
            manifest_path=manifest_path,
            num_points=num_points,
            render_2d=True,
            image_size=image_size,
            deterministic_sampling=True,
            max_samples=max_samples,
        )

        # Build lookup: shape_id → cache entry
        cache = load_cached_features(Path(cache_path).parent, Path(cache_path).stem.replace("_features", ""))
        if cache is None:
            raise FileNotFoundError(f"Teacher feature cache not found: {cache_path}")
        self.cache_idx: dict[str, dict] = {item["shape_id"]: item for item in cache}

        # Filter adapter to shapes present in cache
        self.adapter.data = [
            s for s in self.adapter.data if s["shape_id"] in self.cache_idx
        ]
        logger.info(
            "CachedStudentDataset: %d shapes with both 2D projection and teacher cache.",
            len(self.adapter.data),
        )

    def __len__(self) -> int:
        return len(self.adapter.data)

    def __getitem__(self, idx: int) -> dict:
        item = self.adapter[idx]
        sid = item["shape_id"]
        cached = self.cache_idx[sid]

        return {
            "depth_map":        item["rendered_depth"],           # (1, H, W)
            "pixel_coords":     item["pixel_coords"],             # (N, 2)
            "semantic_cls":     item["semantic_class_idx"],       # scalar long
            "gt_affordances":   item["affordances"],              # (N, 18)
            "teacher_spatial":  torch.from_numpy(
                cached["point_features"].astype(np.float32)
            ),                                                    # (N, 128)
            "teacher_global":   torch.from_numpy(
                cached["global_feature"].astype(np.float32)
            ),                                                    # (1024,)
            "shape_id":         sid,
        }


# ──────────────────────────────────────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    model: CMADStudent,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: DistillationLoss,
    device: torch.device,
    epoch: int,
    max_grad_norm: float = 1.0,
) -> dict:
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        depth_map    = batch["depth_map"].to(device)        # (B, 1, H, W)
        pixel_coords = batch["pixel_coords"].to(device)     # (B, N, 2)
        semantic_cls = batch["semantic_cls"].to(device)     # (B,)
        gt_aff       = batch["gt_affordances"].to(device)   # (B, N, 18)
        t_spatial    = batch["teacher_spatial"].to(device)  # (B, N, 128)
        t_global     = batch["teacher_global"].to(device)   # (B, 1024)

        optimizer.zero_grad(set_to_none=True)

        out = model(depth_map, pixel_coords, semantic_cls)

        loss, comps = criterion(
            student_heatmaps=out["pred_heatmaps"],
            gt_affordances=gt_aff,
            student_spatial=out["spatial_feat"],
            teacher_spatial=t_spatial,
            student_global=out["pred_global"],
            teacher_global=t_global,
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        total_loss += comps["loss_total"]
        n_batches  += 1

    return {"train_loss": total_loss / max(n_batches, 1)}


@torch.inference_mode()
def evaluate(
    model: CMADStudent,
    loader: DataLoader,
    criterion: DistillationLoss,
    device: torch.device,
) -> dict:
    model.eval()
    total_loss = 0.0
    all_preds, all_gt = [], []
    n_batches = 0

    for batch in loader:
        depth_map    = batch["depth_map"].to(device)
        pixel_coords = batch["pixel_coords"].to(device)
        semantic_cls = batch["semantic_cls"].to(device)
        gt_aff       = batch["gt_affordances"].to(device)
        t_spatial    = batch["teacher_spatial"].to(device)
        t_global     = batch["teacher_global"].to(device)

        out = model(depth_map, pixel_coords, semantic_cls)

        loss, comps = criterion(
            student_heatmaps=out["pred_heatmaps"],
            gt_affordances=gt_aff,
            student_spatial=out["spatial_feat"],
            teacher_spatial=t_spatial,
            student_global=out["pred_global"],
            teacher_global=t_global,
        )

        total_loss += comps["loss_total"]
        all_preds.append(out["pred_heatmaps"].cpu())
        all_gt.append(gt_aff.cpu())
        n_batches += 1

    preds_cat = torch.cat(all_preds, dim=0)   # (total_N_shapes, N_pts, 18)
    gt_cat    = torch.cat(all_gt,    dim=0)

    val_mse = torch.mean((preds_cat - gt_cat) ** 2).item()
    val_mae = torch.mean(torch.abs(preds_cat - gt_cat)).item()

    per_class: dict[str, float] = {}
    for i, name in enumerate(AFFORDANCE_CLASSES):
        per_class[name] = torch.mean((preds_cat[..., i] - gt_cat[..., i]) ** 2).item()

    return {
        "val_loss": total_loss / max(n_batches, 1),
        "val_mse":  val_mse,
        "val_mae":  val_mae,
        "per_class_mse": per_class,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CMAD Phase 7: Student Distillation Training")
    p.add_argument("--config", default="configs/student_train.yaml")
    p.add_argument("--resume", default=None, help="Resume from checkpoint path")
    p.add_argument("--smoke_test", action="store_true", help="Quick 3-epoch test")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(PROJECT_ROOT / args.config)
    setup_logging(level="INFO")
    set_seed(cfg.training.seed)

    device = get_device(cfg.hardware.device)

    # ── Datasets ────────────────────────────────────────────────────────────
    max_s = 10 if args.smoke_test else None

    if args.smoke_test:
        # Smoke test: use val pkl + val cache for both train and val
        # (val_features.pt with 10 shapes from Phase 5 smoke test is enough to verify the pipeline)
        train_ds = CachedStudentDataset(
            pkl_path     = PROJECT_ROOT / cfg.dataset.full_shape_val_path,
            manifest_path= PROJECT_ROOT / "manifests/val_manifest.json",
            cache_path   = PROJECT_ROOT / "outputs/feature_cache/val_features.pt",
            num_points   = cfg.dataset.num_points,
            image_size   = cfg.dataset.image_height,
            max_samples  = max_s,
        )
        val_ds = train_ds   # intentional for smoke — just verifies the full pipeline runs
    else:
        train_ds = CachedStudentDataset(
            pkl_path     = PROJECT_ROOT / cfg.dataset.full_shape_train_path,
            manifest_path= PROJECT_ROOT / "manifests/train_manifest.json",
            cache_path   = PROJECT_ROOT / "outputs/feature_cache/train_features.pt",
            num_points   = cfg.dataset.num_points,
            image_size   = cfg.dataset.image_height,
            max_samples  = max_s,
        )
        val_ds = CachedStudentDataset(
            pkl_path     = PROJECT_ROOT / cfg.dataset.full_shape_val_path,
            manifest_path= PROJECT_ROOT / "manifests/val_manifest.json",
            cache_path   = PROJECT_ROOT / "outputs/feature_cache/val_features.pt",
            num_points   = cfg.dataset.num_points,
            image_size   = cfg.dataset.image_height,
            max_samples  = max_s,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size  = cfg.training.batch_size,
        shuffle     = True,
        num_workers = 0,
        pin_memory  = False,
        drop_last   = True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = cfg.training.eval_batch_size,
        shuffle     = False,
        num_workers = 0,
        pin_memory  = False,
    )

    logger.info("Train batches: %d | Val batches: %d", len(train_loader), len(val_loader))

    # ── Model ───────────────────────────────────────────────────────────────
    student = CMADStudent(
        num_affordances=18,
        num_semantic_classes=23,
        image_size=cfg.dataset.image_height,
    ).to(device)
    logger.info("Student parameters: %d", student.count_parameters())

    # ── Optimizer / Scheduler ───────────────────────────────────────────────
    optimizer = optim.AdamW(
        student.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    n_epochs = 3 if args.smoke_test else cfg.training.epochs
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=getattr(cfg.training, "min_lr", 1e-5)
    )

    # ── Loss ────────────────────────────────────────────────────────────────
    lw = getattr(cfg, "loss", None)
    l1 = getattr(lw, "lambda_affordance", 1.0) if lw else 1.0
    l2 = getattr(lw, "lambda_spatial", 0.5) if lw else 0.5
    l3 = getattr(lw, "lambda_global", 0.5) if lw else 0.5
    criterion = DistillationLoss(l1, l2, l3)

    # ── Checkpointing ───────────────────────────────────────────────────────
    ckpt_dir = PROJECT_ROOT / cfg.training.checkpoint_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_mgr = CheckpointManager(ckpt_dir, max_to_keep=3, mode="min")

    log_dir = PROJECT_ROOT / cfg.training.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = log_dir / "metrics.jsonl"
    best_val_mse = float("inf")
    patience_count = 0
    start_epoch = 1

    # Resume
    resume_path = args.resume or getattr(cfg.training, "resume_checkpoint", None)
    if resume_path and Path(PROJECT_ROOT / resume_path).is_file():
        logger.info("Resuming from: %s", resume_path)
        ckpt = ckpt_mgr.load(PROJECT_ROOT / resume_path)
        student.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val_mse = ckpt.get("metric", float("inf"))
        logger.info("Resumed at epoch %d, best val_mse=%.6f", start_epoch - 1, best_val_mse)

    # ── Training loop ───────────────────────────────────────────────────────
    for epoch in range(start_epoch, n_epochs + 1):
        t0 = time.perf_counter()
        train_metrics = train_one_epoch(
            student, train_loader, optimizer, criterion, device, epoch,
            max_grad_norm=getattr(cfg.training, "max_grad_norm", 1.0),
        )
        val_metrics = evaluate(student, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.perf_counter() - t0

        val_mse = val_metrics["val_mse"]
        is_best = val_mse < best_val_mse
        if is_best:
            best_val_mse = val_mse
            patience_count = 0
        else:
            patience_count += 1

        logger.info(
            "Epoch %d/%d | train_loss=%.5f | val_mse=%.6f | val_mae=%.5f | %.1fs %s",
            epoch, n_epochs,
            train_metrics["train_loss"],
            val_metrics["val_mse"],
            val_metrics["val_mae"],
            elapsed,
            "★ BEST" if is_best else f"(patience {patience_count})",
        )

        state = {
            "epoch": epoch,
            "model_state_dict": student.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metric": val_mse,
            "train_loss": train_metrics["train_loss"],
            "val_mse": val_mse,
            "val_mae": val_metrics["val_mae"],
        }
        ckpt_mgr.save(state, epoch, metric=val_mse, is_best=is_best, prefix="student")

        row = {
            "epoch": epoch, **train_metrics, **{k: v for k, v in val_metrics.items() if k != "per_class_mse"},
            "elapsed_s": round(elapsed, 1),
        }
        with open(metrics_path, "a") as f:
            f.write(json.dumps(row) + "\n")

        patience_limit = getattr(cfg.training, "early_stopping_patience", 5)
        if patience_count >= patience_limit:
            logger.info("Early stopping triggered at epoch %d.", epoch)
            break

    logger.info("Training complete. Best val_mse=%.6f", best_val_mse)


if __name__ == "__main__":
    main()

