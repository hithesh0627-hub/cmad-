"""Script: Visualize teacher vs student affordance predictions on a point cloud.

Usage:
    python scripts/visualize_predictions.py --shape_idx 0 --split val
    python scripts/visualize_predictions.py --shape_idx 5 --affordance grasp

Saves:
    outputs/visualizations/shape_{idx}_{affordance}.png
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from cmad.common.constants import AFFORDANCE_CLASSES, AFFORDANCE_TO_IDX
from cmad.data.adapter import CMADDatasetAdapter
from cmad.models.pointnet2.teacher import PointNet2AffordanceTeacher
from cmad.models.student import CMADStudent
from cmad.utils.device import get_device
from cmad.utils.logging import setup_logging

PROJECT_ROOT = Path(__file__).parent.parent
logger = logging.getLogger("cmad.visualize")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CMAD Phase 9: Affordance Visualization")
    p.add_argument("--shape_idx", type=int, default=0)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--affordance", default=None,
                   help="Affordance name to visualize (default: all 18)")
    p.add_argument("--teacher_checkpoint",
                   default="checkpoints/teacher/optimized/best_model.pt")
    p.add_argument("--student_checkpoint",
                   default="checkpoints/student/best_model.pt")
    p.add_argument("--output_dir", default="outputs/visualizations")
    p.add_argument("--device", default="auto")
    return p.parse_args()


@torch.inference_mode()
def run_teacher(model, points_tensor, device):
    model.eval()
    pts = points_tensor.unsqueeze(0).to(device)   # (1, N, 3)
    out = model(pts)
    return out["pred_heatmaps"][0].cpu().numpy()  # (N, 18)


@torch.inference_mode()
def run_student(model, depth_map, pixel_coords, semantic_cls, device):
    model.eval()
    d  = depth_map.unsqueeze(0).to(device)
    px = pixel_coords.unsqueeze(0).to(device)
    sc = semantic_cls.unsqueeze(0).to(device)
    out = model(d, px, sc)
    return out["pred_heatmaps"][0].cpu().numpy()  # (N, 18)


def scatter_affordance(ax, coords, values, title, cmap="plasma"):
    """Render a 3D scatter coloured by affordance value."""
    ax.set_title(title, fontsize=9)
    sc = ax.scatter(
        coords[:, 0], coords[:, 2],   # x, z  (top-down view)
        c=values, cmap=cmap, s=1.5, vmin=0, vmax=1,
    )
    ax.axis("off")
    return sc


def main() -> None:
    args = parse_args()
    setup_logging(level="INFO")

    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)

    # ── Dataset ──────────────────────────────────────────────────────────────
    if args.split == "test":
        pkl = PROJECT_ROOT / "data/full-shape/full_shape_val_data.pkl"
        manifest = PROJECT_ROOT / "manifests/test_manifest.json"
    else:
        pkl = PROJECT_ROOT / "data/full-shape/full_shape_val_data.pkl"
        manifest = PROJECT_ROOT / "manifests/val_manifest.json"

    ds = CMADDatasetAdapter(
        pkl_path=pkl, manifest_path=manifest, num_points=2048,
        render_2d=True, deterministic_sampling=True,
    )
    item = ds[args.shape_idx]
    sid = item["shape_id"]
    logger.info("Visualizing shape: %s", sid)

    pts_np   = item["points"].numpy()         # (N, 3)
    gt_np    = item["affordances"].numpy()    # (N, 18)

    # ── Teacher predictions ───────────────────────────────────────────────────
    teacher_ckpt = PROJECT_ROOT / args.teacher_checkpoint
    teacher_preds = None
    if teacher_ckpt.is_file():
        t_ckpt = torch.load(teacher_ckpt, map_location="cpu", weights_only=True)
        mc = t_ckpt.get("model_config", {})
        teacher = PointNet2AffordanceTeacher(
            in_channels=mc.get("in_channels", 3),
            num_classes=mc.get("num_classes", 18),
            feature_dim=mc.get("feature_dim", 128), dropout=0.0,
        )
        teacher.load_state_dict(t_ckpt["model_state_dict"])
        teacher.to(device)
        teacher_preds = run_teacher(teacher, item["points"], device)
        logger.info("Teacher predictions obtained.")
    else:
        logger.warning("Teacher checkpoint not found — skipping teacher.")

    # ── Student predictions ───────────────────────────────────────────────────
    student_ckpt = PROJECT_ROOT / args.student_checkpoint
    if not student_ckpt.is_file():
        fallback = PROJECT_ROOT / "checkpoints/student/smoke_test/best_model.pt"
        if fallback.is_file():
            logger.info("Student checkpoint not found; using fallback: %s", fallback)
            student_ckpt = fallback

    student_preds = None
    if student_ckpt.is_file():
        s_ckpt = torch.load(student_ckpt, map_location="cpu", weights_only=True)
        smc = s_ckpt.get("model_config", {})
        student = CMADStudent(
            num_affordances=smc.get("num_affordances", 18),
            num_semantic_classes=smc.get("num_semantic_classes", 23),
            image_size=smc.get("image_size", 224),
            base_channels=smc.get("base_channels", 32),
            query_dim=smc.get("query_dim", 128),
            global_dim=smc.get("global_dim", 1024),
        )
        student.load_state_dict(s_ckpt["model_state_dict"])
        student.to(device)
        student_preds = run_student(
            student, item["rendered_depth"], item["pixel_coords"],
            item["semantic_class_idx"], device,
        )
        logger.info("Student predictions obtained.")
    else:
        logger.warning("Student checkpoint not found — skipping student.")

    # ── Choose affordances to visualize ──────────────────────────────────────
    if args.affordance:
        if args.affordance not in AFFORDANCE_TO_IDX:
            raise ValueError(f"Unknown affordance '{args.affordance}'. Valid: {AFFORDANCE_CLASSES}")
        aff_indices = [AFFORDANCE_TO_IDX[args.affordance]]
    else:
        aff_indices = list(range(18))

    # ── Render ───────────────────────────────────────────────────────────────
    for aff_idx in aff_indices:
        aff_name = AFFORDANCE_CLASSES[aff_idx]
        cols = 1 + sum([1, teacher_preds is not None, student_preds is not None])

        fig, axes = plt.subplots(1, cols, figsize=(4.5 * cols, 4))
        if cols == 1:
            axes = [axes]

        ax_i = 0
        # Panel 1: Input Point Cloud Geometry
        scatter_affordance(
            axes[ax_i], pts_np, pts_np[:, 1] - pts_np[:, 1].min(),
            f"Input Point Cloud\n({item['semantic_class']})",
            cmap="viridis",
        )
        ax_i += 1

        # Panel 2: Ground Truth Affordance
        sc_last = scatter_affordance(
            axes[ax_i], pts_np, gt_np[:, aff_idx],
            f"Ground Truth\n{aff_name}"
        )
        ax_i += 1

        # Panel 3: Teacher Prediction
        if teacher_preds is not None:
            sc_last = scatter_affordance(
                axes[ax_i], pts_np, teacher_preds[:, aff_idx],
                f"Teacher (PN++)\n{aff_name}"
            )
            ax_i += 1

        # Panel 4: Student Prediction
        if student_preds is not None:
            sc_last = scatter_affordance(
                axes[ax_i], pts_np, student_preds[:, aff_idx],
                f"Student (2D)\n{aff_name}"
            )
            ax_i += 1

        plt.colorbar(sc_last, ax=axes[-1], fraction=0.046, pad=0.04, label="Affordance [0,1]")
        fig.suptitle(
            f"CMAD Affordance Visualization | shape={sid} | {aff_name}",
            fontsize=10, fontweight="bold",
        )
        plt.tight_layout()

        fname = output_dir / f"shape{args.shape_idx:04d}_{aff_name}.png"
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved: %s", fname)

    logger.info("Visualization complete. Files in: %s", output_dir)


if __name__ == "__main__":
    main()

