"""Script: Evaluate teacher and student models on the test split.

This is Phase 8 — the FIRST time the test set (456 shapes) is used for inference.
The script does NOT use test labels for any parameter update.

Usage:
    python scripts/evaluate.py \\
        --teacher_checkpoint checkpoints/teacher/optimized/best_model.pt \\
        --student_checkpoint checkpoints/student/best_model.pt \\
        --output_dir outputs/evaluation

Outputs:
    outputs/evaluation/
        results.json         — full per-class metrics for teacher + student
        comparison_table.txt — human-readable summary table
        teacher_vs_student.png — bar chart comparison (if matplotlib available)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))

from cmad.common.constants import AFFORDANCE_CLASSES
from cmad.data.adapter import CMADDatasetAdapter
from cmad.models.pointnet2.teacher import PointNet2AffordanceTeacher
from cmad.models.student import CMADStudent
from cmad.utils.device import get_device, set_seed
from cmad.utils.logging import setup_logging

PROJECT_ROOT = Path(__file__).parent.parent
logger = logging.getLogger("cmad.evaluate")


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation helpers
# ──────────────────────────────────────────────────────────────────────────────

def compute_metrics(preds: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    """Compute MSE, MAE, RMSE for overall and per-class."""
    mse  = F.mse_loss(preds, targets).item()
    mae  = torch.mean(torch.abs(preds - targets)).item()
    rmse = mse ** 0.5

    per_class: Dict[str, float] = {}
    for i, name in enumerate(AFFORDANCE_CLASSES):
        per_class[name] = F.mse_loss(preds[..., i], targets[..., i]).item()

    return {"mse": mse, "mae": mae, "rmse": rmse, "per_class_mse": per_class}


# ──────────────────────────────────────────────────────────────────────────────
# Teacher evaluation
# ──────────────────────────────────────────────────────────────────────────────

@torch.inference_mode()
def evaluate_teacher(
    model: PointNet2AffordanceTeacher,
    dataset: CMADDatasetAdapter,
    batch_size: int,
    device: torch.device,
) -> Tuple[Dict, float]:
    model.eval()

    def collate(batch):
        points = torch.stack([b["points"] for b in batch])
        aff    = torch.stack([b["affordances"] for b in batch])
        return points, aff

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate)

    all_preds, all_gt = [], []
    t0 = time.perf_counter()
    for points, aff in loader:
        points = points.to(device)
        out = model(points)
        all_preds.append(out["pred_heatmaps"].cpu())
        all_gt.append(aff)

    elapsed = time.perf_counter() - t0
    preds = torch.cat(all_preds, dim=0)
    gt    = torch.cat(all_gt,    dim=0)
    return compute_metrics(preds, gt), elapsed


# ──────────────────────────────────────────────────────────────────────────────
# Student evaluation
# ──────────────────────────────────────────────────────────────────────────────

@torch.inference_mode()
def evaluate_student(
    model: CMADStudent,
    dataset: CMADDatasetAdapter,
    batch_size: int,
    device: torch.device,
) -> Tuple[Dict, float]:
    model.eval()

    def collate(batch):
        depth   = torch.stack([b["rendered_depth"] for b in batch])
        pxc     = torch.stack([b["pixel_coords"] for b in batch])
        sem     = torch.stack([b["semantic_class_idx"] for b in batch])
        aff     = torch.stack([b["affordances"] for b in batch])
        return depth, pxc, sem, aff

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate)

    all_preds, all_gt = [], []
    t0 = time.perf_counter()
    for depth, pxc, sem, aff in loader:
        depth = depth.to(device)
        pxc   = pxc.to(device)
        sem   = sem.to(device)
        out = model(depth, pxc, sem)
        all_preds.append(out["pred_heatmaps"].cpu())
        all_gt.append(aff)

    elapsed = time.perf_counter() - t0
    preds = torch.cat(all_preds, dim=0)
    gt    = torch.cat(all_gt,    dim=0)
    return compute_metrics(preds, gt), elapsed


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CMAD Phase 8: Evaluation on Test Split")
    p.add_argument("--teacher_checkpoint",
                   default="checkpoints/teacher/optimized/best_model.pt")
    p.add_argument("--student_checkpoint",
                   default="checkpoints/student/best_model.pt",
                   help="Set to 'none' to skip student evaluation")
    p.add_argument("--split", choices=["val", "test"], default="test",
                   help="Which split to evaluate (default: test)")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_samples", type=int, default=None,
                   help="Maximum number of samples to evaluate (e.g. 100 for fast eval)")
    p.add_argument("--device", default="auto")
    p.add_argument("--output_dir", default="outputs/evaluation")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(level="INFO")
    set_seed(args.seed)

    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)

    # ── Dataset setup ───────────────────────────────────────────────────────
    if args.split == "test":
        pkl_path      = PROJECT_ROOT / "data/full-shape/full_shape_val_data.pkl"
        manifest_path = PROJECT_ROOT / "manifests/test_manifest.json"
        logger.info("⚠️  FIRST TIME TOUCHING TEST SPLIT (456 shapes) — evaluation only")
    else:
        pkl_path      = PROJECT_ROOT / "data/full-shape/full_shape_val_data.pkl"
        manifest_path = PROJECT_ROOT / "manifests/val_manifest.json"

    # Teacher dataset (3D only)
    teacher_ds = CMADDatasetAdapter(
        pkl_path=pkl_path, manifest_path=manifest_path,
        num_points=2048, render_2d=False, deterministic_sampling=True,
        max_samples=args.max_samples,
    )
    # Student dataset (with 2D rendering)
    student_ds = CMADDatasetAdapter(
        pkl_path=pkl_path, manifest_path=manifest_path,
        num_points=2048, render_2d=True, deterministic_sampling=True,
        max_samples=args.max_samples,
    )
    n = len(teacher_ds)
    logger.info("Evaluating on %d shapes from '%s' split (max_samples=%s).", n, args.split, args.max_samples)

    # Verify identical sample IDs
    teacher_ids = [s["shape_id"] for s in teacher_ds.data]
    student_ids = [s["shape_id"] for s in student_ds.data]
    assert teacher_ids == student_ids, "Teacher and student evaluated samples do not match!"

    results: Dict = {
        "split": args.split,
        "n_shapes": n,
        "max_samples_requested": args.max_samples,
        "sample_ids": teacher_ids,
    }

    # ── Teacher evaluation ───────────────────────────────────────────────────
    logger.info("Loading teacher: %s", args.teacher_checkpoint)
    t_ckpt = torch.load(
        PROJECT_ROOT / args.teacher_checkpoint, map_location="cpu", weights_only=True
    )
    mc = t_ckpt.get("model_config", {})
    teacher = PointNet2AffordanceTeacher(
        in_channels=mc.get("in_channels", 3),
        num_classes=mc.get("num_classes", 18),
        feature_dim=mc.get("feature_dim", 128),
        dropout=0.0,
    )
    teacher.load_state_dict(t_ckpt["model_state_dict"])
    teacher.to(device)
    teacher_params = sum(p.numel() for p in teacher.parameters())

    logger.info("Running teacher evaluation ...")
    teacher_metrics, teacher_latency = evaluate_teacher(
        teacher, teacher_ds, args.batch_size, device
    )
    results["teacher"] = {
        **teacher_metrics,
        "params": teacher_params,
        "latency_s": round(teacher_latency, 2),
        "per_shape_ms": round(teacher_latency / n * 1000, 2),
        "checkpoint_epoch": t_ckpt.get("epoch", "?"),
    }
    logger.info(
        "Teacher: MSE=%.6f  MAE=%.5f  RMSE=%.6f  (%.1f ms/shape)",
        teacher_metrics["mse"], teacher_metrics["mae"], teacher_metrics["rmse"],
        teacher_latency / n * 1000,
    )

    # ── Student evaluation ───────────────────────────────────────────────────
    student_ckpt_path = PROJECT_ROOT / args.student_checkpoint
    if args.student_checkpoint.lower() != "none" and not student_ckpt_path.is_file():
        # Check smoke test checkpoint as fallback
        fallback = PROJECT_ROOT / "checkpoints/student/smoke_test/best_model.pt"
        if fallback.is_file():
            logger.info("Default student checkpoint not found; falling back to: %s", fallback)
            student_ckpt_path = fallback

    if args.student_checkpoint.lower() != "none" and student_ckpt_path.is_file():
        logger.info("Loading student: %s", args.student_checkpoint)
        s_ckpt = torch.load(student_ckpt_path, map_location="cpu", weights_only=True)
        student = CMADStudent(num_affordances=18, num_semantic_classes=23, image_size=224)
        student.load_state_dict(s_ckpt["model_state_dict"])
        student.to(device)
        student_params = student.count_parameters()

        logger.info("Running student evaluation ...")
        student_metrics, student_latency = evaluate_student(
            student, student_ds, args.batch_size, device
        )
        results["student"] = {
            **student_metrics,
            "params": student_params,
            "latency_s": round(student_latency, 2),
            "per_shape_ms": round(student_latency / n * 1000, 2),
            "checkpoint_epoch": s_ckpt.get("epoch", "?"),
        }
        logger.info(
            "Student: MSE=%.6f  MAE=%.5f  RMSE=%.6f  (%.1f ms/shape)",
            student_metrics["mse"], student_metrics["mae"], student_metrics["rmse"],
            student_latency / n * 1000,
        )
        param_ratio = teacher_params / student_params
        logger.info("Parameter ratio teacher/student: %.1f×", param_ratio)
        results["param_ratio"] = round(param_ratio, 2)
    else:
        logger.info("No student checkpoint found at %s — skipping student eval.", student_ckpt_path)
        results["student"] = None

    # ── Save results ─────────────────────────────────────────────────────────
    results_path = output_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved to: %s", results_path)

    # ── Print comparison table ───────────────────────────────────────────────
    _print_table(results, output_dir)
    _plot_comparison(results, output_dir)


def _print_table(results: Dict, output_dir: Path) -> None:
    lines = []
    lines.append("=" * 68)
    lines.append(f"  CMAD Evaluation — Split: {results['split']} ({results['n_shapes']} shapes)")
    lines.append("=" * 68)
    lines.append(f"{'Model':<18} {'MSE':>10} {'MAE':>10} {'RMSE':>10} {'Params':>10}")
    lines.append("-" * 68)

    t = results.get("teacher")
    if t:
        lines.append(
            f"{'Teacher (PN++)':<18} {t['mse']:>10.6f} {t['mae']:>10.5f} {t['rmse']:>10.6f} {t['params']:>10,}"
        )

    s = results.get("student")
    if s:
        lines.append(
            f"{'Student (2D)':<18} {s['mse']:>10.6f} {s['mae']:>10.5f} {s['rmse']:>10.6f} {s['params']:>10,}"
        )
        if t:
            gap_mse = ((s["mse"] - t["mse"]) / t["mse"]) * 100
            lines.append(f"\n  Relative MSE gap (student vs teacher): {gap_mse:+.1f}%")
            lines.append(f"  Parameter ratio: {results.get('param_ratio', '?')}×")
            lines.append(f"  Teacher latency: {t['latency_s']:.1f}s total  ({t['per_shape_ms']:.1f} ms/shape)")
            lines.append(f"  Student latency: {s['latency_s']:.1f}s total  ({s['per_shape_ms']:.1f} ms/shape)")

    lines.append("=" * 68)

    text = "\n".join(lines)
    print(text)
    table_path = output_dir / "comparison_table.txt"
    table_path.write_text(text)
    logger.info("Comparison table saved to: %s", table_path)


def _plot_comparison(results: Dict, output_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        t = results.get("teacher")
        s = results.get("student")
        if not t:
            return

        aff_names = AFFORDANCE_CLASSES
        t_pc = [t["per_class_mse"][n] for n in aff_names]

        fig, ax = plt.subplots(figsize=(14, 5))
        x = np.arange(len(aff_names))
        width = 0.35 if s else 0.6

        ax.bar(x - width / 2 if s else x, t_pc, width, label="Teacher (PN++)", color="#2196F3", alpha=0.85)
        if s:
            s_pc = [s["per_class_mse"][n] for n in aff_names]
            ax.bar(x + width / 2, s_pc, width, label="Student (2D)", color="#FF5722", alpha=0.85)

        ax.set_xlabel("Affordance Class")
        ax.set_ylabel("Per-class Val MSE")
        ax.set_title(f"CMAD Teacher vs Student — Per-class MSE ({results['split']} split)")
        ax.set_xticks(x)
        ax.set_xticklabels(aff_names, rotation=45, ha="right", fontsize=9)
        ax.legend()
        ax.grid(axis="y", alpha=0.4)
        plt.tight_layout()

        plot_path = output_dir / "teacher_vs_student.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        logger.info("Comparison plot saved to: %s", plot_path)
    except Exception as e:
        logger.warning("Could not create plot: %s", e)


if __name__ == "__main__":
    main()

