"""Demo script: Run student model (or teacher) on a single shape and display predictions.

Usage:
    python scripts/demo.py --shape_idx 0
    python scripts/demo.py --shape_idx 5 --split val --affordance grasp
    python scripts/demo.py --shape_idx 0 --mode teacher

Output: prints per-class affordance predictions to console + saves a PNG.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from cmad.common.constants import AFFORDANCE_CLASSES
from cmad.data.adapter import CMADDatasetAdapter
from cmad.models.pointnet2.teacher import PointNet2AffordanceTeacher
from cmad.models.student import CMADStudent
from cmad.utils.device import get_device
from cmad.utils.logging import setup_logging

PROJECT_ROOT = Path(__file__).parent.parent
logger = logging.getLogger("cmad.demo")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CMAD Demo: Affordance Prediction")
    p.add_argument("--shape_idx", type=int, default=0, help="Index of shape in split")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--mode", choices=["student", "teacher", "both"], default="both")
    p.add_argument("--affordance", default=None, help="Filter output to one affordance")
    p.add_argument("--teacher_checkpoint",
                   default="checkpoints/teacher/optimized/best_model.pt")
    p.add_argument("--student_checkpoint",
                   default="checkpoints/student/best_model.pt")
    p.add_argument("--device", default="auto")
    p.add_argument("--save_png", action="store_true",
                   help="Also save a visualization PNG to outputs/visualizations/")
    return p.parse_args()


def _bar(value: float, width: int = 20) -> str:
    filled = int(round(value * width))
    return "[" + "█" * filled + "░" * (width - filled) + f"] {value:.3f}"


def main() -> None:
    args = parse_args()
    setup_logging(level="WARNING")
    device = get_device(args.device)

    # ── Load shape ────────────────────────────────────────────────────────────
    pkl = PROJECT_ROOT / "data/full-shape/full_shape_val_data.pkl"
    manifest_name = "test_manifest.json" if args.split == "test" else "val_manifest.json"
    manifest = PROJECT_ROOT / "manifests" / manifest_name

    render_2d = args.mode in ("student", "both")
    ds = CMADDatasetAdapter(
        pkl_path=pkl, manifest_path=manifest, num_points=2048,
        render_2d=render_2d, deterministic_sampling=True,
    )

    if args.shape_idx >= len(ds):
        print(f"Error: shape_idx {args.shape_idx} out of range (split has {len(ds)} shapes).")
        sys.exit(1)

    item     = ds[args.shape_idx]
    sid      = item["shape_id"]
    sem_cls  = item["semantic_class"]
    gt_np    = item["affordances"].numpy()   # (N, 18)

    print(f"\n{'=' * 60}")
    print(f"  CMAD Demo — Shape: {sid}  ({sem_cls})")
    print(f"  Split: {args.split}  |  Points: 2048  |  Device: {device}")
    print(f"{'=' * 60}\n")

    teacher_preds = None
    student_preds = None

    # ── Teacher ───────────────────────────────────────────────────────────────
    if args.mode in ("teacher", "both"):
        ckpt_path = PROJECT_ROOT / args.teacher_checkpoint
        if ckpt_path.is_file():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            mc = ckpt.get("model_config", {})
            teacher = PointNet2AffordanceTeacher(
                in_channels=mc.get("in_channels", 3),
                num_classes=mc.get("num_classes", 18),
                feature_dim=mc.get("feature_dim", 128), dropout=0.0,
            )
            teacher.load_state_dict(ckpt["model_state_dict"])
            teacher.to(device).eval()
            with torch.inference_mode():
                pts = item["points"].unsqueeze(0).to(device)
                out = teacher(pts)
                teacher_preds = out["pred_heatmaps"][0].cpu().numpy()  # (N,18) mean over N
        else:
            print(f"  [WARNING] Teacher checkpoint not found: {ckpt_path}")

    # ── Student ───────────────────────────────────────────────────────────────
    if args.mode in ("student", "both"):
        ckpt_path = PROJECT_ROOT / args.student_checkpoint
        if not ckpt_path.is_file():
            fallback = PROJECT_ROOT / "checkpoints/student/smoke_test/best_model.pt"
            if fallback.is_file():
                ckpt_path = fallback

        if ckpt_path.is_file():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            smc = ckpt.get("model_config", {})
            student = CMADStudent(
                num_affordances=smc.get("num_affordances", 18),
                num_semantic_classes=smc.get("num_semantic_classes", 23),
                image_size=smc.get("image_size", 224),
                base_channels=smc.get("base_channels", 32),
                query_dim=smc.get("query_dim", 128),
                global_dim=smc.get("global_dim", 1024),
            )
            student.load_state_dict(ckpt["model_state_dict"])
            student.to(device).eval()
            with torch.inference_mode():
                d  = item["rendered_depth"].unsqueeze(0).to(device)
                px = item["pixel_coords"].unsqueeze(0).to(device)
                sc = item["semantic_class_idx"].unsqueeze(0).to(device)
                out = student(d, px, sc)
                student_preds = out["pred_heatmaps"][0].cpu().numpy()
        else:
            print(f"  [WARNING] Student checkpoint not found: {ckpt_path}")

    # ── Print predictions ─────────────────────────────────────────────────────
    filter_classes = ([args.affordance] if args.affordance else AFFORDANCE_CLASSES)

    # Header
    hdr = f"  {'Affordance':<18} {'Ground Truth':>22}"
    if teacher_preds is not None:
        hdr += f"  {'Teacher (PN++)':>22}"
    if student_preds is not None:
        hdr += f"  {'Student (2D)':>22}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    for i, name in enumerate(AFFORDANCE_CLASSES):
        if name not in filter_classes:
            continue
        gt_mean = float(gt_np[:, i].mean())
        row = f"  {name:<18} {_bar(gt_mean):>22}"
        if teacher_preds is not None:
            t_mean = float(teacher_preds[:, i].mean())
            row += f"  {_bar(t_mean):>22}"
        if student_preds is not None:
            s_mean = float(student_preds[:, i].mean())
            row += f"  {_bar(s_mean):>22}"
        print(row)

    print()

    # ── Optional PNG ─────────────────────────────────────────────────────────
    if args.save_png:
        import subprocess
        aff_arg = f"--affordance {args.affordance}" if args.affordance else ""
        cmd = (
            f"{sys.executable} scripts/visualize_predictions.py "
            f"--shape_idx {args.shape_idx} --split {args.split} {aff_arg} "
            f"--teacher_checkpoint {args.teacher_checkpoint} "
            f"--student_checkpoint {args.student_checkpoint} "
            f"--device {args.device}"
        )
        print(f"  Saving PNG via: {cmd}")
        subprocess.run(cmd.split(), cwd=PROJECT_ROOT)


if __name__ == "__main__":
    main()

