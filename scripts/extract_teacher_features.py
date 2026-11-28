"""Script: Extract and cache PointNet++ teacher features for all dataset splits.

Usage:
    python scripts/extract_teacher_features.py \\
        --checkpoint checkpoints/teacher/optimized/best_model.pt \\
        --splits train val test \\
        --batch_size 16 \\
        --output_dir outputs/feature_cache

    # Smoke test (10 shapes from val only):
    python scripts/extract_teacher_features.py --smoke_test

The test split is included here because feature extraction is read-only inference
(no labels are used for optimization). Test labels remain untouched until Phase 8.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch

# ── allow running from project root without installing ──────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))

from cmad.data.feature_extractor import (
    TeacherFeatureExtractor,
    describe_cache,
    load_cached_features,
)
from cmad.utils.device import get_device, set_seed
from cmad.utils.logging import setup_logging

# ── constants ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent

SPLIT_CONFIGS = {
    "train": {
        "pkl": "data/full-shape/full_shape_train_data.pkl",
        "manifest": "manifests/train_manifest.json",
    },
    "val": {
        "pkl": "data/full-shape/full_shape_val_data.pkl",
        "manifest": "manifests/val_manifest.json",
    },
    "test": {
        "pkl": "data/full-shape/full_shape_val_data.pkl",   # test shapes from val pkl
        "manifest": "manifests/test_manifest.json",
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CMAD Phase 5: Teacher Feature Extraction")
    p.add_argument(
        "--checkpoint",
        default="checkpoints/teacher/optimized/best_model.pt",
        help="Path to best teacher checkpoint",
    )
    p.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "val", "test"],
        default=["train", "val", "test"],
        help="Dataset splits to extract",
    )
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_points", type=int, default=2048)
    p.add_argument("--output_dir", default="outputs/feature_cache")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    p.add_argument("--resume", action="store_true", help="Skip already-cached shapes")
    p.add_argument("--smoke_test", action="store_true", help="Extract 10 val shapes only")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(level="INFO")
    set_seed(args.seed)

    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device(args.device)
    ckpt_path = PROJECT_ROOT / args.checkpoint

    extractor = TeacherFeatureExtractor(
        checkpoint_path=ckpt_path,
        device=device,
        batch_size=args.batch_size,
    )

    splits = ["val"] if args.smoke_test else args.splits

    total_start = time.perf_counter()
    summary = {}

    for split in splits:
        cfg = SPLIT_CONFIGS[split]
        pkl_path = PROJECT_ROOT / cfg["pkl"]
        manifest_path = PROJECT_ROOT / cfg["manifest"]

        logging.getLogger().info("=" * 60)
        logging.getLogger().info("Extracting split: %s", split)
        logging.getLogger().info("  PKL:      %s", pkl_path)
        logging.getLogger().info("  Manifest: %s", manifest_path)

        cache_file = output_dir / f"{split}_features.pt"
        resume_data = None
        if args.resume and cache_file.is_file():
            resume_data = load_cached_features(output_dir, split)

        if args.smoke_test:
            # Build a small dataset restricted to first 10 shapes
            from cmad.data.adapter import CMADDatasetAdapter
            import json as _json

            full_ds = CMADDatasetAdapter(
                pkl_path=pkl_path,
                manifest_path=manifest_path,
                num_points=args.num_points,
                render_2d=False,
                deterministic_sampling=True,
                max_samples=10,
            )
            # Build a temporary mini-manifest
            mini_manifest = {
                "split": split,
                "samples": [{"shape_id": full_ds.data[i]["shape_id"]} for i in range(len(full_ds.data))],
            }
            mini_manifest_path = output_dir / f"_smoke_{split}_manifest.json"
            with open(mini_manifest_path, "w") as f:
                _json.dump(mini_manifest, f)
            manifest_path = mini_manifest_path

        t0 = time.perf_counter()
        features = extractor.extract_split(
            pkl_path=pkl_path,
            manifest_path=manifest_path,
            num_points=args.num_points,
            resume=resume_data,
        )
        elapsed = time.perf_counter() - t0

        # Save cache
        torch.save(features, cache_file)
        logging.getLogger().info(
            "Saved %d feature dicts to %s (%.1f s)", len(features), cache_file, elapsed
        )

        # Describe
        stats = describe_cache(features)
        summary[split] = {
            "n_shapes": stats["n_shapes"],
            "elapsed_s": round(elapsed, 2),
            "any_nan": stats["any_nan"],
            "per_class_gt_mean": stats["per_class_gt_mean"],
        }

        logging.getLogger().info("  n_shapes:    %d", stats["n_shapes"])
        logging.getLogger().info("  any_nan:     %s", stats["any_nan"])
        logging.getLogger().info(
            "  point_features shape: %s", stats["point_features_shape"]
        )
        logging.getLogger().info(
            "  global_feature shape: %s", stats["global_feature_shape"]
        )

        if stats["any_nan"]:
            logging.getLogger().error("NaN detected in extracted features! Check teacher checkpoint.")
            sys.exit(1)

    total_elapsed = time.perf_counter() - total_start
    summary_path = output_dir / "extraction_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    logging.getLogger().info("=" * 60)
    logging.getLogger().info("Feature extraction complete (total %.1f s)", total_elapsed)
    logging.getLogger().info("Summary written to: %s", summary_path)


if __name__ == "__main__":
    main()

