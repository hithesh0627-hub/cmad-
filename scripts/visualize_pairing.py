#!/usr/bin/env python3
"""Visualization script for RGB/Depth synthetic projection and 3D affordance heatmaps.

Renders high-quality visual pairing:
1. 3D point cloud projected in perspective with depth.
2. Rendered depth map and projected affordance heatmaps.
3. Multi-affordance comparison on canonical shapes.
"""

import sys
from pathlib import Path

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from PIL import Image, ImageDraw

from cmad.data.adapter import CMADDatasetAdapter
from cmad.common.constants import AFFORDANCE_CLASSES


def render_sample_pair(
    dataset: CMADDatasetAdapter,
    sample_idx: int,
    output_path: str | Path,
):
    item = dataset[sample_idx]
    shape_id = item["shape_id"]
    sem_class = item["semantic_class"]
    points = item["points"].numpy()  # (N, 3)
    affordances = item["affordances"].numpy()  # (N, 18)
    rendered_depth = item["rendered_depth"].numpy()[0]  # (H, W)
    pixel_coords = item["pixel_coords"].numpy()  # (N, 2)

    # Find two most active affordances for this shape
    aff_means = affordances.mean(axis=0)
    top_aff_indices = np.argsort(aff_means)[::-1]
    active_indices = [idx for idx in top_aff_indices if affordances[:, idx].max() > 0.05][:2]
    if len(active_indices) == 0:
        active_indices = [top_aff_indices[0]]

    # 1. Base Depth Image (224x224)
    depth_gray = (rendered_depth * 255.0).astype(np.uint8)
    img_depth = Image.fromarray(depth_gray, mode="L").convert("RGB")
    draw_depth = ImageDraw.Draw(img_depth)
    draw_depth.text((10, 10), f"Synthetic Depth\n({sem_class})", fill=(255, 255, 255))

    panels = [img_depth]

    # 2. Render Affordance Heatmaps
    for aff_idx in active_indices:
        aff_name = AFFORDANCE_CLASSES[aff_idx]
        scores = affordances[:, aff_idx]

        # Draw affordance on dark canvas using projected pixel coordinates
        img_aff = Image.new("RGB", (dataset.image_size, dataset.image_size), (15, 23, 42))
        draw_aff = ImageDraw.Draw(img_aff)

        for (u, v), score in zip(pixel_coords, scores):
            if score > 0.05:
                # Color gradient: yellow (low) to fiery red (high)
                r = 255
                g = int(255 * (1.0 - min(score, 1.0) * 0.85))
                b = int(30 * (1.0 - min(score, 1.0)))
                rad = 3
            else:
                # Slate grey for inactive background points
                r, g, b = 71, 85, 105
                rad = 1
            draw_aff.ellipse([u - rad, v - rad, u + rad, v + rad], fill=(r, g, b))

        draw_aff.text((10, 10), f"Affordance:\n{aff_name}", fill=(240, 240, 240))
        panels.append(img_aff)

    # Combine side-by-side
    w = dataset.image_size * len(panels)
    h = dataset.image_size
    combined = Image.new("RGB", (w, h), (0, 0, 0))
    for i, p in enumerate(panels):
        combined.paste(p, (i * dataset.image_size, 0))

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    combined.save(out_p)
    print(f"Visualization saved to {out_p} (Shape: {shape_id}, Class: {sem_class})")


def main():
    print("Initializing CMAD Dataset Adapter with 2D virtual projection...")
    dataset = CMADDatasetAdapter(
        pkl_path="data/full-shape/full_shape_val_data.pkl",
        num_points=2048,
        render_2d=True,
        image_size=256,
        camera_azimuth=45.0,
        camera_elevation=25.0,
    )

    # Find a Mug sample
    target_idx = 0
    for i, s in enumerate(dataset.data):
        if s["semantic class"] == "Mug":
            target_idx = i
            break

    out_file = "/Users/dhinu/.gemini/antigravity/brain/c7731317-b059-4ce7-b380-9f29f6b5ab45/projected_pairing_visualization.png"
    render_sample_pair(dataset, target_idx, out_file)


if __name__ == "__main__":
    main()

