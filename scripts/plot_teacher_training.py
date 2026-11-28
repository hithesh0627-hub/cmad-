#!/usr/bin/env python3
"""Generate visualization plots from teacher training metrics JSONL."""

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt


def plot_metrics(metrics_jsonl: str | Path, output_dir: str | Path):
    metrics_path = Path(metrics_jsonl)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    with open(metrics_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line.strip()))

    if not records:
        print("No records found in", metrics_path)
        return

    epochs = [r["epoch"] for r in records]
    train_loss = [r["train_loss"] for r in records]
    val_mse = [r["val_mse"] for r in records]
    val_mae = [r["val_mae"] for r in records]
    val_rmse = [r["val_rmse"] for r in records]

    # Plot 1: Loss curves (Train Loss vs Val MSE)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss, label="Train MSE", color="#2563eb", marker="o", linewidth=2)
    plt.plot(epochs, val_mse, label="Val MSE", color="#dc2626", marker="s", linewidth=2)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("MSE Loss", fontsize=12)
    plt.title("PointNet++ Teacher Training and Validation Loss", fontsize=14, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=11)
    plt.tight_layout()
    loss_plot_path = out_dir / "loss_curves.png"
    plt.savefig(loss_plot_path, dpi=200)
    plt.close()
    print("Saved loss plot to:", loss_plot_path)

    # Plot 2: Validation MAE & RMSE
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, val_mae, label="Val MAE", color="#059669", marker="^", linewidth=2)
    plt.plot(epochs, val_rmse, label="Val RMSE", color="#d97706", marker="d", linewidth=2)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Error", fontsize=12)
    plt.title("PointNet++ Teacher Validation Errors (MAE & RMSE)", fontsize=14, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=11)
    plt.tight_layout()
    metrics_plot_path = out_dir / "val_mae_rmse.png"
    plt.savefig(metrics_plot_path, dpi=200)
    plt.close()
    print("Saved MAE/RMSE plot to:", metrics_plot_path)

    # Plot 3: Final Epoch Per-Class Val MSE Bar Chart
    final_record = records[-1]
    if "per_class_val_mse" in final_record:
        per_class = final_record["per_class_val_mse"]
        classes = list(per_class.keys())
        losses = [per_class[c] for c in classes]

        plt.figure(figsize=(12, 6))
        bars = plt.bar(classes, losses, color="#4f46e5", edgecolor="#312e81")
        plt.xlabel("Affordance Class", fontsize=12)
        plt.ylabel("Validation MSE", fontsize=12)
        plt.title(f"Per-Affordance Validation MSE (Epoch {final_record['epoch']})", fontsize=14, fontweight="bold")
        plt.xticks(rotation=45, ha="right", fontsize=10)
        plt.grid(True, axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        per_class_path = out_dir / "per_class_val_mse.png"
        plt.savefig(per_class_path, dpi=200)
        plt.close()
        print("Saved per-class bar chart to:", per_class_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=str, required=True, help="Path to metrics.jsonl")
    parser.add_argument("--output_dir", type=str, default="outputs/teacher_training/plots")
    args = parser.parse_args()
    plot_metrics(args.metrics, args.output_dir)

