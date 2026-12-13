"""Comprehensive test-set evaluation and visualization utilities for YOLOv26 models."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

from .config import DATASET_DIR, GESTURE_CLASSES, RUNS_DIR


def evaluate_models(
    model_names: Iterable[str],
    runs_dir: Path = RUNS_DIR,
    data_yaml: Path = DATASET_DIR / "data.yaml",
    imgsz: int = 640,
    device: int | str = 0,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, Path]]:
    """Evaluate trained YOLOv26 checkpoints on the held-out test split."""
    runs_dir = Path(runs_dir)
    eval_rows = []
    per_class_dfs: dict[str, pd.DataFrame] = {}
    eval_dirs: dict[str, Path] = {}

    for run_name in model_names:
        best_pt = runs_dir / run_name / "weights" / "best.pt"
        if not best_pt.exists():
            print(f"Missing weights for {run_name}: {best_pt}")
            continue

        model = YOLO(str(best_pt))
        metrics = model.val(
            data=str(data_yaml),
            split="test",
            imgsz=imgsz,
            device=device,
            project=str(runs_dir),
            name=f"eval_{run_name}",
            exist_ok=True,
            verbose=False,
        )
        eval_dirs[run_name] = Path(metrics.save_dir)

        inf_ms = float(metrics.speed.get("inference", 0.0))
        fps = round(1000.0 / inf_ms, 1) if inf_ms > 0 else 0.0
        size_mb = round(best_pt.stat().st_size / (1024 * 1024), 2)

        eval_rows.append(
            {
                "model": run_name,
                "size_mb": size_mb,
                "precision": round(float(metrics.box.mp), 4),
                "recall": round(float(metrics.box.mr), 4),
                "mAP50": round(float(metrics.box.map50), 4),
                "mAP50_95": round(float(metrics.box.map), 4),
                "inference_ms": round(inf_ms, 2),
                "fps": fps,
            }
        )

        # Build per-class AP breakdown safely aligned to class indices.
        ap50_map: dict[int, float] = {}
        ap_map: dict[int, float] = {}
        ap_cls_idx = getattr(metrics.box, "ap_class_index", None)
        if ap_cls_idx is not None:
            for idx_pos, cls_id in enumerate(ap_cls_idx):
                ap50_map[int(cls_id)] = float(metrics.box.ap50[idx_pos])
                ap_map[int(cls_id)] = float(metrics.box.ap[idx_pos])

        class_rows = [
            {
                "class_id": cid,
                "class_name": cname,
                "AP50": round(ap50_map.get(cid, 0.0), 4),
                "AP50_95": round(ap_map.get(cid, 0.0), 4),
            }
            for cid, cname in enumerate(GESTURE_CLASSES)
        ]
        per_class_dfs[run_name] = pd.DataFrame(class_rows)

    comparison_df = pd.DataFrame(eval_rows)
    if not comparison_df.empty:
        comparison_df = comparison_df.sort_values("mAP50_95", ascending=False).reset_index(drop=True)
    return comparison_df, per_class_dfs, eval_dirs


def plot_model_comparison(comparison_df: pd.DataFrame) -> None:
    """Plot accuracy metrics and accuracy-vs-speed trade-off across YOLOv26 variants."""
    if comparison_df.empty:
        print("No evaluation results to plot.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Panel 1: Accuracy metrics grouped bar chart
    metric_cols = ["precision", "recall", "mAP50", "mAP50_95"]
    x = np.arange(len(comparison_df))
    width = 0.19
    colors = ["#2563eb", "#10b981", "#f59e0b", "#7c3aed"]
    for i, (col, color) in enumerate(zip(metric_cols, colors)):
        offset = (i - 1.5) * width
        bars = axes[0].bar(x + offset, comparison_df[col], width, label=col, color=color)
        for bar in bars:
            val = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.008,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=90,
            )

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(comparison_df["model"])
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Test-Set Accuracy Metrics by YOLOv26 Variant")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 2: mAP50-95 vs Inference Latency (ms)
    sizes = comparison_df["size_mb"].clip(lower=4) * 18
    axes[1].scatter(
        comparison_df["inference_ms"],
        comparison_df["mAP50_95"],
        s=sizes,
        color="#2563eb",
        alpha=0.75,
        edgecolors="#0f172a",
        linewidths=1.2,
    )
    for _, row in comparison_df.iterrows():
        axes[1].annotate(
            f"{row['model']} ({row['size_mb']:.1f} MB, {row['fps']:.0f} FPS)",
            (row["inference_ms"], row["mAP50_95"]),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=8.5,
        )
    axes[1].set_xlabel("Inference Time (ms / image)")
    axes[1].set_ylabel("mAP@50-95")
    axes[1].set_title("Accuracy vs Speed Trade-Off (Bubble Size = Weights MB)")
    axes[1].grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.show()


def plot_per_class_ap(per_class_df: pd.DataFrame, model_name: str) -> None:
    """Plot per-class AP@50 and AP@50-95 across all 15 gesture classes."""
    df = per_class_df.sort_values("AP50_95", ascending=True)
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(y - 0.18, df["AP50"], height=0.35, label="AP@50", color="#2563eb")
    ax.barh(y + 0.18, df["AP50_95"], height=0.35, label="AP@50-95", color="#10b981")
    ax.set_yticks(y)
    ax.set_yticklabels(df["class_name"])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Average Precision")
    ax.set_title(f"Per-Class Test Performance ({model_name})")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.show()


def show_run_diagnostics(run_dir: Path, eval_dir: Path, model_name: str) -> None:
    """Display training curves (results.png) and normalized test confusion matrix."""
    curves_path = Path(run_dir) / "results.png"
    cm_path = Path(eval_dir) / "confusion_matrix_normalized.png"

    for title, img_path in [
        (f"Training & Validation Curves ({model_name})", curves_path),
        (f"Normalized Test Confusion Matrix ({model_name})", cm_path),
    ]:
        if not img_path.exists():
            print(f"Not found: {img_path}")
            continue
        img = cv2.imread(str(img_path))
        fig, ax = plt.subplots(figsize=(12, 6 if "Curves" in title else 9))
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.axis("off")
        plt.tight_layout()
        plt.show()
