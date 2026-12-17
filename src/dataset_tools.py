"""Dataset audit, interactive label review, stratified YOLO splitting, and plots."""

from __future__ import annotations

import math
import random
import shutil
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from .collector import pixel_rect_to_yolo_box
from .config import DATASET_DIR, GESTURE_CLASSES, ID_TO_CLASS, RAW_DATA_DIR

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def audit_raw_dataset(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Summarize raw images, valid labels, and mismatched files for all 15 classes."""
    rows = []
    for class_id, class_name in enumerate(GESTURE_CLASSES):
        img_dir = Path(raw_dir) / "images" / class_name
        lbl_dir = Path(raw_dir) / "labels" / class_name
        images = (
            sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
            if img_dir.exists()
            else []
        )
        valid_pairs = 0
        missing_labels = 0
        empty_labels = 0

        for img_path in images:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                missing_labels += 1
            elif not lbl_path.read_text(encoding="utf-8").strip():
                empty_labels += 1
            else:
                valid_pairs += 1

        rows.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "total_images": len(images),
                "valid_pairs": valid_pairs,
                "missing_labels": missing_labels,
                "empty_labels": empty_labels,
            }
        )
    return pd.DataFrame(rows)


def _draw_yolo_labels(image, lbl_path: Path) -> None:
    """Draw existing YOLO bounding boxes and class labels onto an image copy."""
    if not lbl_path.exists():
        return
    h, w = image.shape[:2]
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:])
        x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
        x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 80), 2)
        cv2.putText(
            image,
            ID_TO_CLASS.get(cls_id, str(cls_id)),
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 80),
            2,
            cv2.LINE_AA,
        )


def review_class_samples(class_name: str, raw_dir: Path = RAW_DATA_DIR) -> int:
    """Interactive OpenCV reviewer to inspect, delete (X), or re-box (B) captured samples."""
    img_dir = Path(raw_dir) / "images" / class_name
    lbl_dir = Path(raw_dir) / "labels" / class_name
    if not img_dir.exists():
        print(f"No directory found for '{class_name}'.")
        return 0

    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        print(f"No images found for '{class_name}'.")
        return 0

    window_name = f"Review: {class_name}"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    idx = 0

    try:
        while images:
            idx = max(0, min(idx, len(images) - 1))
            img_path = images[idx]
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            frame = cv2.imread(str(img_path))
            if frame is None:
                images.pop(idx)
                continue

            canvas = frame.copy()
            _draw_yolo_labels(canvas, lbl_path)
            cv2.putText(
                canvas,
                f"{class_name} [{idx + 1}/{len(images)}] | D/Right: Next | A/Left: Prev | B: Redraw Box | X: Delete | Q: Quit",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, canvas)

            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("d"), 83):
                idx = (idx + 1) % len(images)
            elif key in (ord("a"), 81):
                idx = (idx - 1) % len(images)
            elif key == ord("x"):
                img_path.unlink(missing_ok=True)
                lbl_path.unlink(missing_ok=True)
                images.pop(idx)
            elif key == ord("b"):
                roi = cv2.selectROI(window_name, frame, fromCenter=False, showCrosshair=True)
                new_box = pixel_rect_to_yolo_box(roi, frame.shape[1], frame.shape[0])
                if new_box is not None:
                    cls_id = GESTURE_CLASSES.index(class_name)
                    xc, yc, bw, bh = new_box
                    lbl_path.write_text(
                        f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n",
                        encoding="utf-8",
                    )
    finally:
        cv2.destroyAllWindows()

    return len(images)


def build_yolo_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    output_dir: Path = DATASET_DIR,
    train_ratio: float = 0.75,
    val_ratio: float = 0.15,
    test_ratio: float = 0.10,
    seed: int = 42,
    clean_output: bool = True,
) -> tuple[Path, pd.DataFrame]:
    """Create a stratified train/val/test YOLO dataset and write data.yaml."""
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, abs_tol=1e-6):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    output_dir = Path(output_dir)
    if clean_output and output_dir.exists():
        shutil.rmtree(output_dir)

    splits = ("train", "val", "test")
    for split in splits:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    split_rows = []

    for class_name in GESTURE_CLASSES:
        img_dir = Path(raw_dir) / "images" / class_name
        lbl_dir = Path(raw_dir) / "labels" / class_name
        if not img_dir.exists():
            split_rows.append({"class_name": class_name, "train": 0, "val": 0, "test": 0, "total": 0})
            continue

        pairs = []
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if lbl_path.exists() and lbl_path.read_text(encoding="utf-8").strip():
                pairs.append((img_path, lbl_path))

        rng.shuffle(pairs)
        n = len(pairs)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        assignments = {
            "train": pairs[:n_train],
            "val": pairs[n_train : n_train + n_val],
            "test": pairs[n_train + n_val :],
        }

        for split, items in assignments.items():
            for img_path, lbl_path in items:
                shutil.copy2(img_path, output_dir / "images" / split / img_path.name)
                shutil.copy2(lbl_path, output_dir / "labels" / split / lbl_path.name)

        split_rows.append(
            {
                "class_name": class_name,
                "train": len(assignments["train"]),
                "val": len(assignments["val"]),
                "test": len(assignments["test"]),
                "total": n,
            }
        )

    yaml_path = output_dir / "data.yaml"
    data_cfg = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(GESTURE_CLASSES),
        "names": ID_TO_CLASS,
    }
    yaml_path.write_text(
        yaml.safe_dump(data_cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return yaml_path, pd.DataFrame(split_rows)


def plot_split_distribution(split_df: pd.DataFrame) -> None:
    """Plot stacked horizontal bar chart of train/val/test samples per gesture class."""
    df_plot = split_df.set_index("class_name")[["train", "val", "test"]]
    ax = df_plot.plot(
        kind="barh",
        stacked=True,
        figsize=(10, 6),
        color=["#2563eb", "#10b981", "#f59e0b"],
    )
    ax.set_title("Dataset Distribution Across Splits (15 Gesture Classes)")
    ax.set_xlabel("Number of Labeled Images")
    ax.set_ylabel("Gesture Class")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.show()


def _crop_to_yolo_bbox(
    image: np.ndarray,
    lbl_path: Path,
    canvas_size: int = 256,
) -> tuple[np.ndarray, str]:
    """Crop an image strictly to its first YOLO bounding box on a clean square canvas."""
    h, w = image.shape[:2]
    lines = lbl_path.read_text(encoding="utf-8").splitlines() if lbl_path.exists() else []
    first_parts = lines[0].strip().split() if lines else []
    if len(first_parts) != 5:
        return image, lbl_path.stem

    cls_id = int(first_parts[0])
    xc, yc, bw, bh = map(float, first_parts[1:])
    x1 = max(0, int((xc - bw / 2.0) * w))
    y1 = max(0, int((yc - bh / 2.0) * h))
    x2 = min(w, int((xc + bw / 2.0) * w))
    y2 = min(h, int((yc + bh / 2.0) * h))

    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return image, ID_TO_CLASS.get(cls_id, str(cls_id))

    # Preserve aspect ratio inside a clean uniform square tile with a thin bbox border.
    ch, cw = crop.shape[:2]
    scale = (canvas_size - 8) / max(ch, cw)
    nh, nw = max(1, int(ch * scale)), max(1, int(cw * scale))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.full((canvas_size, canvas_size, 3), 245, dtype=np.uint8)
    y0 = (canvas_size - nh) // 2
    x0 = (canvas_size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    cv2.rectangle(canvas, (x0, y0), (x0 + nw - 1, y0 + nh - 1), (0, 200, 70), 2)
    return canvas, ID_TO_CLASS.get(cls_id, str(cls_id))


def plot_sample_grid(
    dataset_dir: Path = DATASET_DIR,
    split: str = "train",
    max_images: int = 15,
    cols: int = 5,
    crop_to_bbox: bool = True,
    one_per_class: bool = True,
) -> None:
    """Display a grid of labeled samples (cropped to hand bounding boxes by default)."""
    img_dir = Path(dataset_dir) / "images" / split
    lbl_dir = Path(dataset_dir) / "labels" / split
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        print(f"No images found in {img_dir}")
        return

    if one_per_class:
        by_class: dict[int, list[Path]] = {}
        for img_path in images:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                continue
            cid = int(lines[0].split()[0])
            by_class.setdefault(cid, []).append(img_path)
        chosen = [random.choice(by_class[cid]) for cid in sorted(by_class)][:max_images]
    else:
        chosen = random.sample(images, min(max_images, len(images)))

    rows = math.ceil(len(chosen) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 3.0))
    axes_flat = axes.flat if hasattr(axes, "flat") else [axes]

    for ax, img_path in zip(axes_flat, chosen):
        img = cv2.imread(str(img_path))
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if crop_to_bbox:
            tile, title = _crop_to_yolo_bbox(img, lbl_path)
        else:
            _draw_yolo_labels(img, lbl_path)
            first_line = lbl_path.read_text(encoding="utf-8").splitlines()[0].split() if lbl_path.exists() else []
            title = ID_TO_CLASS.get(int(first_line[0]), img_path.stem) if first_line else img_path.stem
            tile = img
        ax.imshow(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    for ax in list(axes_flat)[len(chosen) :]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()
