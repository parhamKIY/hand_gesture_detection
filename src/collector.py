"""Interactive webcam data collector with MediaPipe auto-labeling and manual fallback."""

from __future__ import annotations

import time
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from typing import Sequence

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .config import (
    CLASS_TO_ID,
    GESTURE_CLASSES,
    GESTURE_HINTS,
    HAND_LANDMARKER_PATH,
    HAND_LANDMARKER_URL,
    RAW_DATA_DIR,
    TWO_HAND_CLASSES,
)

# MediaPipe 21-keypoint hand skeleton edges for clean visual feedback during capture.
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def ensure_hand_landmarker(model_path: Path = HAND_LANDMARKER_PATH) -> Path:
    """Download the MediaPipe HandLandmarker task bundle if it is missing."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if not model_path.exists():
        print(f"Downloading MediaPipe HandLandmarker to {model_path}...")
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, model_path)
    return model_path


def create_hand_landmarker(
    model_path: Path = HAND_LANDMARKER_PATH,
    num_hands: int = 2,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    running_mode: vision.RunningMode = vision.RunningMode.IMAGE,
) -> vision.HandLandmarker:
    """Create a configured MediaPipe HandLandmarker instance."""
    resolved = ensure_hand_landmarker(model_path)
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(resolved)),
        running_mode=running_mode,
        num_hands=num_hands,
        min_hand_detection_confidence=min_detection_confidence,
        min_hand_presence_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )
    return vision.HandLandmarker.create_from_options(options)


def landmarks_to_yolo_box(
    landmark_groups: Sequence[Sequence],
    pad_ratio: float = 0.26,
    min_pad: float = 0.035,
) -> tuple[float, float, float, float]:
    """Convert one or more hand landmark lists into a padded YOLO bbox (xc, yc, w, h)."""
    xs = [lm.x for hand in landmark_groups for lm in hand]
    ys = [lm.y for hand in landmark_groups for lm in hand]

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    raw_w = max(x_max - x_min, 1e-4)
    raw_h = max(y_max - y_min, 1e-4)
    pad_x = max(min_pad, raw_w * pad_ratio)
    pad_y = max(min_pad, raw_h * pad_ratio)

    x1 = float(np.clip(x_min - pad_x, 0.0, 1.0))
    y1 = float(np.clip(y_min - pad_y, 0.0, 1.0))
    x2 = float(np.clip(x_max + pad_x, 0.0, 1.0))
    y2 = float(np.clip(y_max + pad_y, 0.0, 1.0))

    xc = (x1 + x2) / 2.0
    yc = (y1 + y2) / 2.0
    w = max(x2 - x1, 1e-4)
    h = max(y2 - y1, 1e-4)
    return xc, yc, w, h


def pixel_rect_to_yolo_box(
    rect: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float] | None:
    """Convert an OpenCV (x, y, w, h) pixel ROI into normalized YOLO (xc, yc, w, h)."""
    x, y, w, h = rect
    if w <= 4 or h <= 4 or img_w <= 0 or img_h <= 0:
        return None
    x1 = float(np.clip(x / img_w, 0.0, 1.0))
    y1 = float(np.clip(y / img_h, 0.0, 1.0))
    x2 = float(np.clip((x + w) / img_w, 0.0, 1.0))
    y2 = float(np.clip((y + h) / img_h, 0.0, 1.0))
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, max(x2 - x1, 1e-4), max(y2 - y1, 1e-4)


def extract_boxes_for_class(
    detection_result,
    class_name: str,
    pad_ratio: float = 0.26,
    allow_multi_single_hand: bool = False,
) -> tuple[list[tuple[float, float, float, float]], str]:
    """Build YOLO bounding boxes from MediaPipe landmarks according to class hand count."""
    hands = detection_result.hand_landmarks or []
    if not hands:
        return [], "No hand detected (press B for manual box)"

    if class_name in TWO_HAND_CLASSES:
        if len(hands) < 2:
            return [], f"Need BOTH hands visible ({len(hands)}/2 detected) or press B"
        box = landmarks_to_yolo_box(hands, pad_ratio=pad_ratio)
        if box[2] < 0.12 or box[3] < 0.12:
            return [], "Hands too small/unclear, hold steady"
        # Union bounding box around both detected hands for two-hand gestures.
        return [box], "2-hand union OK (2/2 hands)"

    candidate_boxes = [landmarks_to_yolo_box([hand], pad_ratio=pad_ratio) for hand in hands]
    valid_boxes = [b for b in candidate_boxes if b[2] >= 0.08 and b[3] >= 0.14]
    if not valid_boxes:
        return [], "Box too small/collapsed, hold hand clearer or press B"

    if allow_multi_single_hand or len(valid_boxes) == 1:
        return valid_boxes, f"Detected {len(valid_boxes)} hand(s)"

    # For single-hand gestures, default to the largest detected hand to avoid mislabeling a resting hand.
    best_box = max(valid_boxes, key=lambda b: b[2] * b[3])
    return [best_box], "2 hands seen: keeping largest hand only"


def count_saved_samples(raw_dir: Path = RAW_DATA_DIR) -> dict[str, int]:
    """Count existing saved image samples per gesture class."""
    counts: dict[str, int] = {}
    for name in GESTURE_CLASSES:
        img_dir = Path(raw_dir) / "images" / name
        if not img_dir.exists():
            counts[name] = 0
        else:
            counts[name] = sum(
                1 for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
    return counts


def save_yolo_sample(
    frame: np.ndarray,
    class_name: str,
    boxes: Sequence[tuple[float, float, float, float]],
    raw_dir: Path = RAW_DATA_DIR,
) -> Path:
    """Save a clean frame image and its corresponding YOLO label file."""
    class_id = CLASS_TO_ID[class_name]
    img_dir = Path(raw_dir) / "images" / class_name
    lbl_dir = Path(raw_dir) / "labels" / class_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{class_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    img_path = img_dir / f"{stem}.jpg"
    lbl_path = lbl_dir / f"{stem}.txt"

    cv2.imwrite(str(img_path), frame)
    label_lines = [
        f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for (xc, yc, w, h) in boxes
    ]
    lbl_path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
    return img_path


def _draw_landmarks_and_boxes(
    canvas: np.ndarray,
    detection_result,
    boxes: Sequence[tuple[float, float, float, float]],
) -> None:
    """Render MediaPipe skeleton and YOLO bounding boxes onto the preview frame."""
    h, w = canvas.shape[:2]
    for hand in detection_result.hand_landmarks or []:
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
        for start, end in HAND_CONNECTIONS:
            cv2.line(canvas, pts[start], pts[end], (255, 200, 0), 1, cv2.LINE_AA)
        for pt in pts:
            cv2.circle(canvas, pt, 3, (0, 220, 255), -1, cv2.LINE_AA)

    for xc, yc, bw, bh in boxes:
        x1 = int((xc - bw / 2.0) * w)
        y1 = int((yc - bh / 2.0) * h)
        x2 = int((xc + bw / 2.0) * w)
        y2 = int((yc + bh / 2.0) * h)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 80), 2)


def _draw_hud(
    canvas: np.ndarray,
    class_idx: int,
    saved_count: int,
    target_per_class: int,
    auto_burst: bool,
    mirror: bool,
    status_msg: str,
) -> None:
    """Draw a semi-transparent HUD banner with class info and keyboard shortcuts."""
    class_name = GESTURE_CLASSES[class_idx]
    hint = GESTURE_HINTS.get(class_name, "")
    h, w = canvas.shape[:2]

    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 108), (20, 20, 20), -1)
    cv2.rectangle(overlay, (0, h - 36), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    mode_text = "REC [AUTO]" if auto_burst else "MANUAL"
    mode_color = (0, 80, 255) if auto_burst else (0, 220, 120)
    cv2.putText(
        canvas,
        f"Class {class_idx + 1}/{len(GESTURE_CLASSES)}: {class_name.upper()}  |  Saved: {saved_count}/{target_per_class}",
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        mode_text,
        (w - 165, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        mode_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Hint: {hint}",
        (14, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (180, 235, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Status: {status_msg} | Mirror: {'ON' if mirror else 'OFF'}",
        (14, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (200, 255, 200),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "SPACE: Capture | R: Auto-Burst | B: Manual Box | N/P: Next/Prev Class | M: Mirror | Q: Quit",
        (12, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )


def run_webcam_collector(
    start_class: str | int = 0,
    target_per_class: int = 150,
    camera_index: int = 0,
    mirror: bool = True,
    burst_interval: float = 0.5,
    pad_ratio: float = 0.26,
    raw_dir: Path = RAW_DATA_DIR,
    frame_width: int = 1280,
    frame_height: int = 720,
) -> dict[str, int]:
    """Launch an interactive OpenCV webcam collector with MediaPipe auto-labeling."""
    if isinstance(start_class, str):
        if start_class not in CLASS_TO_ID:
            raise ValueError(f"Unknown gesture class: {start_class}")
        class_idx = CLASS_TO_ID[start_class]
    else:
        class_idx = int(start_class) % len(GESTURE_CLASSES)

    counts = count_saved_samples(raw_dir)
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)

    window_name = "Hand Gesture Dataset Collector (YOLOv26)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    auto_burst = False
    last_capture_time = 0.0
    flash_until = 0.0
    start_ts = time.monotonic()
    last_ts_ms = -1

    with create_hand_landmarker(
        num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        running_mode=vision.RunningMode.VIDEO,
    ) as detector:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if mirror:
                    frame = cv2.flip(frame, 1)

                class_name = GESTURE_CLASSES[class_idx]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = int((time.monotonic() - start_ts) * 1000)
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms
                detection = detector.detect_for_video(mp_img, ts_ms)

                boxes, status_msg = extract_boxes_for_class(
                    detection, class_name=class_name, pad_ratio=pad_ratio
                )

                now = time.monotonic()
                if auto_burst and counts[class_name] >= target_per_class:
                    auto_burst = False
                elif auto_burst and boxes and (now - last_capture_time >= burst_interval):
                    save_yolo_sample(frame, class_name, boxes, raw_dir=raw_dir)
                    counts[class_name] += 1
                    last_capture_time = now
                    flash_until = now + 0.08
                    if counts[class_name] >= target_per_class:
                        auto_burst = False

                preview = frame.copy()
                _draw_landmarks_and_boxes(preview, detection, boxes)
                if now < flash_until:
                    cv2.rectangle(preview, (4, 4), (preview.shape[1] - 4, preview.shape[0] - 4), (0, 255, 0), 6)

                _draw_hud(
                    preview,
                    class_idx=class_idx,
                    saved_count=counts[class_name],
                    target_per_class=target_per_class,
                    auto_burst=auto_burst,
                    mirror=mirror,
                    status_msg=status_msg,
                )
                cv2.imshow(window_name, preview)

                key = cv2.waitKey(1) & 0xFF
                key_char = chr(key).lower() if 32 <= key < 127 else ""
                if key == 27 or key_char == "q":  # Q or ESC
                    break
                if key == ord(" "):
                    if boxes:
                        save_yolo_sample(frame, class_name, boxes, raw_dir=raw_dir)
                        counts[class_name] += 1
                        flash_until = time.monotonic() + 0.12
                elif key_char == "r":
                    if not auto_burst and counts[class_name] >= target_per_class:
                        status_msg = "Target reached! Press N for next class (or SPACE for extra)"
                    else:
                        auto_burst = not auto_burst
                        last_capture_time = 0.0
                elif key_char == "b":
                    auto_burst = False
                    roi = cv2.selectROI(window_name, frame, fromCenter=False, showCrosshair=True)
                    manual_box = pixel_rect_to_yolo_box(roi, frame.shape[1], frame.shape[0])
                    if manual_box is not None:
                        save_yolo_sample(frame, class_name, [manual_box], raw_dir=raw_dir)
                        counts[class_name] += 1
                elif key_char in ("n", "]"):
                    auto_burst = False
                    class_idx = (class_idx + 1) % len(GESTURE_CLASSES)
                elif key_char in ("p", "["):
                    auto_burst = False
                    class_idx = (class_idx - 1) % len(GESTURE_CLASSES)
                elif key_char == "m":
                    mirror = not mirror
        finally:
            cap.release()
            cv2.destroyAllWindows()

    return counts
