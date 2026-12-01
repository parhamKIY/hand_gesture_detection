"""Real-time YOLOv26 gesture inference with optional MediaPipe Left/Right hand bonus."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import mediapipe as mp
from ultralytics import YOLO

from .collector import create_hand_landmarker
from .config import TWO_HAND_CLASSES


def _match_handedness(
    det_xyxy: tuple[float, float, float, float],
    mp_result,
    img_w: int,
    img_h: int,
    mirrored: bool,
) -> str | None:
    """Match a YOLO box center to the closest MediaPipe hand to infer Left/Right hand."""
    if not mp_result or not mp_result.hand_landmarks:
        return None

    x1, y1, x2, y2 = det_xyxy
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    best_dist = float("inf")
    best_side: str | None = None

    for landmarks, categories in zip(mp_result.hand_landmarks, mp_result.handedness):
        xs = [lm.x * img_w for lm in landmarks]
        ys = [lm.y * img_h for lm in landmarks]
        hx, hy = sum(xs) / len(xs), sum(ys) / len(ys)
        dist = (hx - cx) ** 2 + (hy - cy) ** 2
        if dist < best_dist and categories:
            best_dist = dist
            side = categories[0].category_name
            # MediaPipe assumes unmirrored input; swap Left/Right when frame was horizontally flipped.
            if mirrored:
                side = "Right" if side == "Left" else "Left"
            best_side = side

    return best_side


def run_realtime_demo(
    model_path: str | Path,
    source: int | str = 0,
    conf: float = 0.45,
    imgsz: int = 640,
    mirror: bool | None = None,
    use_handedness: bool = True,
    save_video_path: str | Path | None = None,
) -> None:
    """Run real-time gesture detection on a webcam stream or video file."""
    model = YOLO(str(model_path), task="detect")
    is_webcam = isinstance(source, int)
    if mirror is None:
        mirror = is_webcam

    cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if is_webcam else cv2.VideoCapture(str(source))
    if is_webcam and not cap.isOpened():
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    writer = None
    if save_video_path is not None:
        fps_out = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w_out = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h_out = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(save_video_path), fourcc, fps_out, (w_out, h_out))

    window_name = "YOLOv26 Hand Gesture Recognition"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    landmarker = create_hand_landmarker(num_hands=2) if use_handedness else None
    prev_t = time.perf_counter()
    fps_smooth = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if mirror:
                frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]
            results = model.predict(frame, imgsz=imgsz, conf=conf, verbose=False)[0]

            mp_result = None
            if landmarker is not None and len(results.boxes) > 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cls_id = int(box.cls[0].item())
                score = float(box.conf[0].item())
                cls_name = results.names[cls_id]

                side_tag = ""
                if mp_result is not None and cls_name not in TWO_HAND_CLASSES:
                    side = _match_handedness((x1, y1, x2, y2), mp_result, w, h, mirrored=mirror)
                    if side:
                        side_tag = f" [{side}]"

                label = f"{cls_name}{side_tag} {score:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 230, 90), 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
                cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 8, y1), (0, 230, 90), -1)
                cv2.putText(
                    frame,
                    label,
                    (x1 + 4, max(th + 2, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (15, 15, 15),
                    2,
                    cv2.LINE_AA,
                )

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - prev_t, 1e-6)
            prev_t = now
            fps_smooth = inst_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * inst_fps)

            cv2.putText(
                frame,
                f"FPS: {fps_smooth:.1f} | Source: {Path(str(model_path)).name}",
                (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if writer is not None:
                writer.write(frame)
            cv2.imshow(window_name, frame)

            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    finally:
        if landmarker is not None:
            landmarker.close()
        if writer is not None:
            writer.release()
        cap.release()
        cv2.destroyAllWindows()
