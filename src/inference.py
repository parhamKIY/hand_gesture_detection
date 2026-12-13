"""Real-time YOLOv26 gesture inference with safe device selection and MediaPipe L/R hand bonus."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks.python import vision
from ultralytics import YOLO

from .collector import create_hand_landmarker
from .config import TWO_HAND_CLASSES


def _resolve_inference_device(model_path: Path, requested_device: int | str | None = None) -> int | str:
    """Pick a safe runtime device without triggering blocking Ultralytics AutoUpdate downloads."""
    if requested_device is not None:
        return requested_device

    suffix = model_path.suffix.lower()
    if suffix == ".onnx":
        try:
            import onnxruntime as ort

            if "CUDAExecutionProvider" in ort.get_available_providers():
                return 0
        except Exception:
            pass
        return "cpu"

    return 0 if torch.cuda.is_available() else "cpu"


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
    device: int | str | None = None,
    mirror: bool | None = None,
    use_handedness: bool = True,
    save_video_path: str | Path | None = None,
    frame_width: int = 1280,
    frame_height: int = 720,
) -> None:
    """Run real-time gesture detection on a webcam stream or video file."""
    model_path = Path(model_path)
    run_device = _resolve_inference_device(model_path, requested_device=device)
    device_tag = "CPU" if str(run_device).lower() == "cpu" else "GPU"

    print(f"Loading {model_path.name} on {device_tag} (device={run_device})...")
    model = YOLO(str(model_path), task="detect")

    # Warm up the backend BEFORE opening the OpenCV window so the GUI never freezes as 'Not Responding'.
    warmup_img = np.zeros((480, 640, 3), dtype=np.uint8)
    model.predict(warmup_img, imgsz=imgsz, conf=conf, device=run_device, verbose=False)

    is_webcam = isinstance(source, int)
    if mirror is None:
        mirror = is_webcam

    cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if is_webcam else cv2.VideoCapture(str(source))
    if is_webcam and not cap.isOpened():
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    if is_webcam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)

    writer = None

    window_name = "YOLOv26 Hand Gesture Recognition"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    landmarker = (
        create_hand_landmarker(
            num_hands=2,
            min_detection_confidence=0.45,
            min_tracking_confidence=0.45,
            running_mode=vision.RunningMode.VIDEO,
        )
        if use_handedness
        else None
    )
    start_ts = time.monotonic()
    last_ts_ms = -1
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
            results = model.predict(
                frame,
                imgsz=imgsz,
                conf=conf,
                device=run_device,
                verbose=False,
            )[0]

            mp_result = None
            if landmarker is not None and len(results.boxes) > 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ts_ms = int((time.monotonic() - start_ts) * 1000)
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms
                mp_result = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                    ts_ms,
                )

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
                f"FPS: {fps_smooth:.1f} | {model_path.name} ({device_tag}) | Press Q to Quit",
                (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if save_video_path is not None:
                if writer is None:
                    fps_out = cap.get(cv2.CAP_PROP_FPS)
                    fps_out = fps_out if fps_out and fps_out > 1.0 else 20.0
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(save_video_path), fourcc, fps_out, (w, h))
                writer.write(frame)
            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            key_char = chr(key).lower() if 32 <= key < 127 else ""
            if key == 27 or key_char == "q":
                break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if landmarker is not None:
            landmarker.close()
        if writer is not None:
            writer.release()
        cap.release()
        cv2.destroyAllWindows()
