<p align="center">
  <img src="assets/banner.svg" alt="Hand Gesture Recognition System — End-to-End YOLOv26 and MediaPipe Pipeline" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/PyTorch-CUDA%2013.0-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch CUDA 13.0">
  <img src="https://img.shields.io/badge/Ultralytics-YOLOv26-00FFFF?style=for-the-badge&logo=yolo&logoColor=0F172A" alt="Ultralytics YOLOv26">
  <img src="https://img.shields.io/badge/MediaPipe-HandLandmarker-0097A7?style=for-the-badge&logo=google&logoColor=white" alt="MediaPipe">
  <img src="https://img.shields.io/badge/OpenCV-Real--Time-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/Export-TorchScript%20%7C%20ONNX-10B981?style=for-the-badge" alt="TorchScript & ONNX">
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#system-architecture">Architecture</a> •
  <a href="#supported-gesture-classes">Gesture Classes</a> •
  <a href="#dataset--semi-automated-labeling">Dataset</a> •
  <a href="#benchmark-results">Benchmarks</a> •
  <a href="#model-export--real-time-inference">Deployment</a> •
  <a href="#getting-started">Quickstart</a>
</p>

---

## Overview

An end-to-end **real-time 15-class hand gesture detection and recognition system** built in a single self-contained Jupyter notebook ([`hand_gesture_detection.ipynb`](hand_gesture_detection.ipynb)). Rather than relying on external pre-labeled datasets, the entire workflow—from HD webcam recording and MediaPipe-assisted YOLO bounding-box labeling to multi-scale `YOLOv26` Transfer Learning, held-out test benchmarking, dual-format deployment export, and live webcam inference with Left/Right handedness tagging—is engineered and reproducible in one unified pipeline.

### Key Highlights

- **Single-Notebook Self-Contained Design:** All data collection, integrity auditing, stratified splitting, training, evaluation, export, and live demo routines live inside [`hand_gesture_detection.ipynb`](hand_gesture_detection.ipynb) with zero external local helper modules required.
- **100% Custom HD Dataset (`2,320` Images):** Recorded locally at `1280×720` across 15 gesture classes (`150` base samples per class + `70` targeted daylight hard examples for `fingers_crossed`), incorporating varied distances, angles, backgrounds, and lighting.
- **Human-in-the-Loop MediaPipe Auto-Labeling:** Uses MediaPipe `HandLandmarker` in stateful `RunningMode.VIDEO` with `26%` landmark padding, strict `2/2`-hand union boxing for two-hand gestures, small-box noise filtering, manual `cv2.selectROI` fallback, and an interactive per-class visual reviewer.
- **Multi-Scale `YOLOv26` Transfer Learning Benchmark:** Compares `YOLOv26n` (Nano), `YOLOv26s` (Small), and `YOLOv26m` (Medium) initialized from official COCO weights on an RTX 5060 Laptop GPU (8 GB VRAM), achieving **`98.81% mAP@50`** (`YOLOv26s`) and **`82.37% mAP@50-95`** (`YOLOv26m`) on the unseen test split.
- **Dual Production Export & Live Handedness Inference:** Exports the top model to both **TorchScript** (fused native CUDA GPU execution) and **ONNX** (`opset=18` + `onnxslim` portable CPU runtime), paired with a standalone live demo that appends `[Left]` / `[Right]` hand labels for single-hand gestures.

---

## System Architecture

```mermaid
flowchart LR
    A["HD Webcam Input<br/>1280 × 720"] --> B["MediaPipe HandLandmarker<br/>RunningMode.VIDEO · 26% Pad<br/>2-Hand Union & Manual ROI"]
    B --> C["Dataset Audit & Split<br/>2,320 Images · 0 Corrupt<br/>75% Train / 15% Val / 10% Test"]
    C --> D["YOLOv26 Transfer Learning<br/>Nano / Small / Medium<br/>COCO Pretrained · flipud=0.0"]
    D --> E["Unseen Test Evaluation<br/>246 Images · 15 Classes<br/>98.78% mAP@50 · 82.37% mAP@50-95"]
    E --> F1["TorchScript Export<br/>78.4 MB · Native CUDA GPU"]
    E --> F2["ONNX Export (opset 18)<br/>78.0 MB · Portable CPU"]
    F1 --> G["Real-Time Inference<br/>YOLOv26 + MediaPipe [L/R]<br/>EMA FPS HUD & Video Save"]
    F2 --> G
```

---

## Supported Gesture Classes

The system recognizes **15 distinct hand gesture classes** covering both single-hand and two-hand poses:

| ID | Class Name | Hand Mode | Raw Images | Test Images | Gesture Specification / Recording Notes |
| :-: | :--- | :---: | :-: | :-: | :--- |
| `0` | `wave` | 2-Hand Union | 150 | 16 | Two open hands raised side-by-side (union bounding box) |
| `1` | `thumbs_up` | Single Hand | 150 | 16 | Single hand with thumb pointing upward (left & right hands) |
| `2` | `thumbs_down` | Single Hand | 150 | 16 | Single hand with thumb pointing downward (left & right hands) |
| `3` | `victory` | Single Hand | 150 | 16 | Peace / V-sign with index and middle fingers extended |
| `4` | `rock_on` | Single Hand | 150 | 16 | Index and pinky fingers extended, thumb tucked |
| `5` | `stop` | Single Hand | 150 | 16 | Open upright palm (**merges both *Stop Sign* & *Extended Thumb***) |
| `6` | `pointing` | Single Hand | 150 | 16 | Index finger pointing forward toward the camera |
| `7` | `ok` | Single Hand | 150 | 16 | Thumb and index forming a circle with remaining 3 fingers extended |
| `8` | `come_here` | Single Hand | 150 | 16 | Index finger curled forward in a beckoning gesture |
| `9` | `shaka` | Single Hand | 150 | 16 | Thumb and pinky extended, hand tilted ~45° |
| `10` | `knocking_fist` | Single Hand | 150 | 16 | Closed fist facing the camera (knuckles / front view) |
| `11` | `pinching` | Single Hand | 150 | 16 | Thumb and index pinching horizontally with a small visible gap |
| `12` | `hush` | Single Hand | 150 | 16 | Flat horizontal hand held sideways with thumb upward |
| `13` | `fingers_crossed` | Single Hand | 220 | 22 | Index and middle fingers crossed (`150` base + `70` daylight hard examples) |
| `14` | `steepling_hands` | 2-Hand Union | 150 | 16 | Both hands pressed together at the fingertips (union bounding box) |

> **Design Notes:**
> - **Merged `stop` Class (ID `5`):** Per project specification, both *Stop Sign* (tucked thumb) and *Extended Thumb* open-palm variants are intentionally unified under class `5` (`stop`).
> - **Two-Hand Union Boxes:** Classes in `TWO_HAND_CLASSES = {"wave", "steepling_hands"}` enforce `2/2` detected hands during capture so the bounding box always spans both hands together rather than saving partial single-hand detections. During live inference, `[Left]` / `[Right]` tags are skipped for two-hand classes.

---

## Dataset & Semi-Automated Labeling

### Dataset Split Summary

Every recorded image is paired with a normalized YOLO label (`class_id x_center y_center width height`), audited by `audit_raw_dataset()` (`0` missing labels, `0` empty labels, `0` corrupt files), and partitioned via a deterministic per-class stratified split (`seed=42`):

| Split | Ratio | Per Standard Class | `fingers_crossed` | Total Images |
| :--- | :-: | :-: | :-: | :-: |
| **Train** | 75% | 112 | 165 | **1,733** |
| **Validation** | 15% | 22 | 33 | **341** |
| **Test (Held-Out)** | 10% | 16 | 22 | **246** |
| **Total** | **100%** | **150** | **220** | **2,320** |

### Why MediaPipe `VIDEO` Mode + Human-in-the-Loop?

- **Temporal Tracking Stability:** Running `HandLandmarker` in `RunningMode.VIDEO` (`min_detection_confidence=0.5`, `min_tracking_confidence=0.5`) tracks hands smoothly across consecutive webcam frames, eliminating collapsed bounding boxes and background false positives observed with stateless per-frame detection.
- **Full-Hand Bounding Box Margin:** Landmark extrema are expanded by `pad_ratio=0.26` (minimum `3.5%` margin) so fingertips, wrist bases, and palm contours stay fully enclosed inside the YOLO box.
- **Noise Suppression & Fallback:** Candidate single-hand boxes narrower than `8%` width or shorter than `14%` height are discarded, while pressing `B` lets the operator draw a manual `cv2.selectROI` box on occluded or challenging poses.
- **Targeted Hard-Example Mining:** After initial live testing revealed fine-grained confusion between `fingers_crossed` and `victory`, a focused second pass added **70 daylight samples** (50 left-hand + 20 right-hand) for `fingers_crossed`.

### Interactive Collector Controls

| Key | Action |
| :---: | :--- |
| `SPACE` | Immediately capture one clean HD frame with the active bounding box |
| `R` | Toggle auto-burst recording (`0.5 s` interval; auto-stops at `target_per_class`) |
| `B` | Pause live feed and draw a manual bounding box (`cv2.selectROI`) |
| `N` / `P` (or `]` / `[`) | Switch to the next / previous gesture class |
| `M` | Toggle horizontal mirror preview |
| `Q` / `ESC` | Save progress, close webcam cleanly, and return per-class sample counts |

---

## Training Configuration & Augmentation Strategy

All three `YOLOv26` scales (`yolo26n`, `yolo26s`, `yolo26m`) were fine-tuned from official **COCO-pretrained weights** on the local GPU environment:

| Parameter | Configuration | Rationale |
| :--- | :--- | :--- |
| **Hardware** | `NVIDIA GeForce RTX 5060 Laptop GPU` (8 GB VRAM) · `AMD Ryzen 9 8945HX` | Local CUDA 13.0 training & inference |
| **Base Weights** | `yolo26n.pt` · `yolo26s.pt` · `yolo26m.pt` | Multi-scale Transfer Learning comparison |
| **Resolution / Schedule** | `imgsz=640`, `epochs=35`, `patience=10`, `seed=42` | Reproducible convergence with early stopping |
| **Batch Size** | `16` (`yolo26n`, `yolo26s`) · `8` (`yolo26m`) | Stays safely within 8 GB VRAM with explicit `torch.cuda.empty_cache()` between runs |
| **Geometric Augmentations** | `degrees=15.0`, `translate=0.15`, `scale=0.4`, `fliplr=0.5` | Invariance to wrist tilt, frame position, camera distance, and left/right hand symmetry |
| **Vertical Flip** | **`flipud=0.0` (Disabled)** | **Critical constraint:** prevents `thumbs_up` from flipping into `thumbs_down` |
| **Photometric & Mosaic** | `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.4`, `close_mosaic=8` | Lighting robustness (daylight vs. indoor) and clean full-frame convergence in final 8 epochs |

---

## Benchmark Results

### Multi-Scale Comparison (Held-Out Test Split: 246 Images)

All metrics below were measured strictly on the unseen `test` split (`dataset/images/test`, `246` images, `246` instances) at `imgsz=640` on the RTX 5060 Laptop GPU:

| Model | Params | GFLOPs | Weights (MB) | Precision | Recall | mAP@50 | mAP@50-95 | Inference (ms) | Test FPS | Role |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| **`YOLOv26m`** | 20.36M | 68.1 | 42.00 | 0.9529 | 0.9486 | 0.9878 | **0.8237** | 8.10 | 123.5 | **Selected Best `mAP@50-95`** |
| **`YOLOv26s`** | 9.47M | 20.8 | 19.37 | **0.9669** | **0.9723** | **0.9881** | 0.8134 | 3.90 | 256.7 | **Best `mAP@50` & Speed/Accuracy Balance** |
| **`YOLOv26n`** | 2.39M | 5.4 | **5.19** | 0.9584 | 0.9591 | 0.9638 | 0.7738 | **3.69** | **270.9** | **Fastest / Lightweight Edge** |

<p align="center">
  <img src="assets/model_comparison.png" alt="YOLOv26 Multi-Scale Benchmark on Unseen Test Split" width="100%">
</p>

### Per-Class Performance (`YOLOv26m`)

On the held-out test set, **12 out of 15 gesture classes reach `100.00% AP@50`**, with two-hand union classes (`steepling_hands` at `94.04% AP@50-95` and `wave` at `90.67% AP@50-95`) ranking among the highest overall localization scores.

<p align="center">
  <img src="assets/per_class_ap.png" alt="YOLOv26m Per-Class AP@50 and AP@50-95" width="100%">
</p>

<details>
<summary><b>View Full Per-Class Test Metrics Table (YOLOv26m)</b></summary>

| Class ID | Gesture Class | Hand Mode | AP@50 | AP@50-95 |
| :-: | :--- | :---: | :-: | :-: |
| `0` | `wave` | 2-Hand Union | 1.0000 | 0.9067 |
| `1` | `thumbs_up` | Single Hand | 0.9695 | 0.7388 |
| `2` | `thumbs_down` | Single Hand | 0.9733 | 0.6124 |
| `3` | `victory` | Single Hand | 0.8746 | 0.5906 |
| `4` | `rock_on` | Single Hand | 1.0000 | 0.7836 |
| `5` | `stop` | Single Hand | 1.0000 | 0.9146 |
| `6` | `pointing` | Single Hand | 1.0000 | 0.8964 |
| `7` | `ok` | Single Hand | 1.0000 | 0.8532 |
| `8` | `come_here` | Single Hand | 1.0000 | 0.8678 |
| `9` | `shaka` | Single Hand | 1.0000 | 0.8709 |
| `10` | `knocking_fist` | Single Hand | 1.0000 | 0.7673 |
| `11` | `pinching` | Single Hand | 1.0000 | 0.8659 |
| `12` | `hush` | Single Hand | 1.0000 | 0.8810 |
| `13` | `fingers_crossed` | Single Hand | 1.0000 | 0.8668 |
| `14` | `steepling_hands` | 2-Hand Union | 1.0000 | 0.9404 |

</details>

### Training Curves & Normalized Confusion Matrix (`YOLOv26m`)

<p align="center">
  <img src="assets/training_curves.png" alt="YOLOv26m Training and Validation Curves across 35 Epochs" width="100%">
</p>

<p align="center">
  <img src="assets/confusion_matrix.png" alt="YOLOv26m Normalized Confusion Matrix on Unseen Test Split" width="82%">
</p>

### Trade-Off & Error Analysis

1. **Scale Selection (`YOLOv26m` vs. `YOLOv26s` vs. `YOLOv26n`):**
   - `YOLOv26m` achieves the highest strict bounding-box accuracy (`0.8237 mAP@50-95`) and is automatically selected by the evaluation pipeline as `BEST_RUN` for export.
   - `YOLOv26s` delivers virtually identical `mAP@50` (`0.9881` vs. `0.9878`) and higher Precision/Recall (`0.9669` / `0.9723`) at **2.1× faster GPU inference (`3.90 ms`, `256.7 FPS`)** and less than half the checkpoint footprint (`19.37 MB`), making it the strongest accuracy-to-latency sweet spot.
   - `YOLOv26n` shrinks the full 15-class detector to **`5.19 MB`** (`2.39M` params, `5.4 GFLOPs`, `270.9 FPS`) while maintaining `0.9638 mAP@50`.
2. **Fine-Grained Confusion Diagnosis (`victory` vs. `fingers_crossed`):**
   - On the normalized test confusion matrix, **14 of 15 classes reach `1.00` diagonal accuracy**.
   - The only inter-class confusion occurs on `fingers_crossed` predicted as `victory` (`0.45`), alongside background false positives on `victory` (`0.46`). Both poses raise the same two fingers (index + middle) with nearly identical outer silhouettes; at `640×640` input resolution, the subtle finger overlap spans very few pixels. Higher input resolution (e.g., `imgsz=960`), tighter hand crops, or combining YOLO localization with MediaPipe 3D fingertip-cross geometry are natural next steps to resolve this pair completely.

---

## Model Export & Real-Time Inference

### Exported Deployment Artifacts (`YOLOv26m`)

Section 7 of the notebook exports `runs/yolo26m/weights/best.pt` (`130` fused layers, `20,361,017` params, input `(1, 3, 640, 640)`, output `(1, 19, 8400)`) into two complementary formats under `exports/`:

| Artifact | Format | Size | Target Runtime | Primary Use Case |
| :--- | :--- | :-: | :--- | :--- |
| `yolo26m_best.torchscript` | TorchScript (`torch.jit.trace`) | 78.4 MB | Native PyTorch CUDA 13.0 GPU | Low-latency real-time webcam / video inference |
| `yolo26m_best.onnx` | ONNX (`opset=18` + `onnxslim`) | 78.0 MB | Cross-platform ONNX Runtime (CPU) | Portable deployment without PyTorch dependency |
| `best.pt` | PyTorch Checkpoint | 42.0 MB | Ultralytics / PyTorch | Training resume, validation & re-export |

### Real-Time Pipeline Engineering (Section 8)

- **Standalone Execution:** Section 8 defines all required imports, paths, and helper functions locally so the live demo launches immediately on a fresh Jupyter kernel without re-running Sections 1–7.
- **Safe Device Routing (`_resolve_inference_device`):** Automatically inspects installed ONNX Runtime execution providers before loading `.onnx` artifacts—preventing blocking auto-install stalls on CUDA machines without `onnxruntime-gpu`—while preferring `TorchScript` on GPU (`device=0`) whenever available.
- **Pre-Window Warmup & HD Capture:** Runs a dummy `640×640` warmup pass before creating the OpenCV display window to prevent first-frame UI freezes, and explicitly requests `1280×720` webcam frames to match the training domain.
- **Handedness Tagging & Telemetry:** Matches each single-hand YOLO detection box to MediaPipe `HandLandmarker` (`RunningMode.VIDEO`, `conf=0.45`) landmarks using mirror-corrected handedness (`[Left]` / `[Right]`), overlays an EMA-smoothed FPS counter, and supports optional `.mp4` output recording (`save_video_path`).

---

## Repository Structure

```text
hand_gesture_detection/
├── hand_gesture_detection.ipynb   # Complete 8-section end-to-end pipeline notebook
├── README.md                      # Project documentation and benchmark report
├── .gitignore                     # Ignores raw datasets, weights, runs, and media (tracks assets/)
└── assets/                        # Privacy-safe vector banner and evaluation plots
    ├── banner.svg                 # Hero header graphic
    ├── model_comparison.png       # 3-scale test accuracy & latency Pareto benchmark
    ├── per_class_ap.png           # YOLOv26m per-class AP@50 & AP@50-95 chart
    ├── training_curves.png        # 35-epoch training/validation losses & mAP curves
    └── confusion_matrix.png       # Normalized 15-class test confusion matrix
```

> **Generated Locally at Runtime (Gitignored):** Running the notebook automatically creates `raw_data/` (captured images & labels), `dataset/` (stratified `train`/`val`/`test` splits + `data.yaml`), `models/` (`hand_landmarker.task`), `runs/` (checkpoints & evaluation plots), and `exports/` (`.torchscript` & `.onnx` artifacts).

### Notebook Section Map (`hand_gesture_detection.ipynb`)

| Section | Contents |
| :---: | :--- |
| **1** | Environment & Hardware Verification (Python, PyTorch, CUDA GPU, Ultralytics, MediaPipe, OpenCV) |
| **2** | Project Configuration, Paths & 15-Class Gesture Mapping (`TWO_HAND_CLASSES`, `GESTURE_HINTS`) |
| **3** | Webcam HD Data Collector, MediaPipe `VIDEO`-Mode Auto-Labeling & Hard-Example Pass |
| **4** | Dataset Integrity Audit, Interactive Visual Reviewer, Stratified `75/15/10` Split & Cropped Preview |
| **5** | Multi-Scale `YOLOv26` Transfer Learning (`yolo26n`, `yolo26s`, `yolo26m`) with Custom Augmentations |
| **6** | Held-Out Test Evaluation, Multi-Scale Comparison Plots, Per-Class AP & Confusion Matrix Diagnostics |
| **7** | Dual Model Export (`TorchScript` GPU + `ONNX` opset-18 slimmed CPU) |
| **8** | Standalone Real-Time Webcam / Video Inference with MediaPipe `[Left]`/`[Right]` Hand Tagging |

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/parhamKIY/hand_gesture_detection.git
cd hand_gesture_detection
```

### 2. Create Environment & Install Dependencies

Create a clean Python 3.11 environment (e.g., via Conda) and install a CUDA-matched PyTorch build first, followed by the vision and export packages:

```bash
conda create -n ai_gpu python=3.11 -y
conda activate ai_gpu

# 1. Install PyTorch matching your GPU / CUDA toolkit (see https://pytorch.org/get-started/locally/)
# 2. Install computer vision, labeling, and export dependencies:
pip install ultralytics mediapipe opencv-python pandas matplotlib pyyaml onnx onnxslim onnxruntime jupyter
```

> **Note:** `hand_landmarker.task` (~7.5 MB) and official `yolo26{n,s,m}.pt` pretrained weights download automatically on first run inside the notebook.

### 3. Run the Pipeline

Open [`hand_gesture_detection.ipynb`](hand_gesture_detection.ipynb) in VS Code or JupyterLab using the `ai_gpu` kernel:

- **Full End-to-End Workflow:** Execute Sections **1 → 8** sequentially to record your own dataset, build the stratified YOLO split, train and benchmark all three `YOLOv26` scales, export `TorchScript` and `ONNX` artifacts, and run live inference.
- **Standalone Live Inference Only:** Once an exported model exists in `exports/` (or weights exist in `runs/<run>/weights/best.pt`), execute **Section 8** directly on a fresh kernel—set `source=0` for a live webcam or `source="path/to/video.mp4"` for offline video inference.

---

<p align="center">
  <sub>Built with <b>Ultralytics YOLOv26</b>, <b>MediaPipe</b>, <b>PyTorch</b>, and <b>OpenCV</b>.</sub>
</p>
