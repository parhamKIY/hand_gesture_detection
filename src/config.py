"""Central configuration, paths, and gesture class definitions (15 classes)."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = ROOT_DIR / "raw_data"
DATASET_DIR = ROOT_DIR / "dataset"
MODELS_DIR = ROOT_DIR / "models"
RUNS_DIR = ROOT_DIR / "runs"
EXPORTS_DIR = ROOT_DIR / "exports"

HAND_LANDMARKER_PATH = MODELS_DIR / "hand_landmarker.task"
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# 15 project gesture classes (Stop Sign + Extended Thumb merged into a single class: "stop").
GESTURE_CLASSES: list[str] = [
    "wave",             # 0: Two open palms waving side by side
    "thumbs_up",        # 1: Thumb pointing upward
    "thumbs_down",      # 2: Thumb pointing downward
    "victory",          # 3: Victory / Peace sign (index + middle up)
    "rock_on",          # 4: Rock on sign (index + pinky up)
    "stop",             # 5: Merged class -> Stop sign + Extended thumb
    "pointing",         # 6: Index finger pointing toward camera
    "ok",               # 7: OK sign (thumb + index circle)
    "come_here",        # 8: Curled index finger beckoning
    "shaka",            # 9: Shaka sign (thumb + pinky extended)
    "knocking_fist",    # 10: Closed fist (knuckles / front fist)
    "pinching",         # 11: Pinching gesture (thumb + index nearly touching)
    "hush",             # 12: Hush gesture (vertical index finger)
    "fingers_crossed",  # 13: Index and middle fingers crossed
    "steepling_hands",  # 14: Two hands with fingertips touching in a steeple
]

TWO_HAND_CLASSES: set[str] = {"wave", "steepling_hands"}

GESTURE_HINTS: dict[str, str] = {
    "wave": "2 hands open side-by-side (or 1 waving hand)",
    "thumbs_up": "1 hand, thumb up; vary angles & L/R hand",
    "thumbs_down": "1 hand, thumb down; vary angles & L/R hand",
    "victory": "Peace / V-sign facing camera",
    "rock_on": "Index & pinky up, thumb tucked",
    "stop": "Record BOTH Stop Sign (tucked thumb) & Extended Thumb!",
    "pointing": "Index finger pointing toward camera",
    "ok": "Thumb + index circle, 3 fingers extended",
    "come_here": "Index finger curled forward (beckoning)",
    "shaka": "Thumb + pinky extended, tilted ~45 deg",
    "knocking_fist": "Closed fist facing camera (knuckles / front)",
    "pinching": "Thumb & index pinching horizontally (small gap)",
    "hush": "Vertical index finger (like shush gesture)",
    "fingers_crossed": "Index & middle fingers crossed",
    "steepling_hands": "2 hands fingertips touching like a steeple",
}

CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(GESTURE_CLASSES)}
ID_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(GESTURE_CLASSES)}
