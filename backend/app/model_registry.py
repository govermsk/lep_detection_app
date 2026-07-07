from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR  = BACKEND_DIR / "models"

MODEL_REGISTRY = {
    "fast" : {
        "title"        : "Быстрая модель",
        "description"  : "YOLO11n, imgsz=640, быстрее работает, но чуть менее точная",
        "weights_path" : MODELS_DIR / "yolo11n_fast_best.pt",
        "imgsz"        : 640
    },
    "accurate" : {
        "title"        : "Точная модель",
        "description"  : "YOLO11s, imgsz=960, более точная модель",
        "weights_path" : MODELS_DIR / "yolo11s_baseline_best.pt",
        "imgsz"        : 960
    }
}

CLASS_NAMES = [
    "vibration_damper",
    "festoon_insulators",
    "polymer_insulators",
    "traverse",
    "nest",
    "bad_insulator",
    "damaged_insulator",
    "safety_sign+"
]

VIOLATION_CLASSES = {
    "nest",
    "bad_insulator",
    "damaged_insulator"
}