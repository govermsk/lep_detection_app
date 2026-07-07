import base64
import gc
import threading
import cv2
import numpy as np
import torch

from io import BytesIO
from PIL import Image
from ultralytics import YOLO

from app.model_registry import MODEL_REGISTRY, VIOLATION_CLASSES

_LOADED_MODEL_NAME = None
_LOADED_MODEL      = None
_MODEL_LOCK        = threading.Lock()

# Выгружает из ОЗУ текущую загруженную модель. Сервис запускаю на VPS с всего 4 гб ОЗУ, потому без этого наверно сервис ляжет
def unload_current_model():
    global _LOADED_MODEL_NAME
    global _LOADED_MODEL

    if _LOADED_MODEL is not None:
        del _LOADED_MODEL

    _LOADED_MODEL_NAME = None
    _LOADED_MODEL      = None

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Загружает только одну выбранную модель. Если запрошена другая модель, предыдущая выгружается из памяти
def get_model(model_name):
    global _LOADED_MODEL_NAME
    global _LOADED_MODEL

    if model_name not in MODEL_REGISTRY:
        available_models = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(f"Неизвестная модель: {model_name}. Доступные модели: {available_models}")

    if _LOADED_MODEL_NAME == model_name and _LOADED_MODEL is not None:
        return _LOADED_MODEL

    unload_current_model()

    weights_path = MODEL_REGISTRY[model_name]["weights_path"]

    if not weights_path.exists():
        raise FileNotFoundError(f"Файл весов не найден: {weights_path}")

    _LOADED_MODEL      = YOLO(str(weights_path))
    _LOADED_MODEL_NAME = model_name

    return _LOADED_MODEL


# Преобразует байты загруженного файла в RGB-изображение PIL
def read_uploaded_image(image_bytes):
    image = Image.open(BytesIO(image_bytes))
    image = image.convert("RGB")

    return image


# Кодирует numpy-изображение в base64 PNG (нужно чтобы frontend мог показать картинку с рамками)
def encode_image_to_base64(image_array):
    success, buffer = cv2.imencode(".png", image_array)

    if not success:
        raise RuntimeError("Не удалось закодировать изображение в PNG")

    image_base64 = base64.b64encode(buffer).decode("utf-8")

    return image_base64


# Преобразует результат yolo в список словарей. Для каждого найденного объекта по словарю
def extract_detections(result):
    detections = []
    boxes      = result.boxes

    if boxes is None:
        return detections

    names = result.names

    for box in boxes:
        class_id   = int(box.cls.item())
        class_name = names[class_id]
        confidence = float(box.conf.item())

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        detections.append({
            "class_id"     : class_id,
            "class_name"   : class_name,
            "confidence"   : confidence,
            "bbox_xyxy"    : [x1, y1, x2, y2],
            "is_violation" : class_name in VIOLATION_CLASSES
        })

    return detections


# инференс YOLO. На маленькой VPS блокируем одновременный predict, чтобы не держать в памяти несколько моделей и больших изображений одновременно
def predict_image(image_bytes, model_name, conf, iou):
    with _MODEL_LOCK:
        model      = get_model(model_name)
        image      = read_uploaded_image(image_bytes)
        model_info = MODEL_REGISTRY[model_name]
        imgsz      = model_info.get("imgsz", 640)

        results = model.predict(
            source  = image,
            imgsz   = imgsz,
            conf    = conf,
            iou     = iou,
            verbose = False
        )

        result = results[0]

        detections      = extract_detections(result)
        annotated_image = result.plot()
        image_base64    = encode_image_to_base64(annotated_image)

        violation_count = sum( 1 for detection in detections if detection["is_violation"] )

        response = {
            "model_name"      : model_name,
            "objects_count"   : len(detections),
            "violation_count" : violation_count,
            "detections"      : detections,
            "image_base64"    : image_base64,
            "loaded_model"    : _LOADED_MODEL_NAME,
            "imgsz"           : imgsz
        }

        return response