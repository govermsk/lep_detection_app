import base64
import requests
import streamlit as st

from PIL import Image
from io  import BytesIO

BACKEND_URL = "http://127.0.0.1:8002"

st.set_page_config(page_title = "Детекция повреждений ЛЭП", page_icon = "🔌", layout = "wide")

# Проверка доступности backend. Возвращает True если эндпоинт /health доступен
def check_backend_health():
    try:
        response = requests.get( url = f"{BACKEND_URL}/health", timeout = 3 )
        return response.status_code == 200

    except requests.RequestException:
        return False

# Загружает список доступных моделей из бэкэнд-части. Бэкэнд возвращает названия, описания и наличие файлов весов
def load_models():
    response = requests.get( url = f"{BACKEND_URL}/models", timeout = 5 )
    response.raise_for_status()
    data = response.json()
    return data["models"]

# Отправляет изображение в бэкэнд часть, возвращает JSON с детекциями и картинкой с рамками
def send_prediction_request(uploaded_file, model_name, conf, iou):
    files = {
        "file" : ( uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type )
    }

    data = { "model_name" : model_name, "conf" : str(conf), "iou" : str(iou) }

    response = requests.post(
        url     = f"{BACKEND_URL}/predict",
        files   = files,
        data    = data,
        timeout = 120
    )

    response.raise_for_status()

    return response.json()

# Декодирует base64 PNG из ответа backend. На выходе получается PIL-изображение
def decode_base64_image(image_base64):
    image_bytes = base64.b64decode(image_base64)
    image       = Image.open(BytesIO(image_bytes)).convert("RGB")

    return image

# Рисует таблицу найденных объектов. Подсвечивает классы, которые считаем нарушениями
def show_detections_table(detections):
    if not detections:
        st.info("Объекты не обнаружены")
        return

    rows = []

    for detection in detections:
        x1, y1, x2, y2 = detection["bbox_xyxy"]

        rows.append({
            "Класс"       : detection["class_name"],
            "Уверенность" : round(detection["confidence"], 4),
            "Нарушение"   : "Да" if detection["is_violation"] else "Нет",
            "x1"          : round(x1, 1),
            "y1"          : round(y1, 1),
            "x2"          : round(x2, 1),
            "y2"          : round(y2, 1)
        })

    st.dataframe( rows, use_container_width = True, hide_index = True )


st.title("🔌 Детекция повреждений и элементов ЛЭП")
st.markdown("Сервис анализирует ваше изображение ЛЭП с помощью нейросетевой модели детекции и, показывает найденные объекты и повреждения (при наличии)")

backend_ok = check_backend_health()

if backend_ok:    
    st.success(f"Сервис online. Загрузите фото")
else:
    st.error(f"Backend недоступен: {BACKEND_URL}")
    st.stop()

try:
    models = load_models()

except Exception as error:
    st.error(f"Не удалось загрузить список моделей: {error}")
    st.stop()

available_models = [ model  for model in models  if model["weights_exists"] ]
all_models       = models

st.sidebar.header("Настройки")

if available_models:
    model_options = {
        f"{model['title']} ({model['name']})" : model["name"]
        for model in available_models
    }

    selected_model_label = st.sidebar.selectbox( "Модель", options = list(model_options.keys()) )
    selected_model_name = model_options[selected_model_label]

else:
    st.sidebar.warning("Файлы весов пока не найдены")
    selected_model_name = None

conf = st.sidebar.slider(
    "Confidence threshold",
    min_value = 0.05,
    max_value = 0.95,
    value     = 0.25,
    step      = 0.05
)

iou = st.sidebar.slider(
    "IoU threshold",
    min_value = 0.1,
    max_value = 0.95,
    value     = 0.7,
    step      = 0.05
)

with st.sidebar.expander("Модели детекци"):
    for model in all_models:
        st.write(f"**{model['title']}**")
        st.write(model["description"])
        st.write("weights_exists:", model["weights_exists"])
        st.divider()

uploaded_file = st.file_uploader( "Загрузите фотографию", type = ["jpg", "jpeg", "png", "bmp", "webp"] )

if uploaded_file is not None:
    source_image = Image.open(uploaded_file).convert("RGB")

    left_column, right_column = st.columns(2)

    with left_column:
        st.subheader("Исходное фото")
        st.image( source_image, use_container_width = True )

    run_button = st.button( "Запустить детекцию", type = "primary", disabled = selected_model_name is None )

    if run_button:
        with st.spinner("Выполняется детекция..."):
            try:
                result = send_prediction_request(
                    uploaded_file = uploaded_file,
                    model_name    = selected_model_name,
                    conf          = conf,
                    iou           = iou
                )

                annotated_image = decode_base64_image(result["image_base64"])

            except Exception as error:
                st.error(f"Ошибка при выполнении детекции: {error}")
                st.stop()

        with right_column:
            st.subheader("Результат детекции")
            st.image(annotated_image, use_container_width = True)

        st.subheader("Сводка")

        metric_1, metric_2, metric_3 = st.columns(3)

        metric_1.metric("Модель", result["model_name"])
        metric_2.metric("Обнаружено объектов", result["objects_count"])
        metric_3.metric("Повреждений", result["violation_count"])

        st.subheader("Найденные объекты")

        show_detections_table(result["detections"])

else:
    st.info("Загрузите фотографию ЛЭП для проверки")