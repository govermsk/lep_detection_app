# Детекция повреждений и элементов ЛЭП

Автор: Варивода Сергей (tg: @varivodasergei, e-mail: puncher@mail.ru)

Учебный проект по направлению **CV Detection**.

Цель проекта — обучить модель детекции объектов для изображений воздушных линий электропередачи и реализовать веб-приложение, позволяющее пользователю загружать изображение, выбирать модель и получать результат детекции с bounding boxes.

## Задача

Модель детектирует 8 классов объектов:

| Класс | Описание |
|---|---|
| `vibration_damper` | Виброгаситель |
| `festoon_insulators` | Гирлянда стеклянных / фарфоровых изоляторов |
| `polymer_insulators` | Гирлянда полимерных изоляторов |
| `traverse` | Траверса |
| `nest` | Гнездо |
| `bad_insulator` | Отсутствующий изолятор |
| `damaged_insulator` | Повреждённый изолятор |
| `safety_sign+` | Табличка / знак безопасности |

Классы `nest`, `bad_insulator`, `damaged_insulator` в приложении дополнительно считаются нарушениями.

## Датасет

Исходный датасет предоставлен в формате COCO

После проверки и подготовки:

| Показатель | Значение |
|---|---:|
| Количество изображений | 7988 |
| Количество аннотаций | 38642 |
| Количество классов | 8 |
| Изображений без аннотаций | 4 |
| Train images | 6390 |
| Val images | 1598 |

При подготовке датасета bbox, выходящие за границы изображения, были обрезаны по границам изображения. После clipping не было потеряно ни одной аннотации

## Модели

Для обучения использовался фреймворк **Ultralytics YOLO**.

В приложении доступны две модели:

| Режим | Модель | Image size | Epochs | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Назначение |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `fast` | `YOLO11n` | 640 | 30 | 0.7526 | 0.5272 | 0.7810 | 0.6874 | Быстрая интерактивная детекция |
| `accurate` | `YOLO11s` | 960 | 40 | 0.8679 | 0.6419 | 0.8484 | 0.8153 | Более точная финальная детекция |

Основная модель проекта — `accurate`, так как она дала лучший результат по метрике `mAP@0.5`.

Быстрая модель `fast` используется для демонстрации возможности выбора между более лёгким и более точным вариантом модели.

## Архитектура приложения

Приложение состоит из двух частей: фронтэнд и бэкэнд

```text
Пользователь <-> Streamlit frontend <-> FastAPI backend <-> YOLO model <-> Результат детекции
```

Backend реализован на **FastAPI**.

Frontend реализован на **Streamlit** с использованием стандартных компонентов библиотеки.<BR>
Интерфейс предназначен для демонстрации работы ML-сервиса: загрузки изображения, выбора модели, настройки параметров детекции и просмотра результатов.

## Возможности приложения

- загрузка изображения пользователем
- выбор модели из списка
- настройка confidence threshold
- настройка IoU threshold
- отображение изображения с bounding boxes
- отображение таблицы найденных объектов
- подсчёт найденных объектов
- подсчёт обнаруженных нарушений

## Backend

Backend содержит следующие эндпойнты:

| Endpoint | Метод | Назначение |
|---|---|---|
| `/` | GET | Информация о сервисе |
| `/health` | GET | Проверка работоспособности backend |
| `/models` | GET | Список доступных моделей |
| `/predict` | POST | Детекция объектов на изображении |

+Swagger (/docs)

## Локальный запуск

Перед запуском нужно активировать Python-окружение, в котором установлены зависимости проекта.
Разработка велась в micromamba, так что рекомендуется именно она

Пример:

```cmd
micromamba activate DLS_CV_WIN_PIP
```

### 1. Запуск backend

Бэкэнд запускается с помощью сервиса который для него и создаем.

Нужно создать файл /etc/systemd/system/lep-backend.service и поместить в него следующий код (модифицируем пути к файлам если надо):

```cmd
[Unit]
Description=LEP Detection FastAPI backend
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=root
WorkingDirectory=/root/apps/lep_detection_app/backend
ExecStart=/root/micromamba/envs/lep_detection/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8002
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Перечитываем systemd: systemctl daemon-reload

Включаем автозапуск: systemctl enable lep-backend.service

Делаем первый ручной запуск: systemctl start lep-backend.service

Backend будет доступен по адресу:

```text
http://127.0.0.1:8002
```

### 2. Запуск frontend

Фронтэнд тоже запускается с помощью сервиса

Нужно создать файл /etc/systemd/system/lep-frontend.service . И поместить в него следующий код (модифицируем пути к файлам если надо):
```
[Unit]
Description=LEP Detection Streamlit frontend
After=network-online.target lep-backend.service
Wants=network-online.target lep-backend.service

[Service]
Type=simple
User=root
WorkingDirectory=/root/apps/lep_detection_app/frontend
ExecStart=/root/micromamba/envs/lep_detection/bin/python -m streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```
Обращаю внимание что использую несколько нестандартные номера портов, так как стандартные частично уже заняты другими сервисами на этом VPS

Перечитываем systemd: systemctl daemon-reload

Включаем автозапуск: systemctl enable lep-frontend.service

Делаем первый ручной запуск: systemctl start lep-frontend.service

Streamlit-приложение будет доступно по адресу:

```text
http://localhost:8501
```

для доступа снаружи открываем порт в файрволе:
```text
ufw allow 8501/tcp
```
Если порт открыт то будет и доступ из интернета.
Адрес размещения в моём случае: http://195.226.92.80:8501


## Структура проекта

```text
lep_detection_app/
    backend/
        app/
            __init__.py
            main.py
            model_registry.py
            yolo_service.py
        models/
            yolo11s_baseline_best.pt
            yolo11n_fast_best.pt
        requirements.txt

    frontend/
        streamlit_app.py
        requirements.txt

    DLS_CV_varivodasergei_final.ipynb
    .gitignore
    README.md
```


