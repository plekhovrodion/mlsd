# Английский вокруг нас — проверка заданий по фото

«Английский вокруг нас» — проект обучающей игры для детей 2–7 лет. Ребёнок получает задание на русском языке, находит нужный предмет дома и фотографирует его. Игра проверяет находку и произносит английское слово, чтобы ребёнок связывал новое слово с реальным предметом и собственным действием.

Для проверки фотографии используется компьютерное зрение. Модель определяет, есть ли в кадре предмет из задания. При правильной находке игра засчитывает ответ, а при затруднении предлагает снять предмет ближе или попробовать другой ракурс.

Игра проектируется для работы в браузере на телефоне или планшете. Взрослый помогает выбрать безопасные задания с предметами, которые доступны дома. Проверка фото планируется на устройстве, с временной обработкой кадра.

## Установка и проверки

Нужен Python 3.11+.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"       # пакет photoquest_eval, pytest и pre-commit
pre-commit install            # хуки ruff и проверки файлов перед каждым коммитом
pre-commit run --all-files    # разовая проверка всего репозитория, как в CI
pytest                        # тесты метрик, калибровки порогов и инференса
```

Для запуска YOLO локально: `pip install -e ".[yolo]"`.

## Игра и сервис (ДЗ №4)

Модель работает в браузере (onnxruntime-web, WASM): фото не покидает устройство. Сервер раздаёт игру и модель и принимает события без фото. Схема и замеры — в [разделе 4 design doc](docs/ml_system_design_doc.md#4-внедрение).

| Часть | Где |
|---|---|
| Веб-клиент: камера, letterbox, ONNX, пороги, события, офлайн-кэш | [web/](web/) |
| Backend на FastAPI: `/api/v1/tasks`, `/api/v1/model/manifest`, `/api/v1/events`, `/health`, `/metrics` | [src/photoquest_api/](src/photoquest_api/) |
| Эталонный инференс на numpy + onnxruntime без Ultralytics | [src/photoquest_eval/onnx_infer.py](src/photoquest_eval/onnx_infer.py) |
| Сжатие модели FP16 / INT8 | [scripts/quantize_onnx.py](scripts/quantize_onnx.py) |
| Сверка браузера с Python и замер инференса на устройстве | [bench/](bench/) |
| Нагрузочный тест API | [loadtest/locustfile.py](loadtest/locustfile.py) |
| Результаты замеров и графики | [reports/hw4/](reports/hw4/) |

Для запуска скопируйте `yolo11s_hardneg_640_int8.onnx` в папку `models/`. Точный файл замеров лежит в [приватном датасете Kaggle](https://www.kaggle.com/datasets/rodionplekhov/photoquest-yolo11s-fp32-and-int8), для скачивания нужен доступ владельца. Его SHA-256 — `d99540aabfbbefb222924886cc5b56f7ef653ea2a6f1ac0f8a144ff091831006`.

INT8 используется в стенде для воспроизведения замеров. Полная проверка на Open Images показала спад AUC с 0,805 до 0,749. Для проверки игры на эталонной модели положите файл FP32 в `models/` и задайте `PHOTOQUEST_MODEL_FILE=yolo11s_hardneg_640.onnx` перед запуском Compose. [Результаты сравнения](reports/hw4/int8_eval/summary.csv)

FP32-версию можно взять из [выходных файлов обучения ДЗ №3](https://www.kaggle.com/code/rodionplekhov/photoquest-hw3-train-yolo11s/output), путь внутри результатов — `hw3_train_yolo11s_hardneg/export/yolo11s_hardneg_640.onnx`. При наличии FP32-файла и калибровочной выборки Open Images validation сжатую модель можно собрать локально. SHA-256 может отличаться при другой выборке или версии инструментов.

```bash
pip install -e ".[service,dev]" onnx
python scripts/quantize_onnx.py models/yolo11s_hardneg_640.onnx \
    --calibration data/raw/openimages/images --calibration-size 100 --seed 2026 --variants int8
```

Docker собирает JS и WASM из lock-файла и кладёт их в образ nginx. После запуска игра доступна на http://localhost:8088.

```bash
docker compose up --build -d --wait
curl -fsS http://localhost:8088/health
curl -fsS http://localhost:8088/api/v1/model/manifest
```

Без Docker установите `.[service]` на Python 3.11+, выполните `(cd bench && npm ci && npm run vendor)`, затем запустите `PHOTOQUEST_MODEL_FILE=yolo11s_hardneg_640_int8.onnx uvicorn photoquest_api.app:app --app-dir src`. Игра доступна на http://localhost:8000.

Для сквозной проверки возьмите `000000181499.jpg` из `val2017` в [датасете COCO 2017](https://www.kaggle.com/datasets/nikitamanaenkov/microsoft-coco-2017) и положите его в `data/raw/model_eval/`.

```bash
(cd bench && npm ci && npx playwright install chromium && \
    node e2e.mjs --photo ../data/raw/model_eval/000000181499.jpg)
```

Для сверки с Python и замеров подготовьте локальные фото и аннотации COCO. Команда ниже создаёт файл эталонных score для браузера. Полный прогон замеров использовал 704 фото для parity.

```bash
python scripts/reference_scores.py --model models/yolo11s_hardneg_640_int8.onnx \
    --thresholds reports/hw3/kaggle_eval_v3/thresholds_yolo11s_hardneg_640.json \
    --images data/raw/model_eval --out bench/results/raw/reference_int8_640.json
cd bench
node parity.mjs --model yolo11s_hardneg_640_int8.onnx --images ../data/raw/model_eval \
    --reference results/raw/reference_int8_640.json --limit 704
node inference-bench.mjs --models yolo11s_hardneg_640_int8.onnx:640 \
    --images ../data/raw/model_eval --throttle 1,4
node first-load.mjs --network 20/10/40,10/5/60,4/2/150 --out ../reports/hw4/first_load.json
cd .. && pip install -e ".[loadtest]"
locust -f loadtest/locustfile.py --host http://localhost:8088 --headless --processes 4 \
    --csv bench/results/raw/locust --csv-full-history
```

## Документы

- [Design doc](docs/ml_system_design_doc.md) — цели, методология, этапы, подготовка пилота, риски и журнал решений.
- [Сравнение готовых моделей (ДЗ №2)](reports/eda/model_comparison.md).
- [Обучение и оценка baseline и основной модели (ДЗ №3)](reports/hw3/model_training.md), [источники данных и лицензии](reports/hw3/data_sources.md).

## Ноутбуки ДЗ №3

Ноутбуки собираются скриптом `notebooks/build_notebooks.py` и запускаются на Kaggle (GPU T4, Internet On). Каждый ставит пакет `photoquest_eval` из ветки `hw_3`. Порядок запуска:

| № | Ноутбук | Что делает | Входные данные |
|---|---|---|---|
| 1 | `02_train_yolo11n.ipynb` | Дообучение YOLO11n на COCO train | COCO 2017 |
| 2 | `04_train_yolo11n_hardneg.ipynb` | Дообучение YOLO11n на COCO train и трудных негативах Open Images train | COCO 2017 |
| 3 | `05_train_yolo11s_hardneg.ipynb` | То же для YOLO11s (основная модель) | COCO 2017 |
| 4 | `03_evaluate_models.ipynb` | Оценка всех моделей, пороги, ONNX | COCO 2017 и выводы ноутбуков 1–3 |
| 5 | `06_crop_verification.ipynb` | Вторая ступень: проверка выреза MobileCLIP-S0 | COCO 2017 и вывод ноутбука 2 |

Ноутбуки 1–3 независимы и могут идти параллельно. Результаты оценки сохранены в [reports/hw3/kaggle_eval_v3/](reports/hw3/kaggle_eval_v3/).
