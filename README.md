# Distracted Driver Detection

Учебный проект по классификации действий водителя по одному RGB-изображению. Сравниваются ResNet18 с весами ImageNet и ResNet18 с канальным вниманием Squeeze-and-Excitation. Обе модели решают задачу классификации на десять классов State Farm.

| Модель | Accuracy на Validation | F1-macro на Validation | Accuracy на Test | F1-macro на Test |
|---|---:|---:|---:|---:|
| ResNet18 | 89,79% | 89,60% | **85,71%** | **85,72%** |
| ResNet18 + SE | **90,38%** | **90,11%** | 83,19% | 82,39% |

В [REPORT.md](REPORT.md) описаны разбиение по водителям, устройство моделей и анализ результатов.

## Проверить модель на фотографии

Команды выполняются из корня проекта. На macOS подойдёт Python 3.12.

### macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-inference.txt
python -m src.predict --config configs/se_resnet18.yaml --image example.jpg
```

### Windows

Откройте PowerShell в корне проекта. Для запуска понадобится Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-inference.txt
.\.venv\Scripts\python.exe -m src.predict --config configs/se_resnet18.yaml --image example.jpg
```

Чтобы запустить API в Windows, выполните:

```powershell
.\.venv\Scripts\python.exe -m uvicorn service.app:app --port 8000
```

Откройте [Swagger UI](http://127.0.0.1:8000/docs) и загрузите изображение через `POST /predict`.

Команда выводит класс, уверенность модели и вероятности всех десяти классов. При первом запуске она использует ссылку Google Drive из `inference.drive_url` и кеширует веса в `weights/`. Чтобы указать локальный файл, добавьте `--weights /path/to/model_best.pth`. Для baseline используйте `configs/baseline.yaml` и соответствующие ей веса.

## Запустить API

```bash
uvicorn service.app:app --port 8000
```

Docker запускает тот же API на CPU.

```bash
docker compose up --build inference
```

В браузере загрузите изображение в `POST /predict` через [Swagger UI](http://127.0.0.1:8000/docs). Для проверки из терминала подойдут следующие команды.

```bash
curl -F 'file=@example.jpg' http://127.0.0.1:8000/predict
curl http://127.0.0.1:8000/health
```

Оба варианта по умолчанию загружают SE. Для локального запуска конфиг можно задать переменной `MODEL_CONFIG`, путь к весам — `MODEL_WEIGHTS`.

## Повторить обучение или оценку в Colab

1. Откройте [colab_train.ipynb](notebooks/colab_train.ipynb) для обучения или [colab_evaluate.ipynb](notebooks/colab_evaluate.ipynb) для оценки готовых весов. Выберите GPU и подключите Google Drive.
2. Положите исходные `train.csv`, `val.csv`, `test.csv` в папку `MyDrive/distracted_driver_detection/splits/`. Для кода укажите `REPO_URL` или положите `distracted-driver-detection.zip` в `MyDrive/distracted_driver_detection/`. Для ZIP используйте один уровень вложенности `distracted-driver-detection/`. В старой версии `colab_train.ipynb` при запуске из ZIP исправьте строку на `archive = PROJECT_DIR / 'distracted-driver-detection.zip'`.
3. Поместите архив `state-farm-distracted-driver-detection.zip` рядом с папкой `splits/` или задайте в секретах Colab `KAGGLE_API_TOKEN` для скачивания. Для ClearML добавьте `CLEARML_API_ACCESS_KEY` и `CLEARML_API_SECRET_KEY` либо установите в ноутбуке `USE_CLEARML = False`.
4. Укажите `EXPERIMENT = 'baseline'` или `'se_resnet18'` и выполните подготовку данных. В учебном ноутбуке запускайте ячейку с `RESUME` из раздела «Запуск GPU-обучения». Ячейки с историческими именами весов нужны для воспроизведения отдельных оценок.
5. Для оценки укажите точный путь к `*_best.pth` в `WEIGHTS`. Выберите `SPLIT = 'val'` для проверки качества или `SPLIT = 'test'` и `FINAL_TEST = True` для финальной оценки.

Лучшие по Validation F1-macro веса сохраняются в `weights/*_best.pth`. Для продолжения обучения укажите `*_last.pt` в `RESUME`. История, метрики, матрицы ошибок и таблицы записываются в папку `results/` на Drive.

## Где посмотреть результаты

- [Исследовательский ноутбук](notebooks/main_resnet18_experiments.ipynb) содержит анализ данных, обучение baseline и примеры ошибок на Validation.
- Сохранённые выводы [ноутбука Colab](notebooks/colab_train.ipynb) содержат повторную оценку Validation и финальные результаты Test для обеих моделей.
- ClearML, оценки Test — [ResNet18](https://app.clear.ml/projects/0911436936f14f1b9c0e2e2b57504cb7/tasks/1c16ba0b75ec4370aba41f57e898dd29/output/log) и [ResNet18 + SE](https://app.clear.ml/projects/0911436936f14f1b9c0e2e2b57504cb7/tasks/8f5918dab8da4f8a99c8fda7ed1d5ed5/output/log).

Модели находятся в `src/models/`, конфиги — в `configs/`. Точки входа — `src.prepare_data`, `src.train`, `src.evaluate`, `src.predict` и `service.app`.

Чтобы запустить проверки кода, установите зависимости API и тестов.

```bash
python -m pip install -r requirements-inference.txt -r requirements-dev.txt
python -m pytest -q
```
