# Distracted Driver Detection

Модульный перенос курсового проекта State Farm: ResNet18 и ResNet18 + SE, обучение в Google Colab, ClearML, Docker и FastAPI. Полное обучение выполняет пользователь на GPU Colab. Проект не содержит заново обученных моделей или вымышленных результатов.

## Быстрый запуск в Colab

1. Распакуйте ZIP для просмотра проекта. Загрузите **сам ZIP** `distracted-driver-detection.zip` в `/MyDrive/distracted_driver_detection/` на Google Drive.
2. В прежней папке Drive должны оставаться `splits/train.csv`, `val.csv`, `test.csv`; существующие `.pth` — в `weights/`. Если CSV нет, восстановите их из исходного baseline/ClearML. Проект намеренно не генерирует новые разбиения.
3. Откройте `notebooks/colab_train.ipynb` в Colab, выберите GPU. Выполняйте ячейки сверху вниз. Ноутбук развернёт код из ZIP в `/content/distracted-driver-detection`.
4. Разрешите доступ к секретам Colab: `CLEARML_API_ACCESS_KEY`, `CLEARML_API_SECRET_KEY`; `KAGGLE_API_TOKEN` нужен только для скачивания при отсутствии архива. Для Kaggle предварительно примите условия соревнования.
5. Выберите `EXPERIMENT = 'se_resnet18'` или `'baseline'`. Запустите последнюю обучающую ячейку. Каждая новая попытка создаёт независимый запуск и новые файлы, прежние веса сохраняются.

Вместо ZIP можно указать собственный `REPO_URL` в ноутбуке. GitHub-репозиторий проект автоматически не создаёт. Исходный ноутбук не является управляющим: «Выполнить все» повторяет исторические эксперименты.

## Что сохранено из исследования

`notebooks/main_resnet18_experiments.ipynb` скопирован **побайтно**, включая комментарии, заголовки, EDA, графики, ошибки в выводе и сохранённые результаты. Запрошенный `/mnt/data` недоступен на этом компьютере; найден одноимённый файл в Downloads. Его происхождение и SHA256 находятся в `docs/source_manifest.json`. Проверка хеша включена в тесты. Индекс заголовков — `docs/notebook_index.md`.

Из ячейки 109 перенесены `DriverDataset`, `SEBlock`, `AttentionBasicBlock`, `train_one_epoch`, `validate`, `get_predictions`, `show_predictions`. Тесты сверяют модели и численные результаты с определениями в исходном ноутбуке, включая строгую загрузку совместимого `state_dict`.

Условия baseline и SE в YAML совпадают, кроме типа модели и названия запуска:

| Условие | Значение |
|---|---|
| Начальные веса | `ResNet18_Weights.DEFAULT` (ImageNet), обучение всех слоёв |
| Классы | c0–c9, исходный порядок |
| Seed | 42, Python / NumPy / PyTorch / CUDA |
| Вход | RGB, Resize 224×224 |
| Train augmentation | RandomRotation(5), ColorJitter(brightness=0.1, contrast=0.1) |
| Normalize | mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225] |
| Batch / workers | 32 / 2, shuffle только Train |
| Оптимизатор | AdamW, lr=1e-4, weight_decay=1e-4 |
| Обучение | 5 эпох, CrossEntropy, без AMP, scheduler, clipping, early stopping или заморозки |
| Выбор лучшей модели | строгое улучшение F1-macro на Validation, все 10 labels, zero_division=0 |
| SE | 8 блоков во всех layer1–4, reduction=16, Linear со смещением |
| Позиция внимания | после conv2/bn2, **до** сложения с identity |

Проект поддерживает два варианта: baseline и SE. Исходный исследовательский ноутбук сохранён полностью; дополнительные варианты из его исторического кода в модулях проекта не используются. Исторический baseline task ID: `ed53d0c86a584b42a5d8ab173a7ee727`, Validation F1=0.8960211873825272. Сообщённый в предыдущем чате SE F1=0.901145 относится к историческому обучению, не к выполненным здесь smoke tests.

Повторный запуск в чистом процессе не гарантирует точного воспроизведения исторических метрик: старый baseline выполнялся после исследовательских ячеек, потреблявших RNG, а версии библиотек и GPU могут отличаться. В выводе исходного ноутбука указана PyTorch 2.14.1+cu130; локальные версии проверки записаны в `docs/verification.json`. Алгоритмы, архитектуры, параметры и split CSV при переносе сохранены; полную эквивалентность качества проверяют реальным Colab-обучением.

## Структура

```text
distracted-driver-detection/
├── configs/                  # baseline, SE, Docker
├── notebooks/                # оригинал и два управляющих ноутбука
├── src/
│   ├── models/               # SE / ResNet18
│   ├── dataset.py            # исходный Dataset
│   ├── splits.py             # проверка CSV и групп водителей
│   ├── prepare_data.py        # локальный архив / Drive cache / Kaggle
│   ├── transforms.py         # исходная предобработка
│   ├── losses.py             # исходный CrossEntropyLoss
│   ├── engine.py             # исходные циклы train / validate / predict
│   ├── train.py              # конфиги, orchestration, checkpoints
│   ├── metrics.py            # отчёты, ошибки, метрики по водителям
│   ├── evaluate.py           # отдельная val / финальная test оценка
│   ├── predict.py            # отдельное изображение / общий Predictor
│   ├── tracking.py           # ClearML
│   └── visualization.py      # исходный просмотр изображений
├── service/app.py            # FastAPI
├── tests/                    # parity, утечки, train/resume, API, архив
├── splits/, weights/, results/
├── Dockerfile.train
├── Dockerfile.inference
└── docker-compose.yml
```

## Разбиения и данные

CSV имеют колонки `subject,classname,img,label`. Ожидается исходное разбиение: Train 14316 изображений / 16 водителей; Validation 4105 / 5; Test 4003 / 5. Проверяются размеры, все классы, метки, дубликаты и непересечение водителей/изображений. Порядок строк не меняется. SHA256 каждого CSV сохраняется в результатах и ClearML. Исторические CSV и веса в ZIP не включены: на этом компьютере они не найдены, используются существующие файлы Drive.

Изображения читаются из `<data.root>/imgs/train/<classname>/<img>`. Поле `image_path` строится заново, поэтому пути CSV из Colab не привязывают проект к одной машине. `prepare_data` использует имеющиеся изображения, затем локальный ZIP, кэш ZIP на Drive, затем Kaggle. Извлекаются только необходимые именованные изображения из размеченной `imgs/train`, Kaggle `imgs/test` не извлекается. Test CSV проверяется как метаданные для исключения утечек; training не создаёт test DataLoader и не открывает test изображения.

`strict_splits: false` предусмотрен для синтетических smoke tests и другого датасета; не отключайте эту проверку в исходных экспериментах.

## Установка и команды

Python ≥3.10. В Colab сохраняйте совместимую предустановленную пару torch/torchvision. В самостоятельной среде установите совместимую пару для своего CPU/CUDA, затем:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-inference.txt -r requirements-dev.txt
python -m src.prepare_data --config configs/se_resnet18.yaml
python -m src.train --config configs/se_resnet18.yaml
```

Команды выполняются из корня проекта. Пути по умолчанию в YAML — для Colab. Для локального запуска скопируйте YAML и замените `data.root`, `data.splits`, `data.archive_cache`, `output.weights`, `output.results`. Допускаются `${ENV_VAR}` в значениях. Для CPU явно задайте `training.device: cpu`; на обычном ноутбуке полное обучение не требуется. Для offline режима задайте `tracking.enabled: false`.

### Результаты и продолжение

На Drive сохраняются:

- `weights/<model>_<run_id>_best.pth` — совместимый с историческим кодом raw `state_dict` лучшей эпохи;
- `weights/<model>_<run_id>_last.pt` — полное состояние последней завершённой эпохи: модель, AdamW, RNG, история, config, хеши CSV и лучшие веса;
- `results/<run_id>/` — конфигурация, версии, split manifest, история, summary, классификационный отчёт, метрики водителей, ошибки, предсказания, вероятности, матрицы ошибок NPY/PNG.

```bash
python -m src.train --config configs/se_resnet18.yaml --resume /path/to/se_resnet18_RUN_last.pt
```

Для продолжения используйте доверенный собственный `_last.pt`: он содержит Python/NumPy-состояния и загружается с `weights_only=False`. Модель и CSV должны совпадать, можно увеличить число эпох. Прерванная посреди эпоха выполняется заново с последней завершённой. Старые `.pth` не содержат optimizer/RNG и подходят для inference/evaluation, но не точного продолжения обучения. Checkpoint сохраняется локально/на Drive; в ClearML загружаются лучшие веса и отчёты. Продолжение создаёт отдельную ClearML-задачу с прежней локальной историей; в локальных результатах используется прежний run_id.

Запись весов выполняется через временный файл и замену. Это снижает риск неполного файла; файловая система Drive и смена GPU/версий не гарантируют побитового воспроизведения. На синтетических CPU-данных отдельно проверено совпадение продолженного и непрерывного обучения.

### Автоматическое скачивание весов с Google Drive

В YAML выбранной модели укажите ссылку на **конкретный файл `_best.pth`**, например:

```yaml
inference:
  drive_url: "https://drive.google.com/file/d/FILE_ID/view?usp=sharing"
```

Ссылку копируете из Drive после выбора эксперимента по Validation. Для этого простого способа скачивания у файла должен быть разрешён просмотр всем, у кого есть ссылка; программа не входит в Google-аккаунт. Настройки доступа самостоятельно не меняются. Для закрытого файла используйте ручное скачивание и `--weights`.

Установите `requirements-inference.txt`, затем:

```bash
python -m src.predict --config configs/se_resnet18.yaml --image /path/image.jpg
MODEL_CONFIG=configs/se_resnet18.yaml uvicorn service.app:app --host 127.0.0.1 --port 8000
```

Оба варианта скачивают файл при первом запуске и затем читают локальную копию из `weights/`. Имя содержит тип модели и хеш ссылки. Новая ссылка создаёт отдельную копию. Если содержимое файла обновлено по прежней ссылке, удалите его локальную копию для повторного скачивания. Существующий `--weights` или `MODEL_WEIGHTS` имеет приоритет; если указанный путь отсутствует и ссылка задана, скачивание выполняется в этот путь.

Автоматизируется скачивание выбранного файла, а не поиск лучшего эксперимента среди всех запусков. `_best.pth` уже выбран обучением по Validation F1. Baseline и SE должны ссылаться на свои веса. Архитектура проверяется при строгой загрузке параметров. В контейнере локальный кэш сохраняется через volume `./weights:/app/weights`.

Реальная загрузка с вашего Drive требует вашей ссылки. Без неё можно использовать прежний локальный режим; обучение от этого параметра не зависит.

### Оценка существующих весов

При `tracking.enabled: true` команда `src.evaluate` автоматически создаёт отдельную задачу ClearML типа Testing: метрики Validation/Test, матрица ошибок, таблицы по классам и водителям, все файлы отчёта, проверенные веса и их SHA256. Это не новое обучение. При ошибке отправки локальные отчёты остаются сохранёнными.

Для уже выполненной оценки можно загрузить сохранённые результаты без пересчёта:

```python
from src.tracking import log_evaluation
print(log_evaluation(test_output))  # путь к папке с evaluation.json
```

Функция явно отправляет отчёт независимо от `tracking.enabled`; переключатель применяется автоматическим вызовом из `src.evaluate`. Нужны ключи ClearML в окружении и доступ к файлу весов, указанному в evaluation.json. Повторный вызов создаёт новую задачу.


Укажите правильный конфиг архитектуры: baseline для исходного baseline `.pth`, SE для SE `.pth`. Имена параметров исходной модели сохранены. Новое обучение и ImageNet-загрузка при оценке не запускаются.

```bash
python -m src.evaluate --config configs/se_resnet18.yaml --weights /path/best.pth --output results/val_review
python -m src.predict --config configs/se_resnet18.yaml --weights /path/best.pth --image /path/image.jpg
```

По умолчанию используется Validation; выходная папка оценки должна быть новой. Только после окончательного выбора архитектуры и параметров:

```bash
python -m src.evaluate --config configs/se_resnet18.yaml --weights /path/best.pth --split test --final-test --output results/final_test
```

Отдельный notebook `colab_evaluate.ipynb` предоставляет тот же интерфейс. Не используйте финальный Test для следующего выбора гиперпараметров.

## ClearML

Секреты поступают из окружения или панели ключей Colab. Пример имён переменных — `.env.example`, значений ключей в проекте нет. Каждое новое обучение регистрирует отдельную задачу, конфиг, размеры/водителей/хеши CSV, split artifacts, Train/Validation loss, accuracy, macro F1, лучшую модель, отчёты и confusion matrix. При ошибке загрузки артефакта запуск завершается ошибкой; локальные результаты остаются на Drive. Проверка реальной отправки в ClearML требует пользовательских ключей и выполняется в Colab.

## Docker

Colab запускает Python напрямую, Docker там не нужен. Для training-контейнера нужен Linux/совместимый сервер с NVIDIA GPU и настроенным NVIDIA Container Toolkit. На Mac контейнер с CUDA не заменяет GPU Colab. Docker training использует явный базовый образ PyTorch 2.5.1/CUDA 12.4, поэтому его окружение отличается от исторического Colab; для строгого повторения сначала согласуйте версии.

```bash
cp .env.example .env
# Заполните .env ключами; поместите исходные CSV в ./splits, данные в ./data
# Для offline ClearML измените tracking.enabled в configs/docker_se.yaml

docker compose build train
docker compose run --rm train python -m src.prepare_data --config configs/docker_se.yaml
docker compose run --rm train
```

Контейнер использует тот же training-код и сохраняет файлы через volumes. Compose требует поддержку `gpus: all` (Docker Compose 2.30+). Не публикуйте `.env`.

### FastAPI / inference

```bash
# В configs/se_resnet18.yaml задайте inference.drive_url выбранного файла _best.pth
# Для другой архитектуры измените MODEL_CONFIG в compose

docker compose up --build inference
curl http://localhost:8000/health
curl -F 'file=@/path/image.jpg' http://localhost:8000/predict
```

Либо без Docker:

```bash
MODEL_CONFIG=configs/se_resnet18.yaml MODEL_WEIGHTS=/path/best.pth uvicorn service.app:app --host 127.0.0.1 --port 8000
```

`/docs` — Swagger. `/predict` возвращает label, class_id, class_name, confidence и десять вероятностей. Веса загружаются один раз при старте и проверяются строго; ошибка загрузки прерывает запуск. Сервис по умолчанию CPU, принимает изображения до 10 MiB и отклоняет некорректные изображения. Это учебный классификатор отдельных кадров; временная обработка видео в проект не входит.

Проверка Docker inference на Mac выполнена: образ собран, `/health` отвечает, `/predict` обрабатывает `example.jpg` и возвращает `c0 — Safe driving`. Для JPEG вероятность составила 0.826464 в контейнере и 0.829352 локально: разные JPEG-декодеры дают немного разные пиксели. При одинаковом подготовленном входном тензоре максимальная разница вероятностей — 5.96e-7. Подробности окружений записаны в `docs/verification.json`. Обучение в Docker на NVIDIA GPU не проверялось.

## Проверки

```bash
python -m compileall -q src service tests
python -m pytest -q
```

Тесты не скачивают ImageNet или Kaggle, не обучают на исходном датасете и не обращаются в ClearML. Проверяются исходный хеш ноутбука, точное совпадение моделей и циклов с исходным кодом, предобработка, условия baseline/SE, защита от утечек, восстановление архива, синтетическое обучение SE и продолжение, inference и API. Для API установите `requirements-inference.txt` и `requirements-dev.txt`; иначе API-тест пропускается. Итоги реально выполненных проверок и ограничения — `docs/verification.json`.
