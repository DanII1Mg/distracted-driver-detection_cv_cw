"""Приложение FastAPI. Загружает модель при старте, принимает фотографии и возвращает предсказания."""
import io
import os
import warnings
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from src.config import load_config
from src.predict import Predictor

MAX_UPLOAD = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(app):
    app.state.predictor = Predictor(load_config(os.environ.get('MODEL_CONFIG', 'configs/se_resnet18.yaml')),
                                    os.environ.get('MODEL_WEIGHTS'), os.environ.get('MODEL_DEVICE', 'cpu'))
    yield


app = FastAPI(title='Distracted Driver Detection', lifespan=lifespan)


@app.get('/health')
def health():
    return {'status': 'ready'}


@app.post('/predict')
def predict(file: UploadFile = File(...)):
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, 'Image exceeds 10 MiB')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                return app.state.predictor.predict(image)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(400, 'Invalid or oversized image')
