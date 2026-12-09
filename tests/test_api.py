import io
import sys
import shutil
from types import SimpleNamespace
import yaml
from pathlib import Path
import pytest
import torch
from PIL import Image

pytest.importorskip('fastapi')
pytest.importorskip('multipart')
from fastapi.testclient import TestClient
from src.models import create_model
from service.app import app


@pytest.mark.parametrize('use_drive', [False, True])
def test_api_health_prediction_and_invalid_upload(tmp_path, monkeypatch, use_drive):
    weights=tmp_path/'best.pth'
    torch.save(create_model('se_resnet18',16,pretrained=False).state_dict(),weights)
    monkeypatch.setenv('MODEL_CONFIG',str(Path(__file__).resolve().parents[1]/'configs/se_resnet18.yaml'))
    monkeypatch.setenv('MODEL_WEIGHTS',str(weights))
    monkeypatch.setenv('MODEL_DEVICE','cpu')
    calls = []
    if use_drive:
        config_path = Path(__file__).resolve().parents[1]/'configs/se_resnet18.yaml'
        config = yaml.safe_load(config_path.read_text())
        config['inference']['drive_url'] = 'https://drive.google.com/file/d/example/view'
        run_config = tmp_path / 'inference.yaml'
        run_config.write_text(yaml.safe_dump(config))
        monkeypatch.setenv('MODEL_CONFIG', str(run_config))
        monkeypatch.delenv('MODEL_WEIGHTS')
        monkeypatch.chdir(tmp_path)
        def download(url, output, **kwargs):
            calls.append(url)
            shutil.copyfile(weights, output)
            return output
        monkeypatch.setitem(sys.modules, 'gdown', SimpleNamespace(download=download))
    data=io.BytesIO()
    Image.new('RGB',(64,64)).save(data,format='PNG')
    with TestClient(app) as client:
        assert client.get('/health').json()=={'status':'ready'}
        result=client.post('/predict',files={'file':('image.png',data.getvalue(),'image/png')})
        assert result.status_code==200
        assert len(result.json()['probabilities'])==10
        assert client.post('/predict',files={'file':('bad.jpg',b'not an image','image/jpeg')}).status_code==400
        assert client.post('/predict',files={'file':('big.jpg',b'x'*(10*1024*1024+1),'image/jpeg')}).status_code==413

    if use_drive:
        assert len(calls) == 1
