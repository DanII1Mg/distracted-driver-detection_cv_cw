"""No real Drive access: test cache, download and failure handling locally."""
import sys
import pickle
from types import SimpleNamespace
import pytest
import torch
from src.predict import get_weights


def test_local_weights_need_no_url(tmp_path):
    path = tmp_path / 'old_best.pth'
    path.write_bytes(b'existing')
    assert get_weights({'model': {'type': 'se_resnet18'}}, path) == path


def test_download_cached_and_new_link_separated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []
    def download(url, output, **kwargs):
        calls.append(url)
        torch.save({'fc.weight': torch.zeros(10, 512)}, output)
        return output
    monkeypatch.setitem(sys.modules, 'gdown', SimpleNamespace(download=download))
    config = {'model': {'type': 'se_resnet18'}, 'inference': {'drive_url': 'https://drive.google.com/file/d/first/view'}}
    path = get_weights(config)
    assert path.is_file()
    assert get_weights(config) == path
    assert len(calls) == 1
    config['inference']['drive_url'] = 'https://drive.google.com/file/d/second/view'
    assert get_weights(config) != path
    assert len(calls) == 2


def test_invalid_download_not_cached(tmp_path, monkeypatch):
    def download(url, output, **kwargs):
        from pathlib import Path
        Path(output).write_text('<html>access denied</html>')
        return output
    monkeypatch.setitem(sys.modules, 'gdown', SimpleNamespace(download=download))
    config = {'inference': {'drive_url': 'https://drive.google.com/file/d/first/view'}}
    path = tmp_path / 'best.pth'
    with pytest.raises(pickle.UnpicklingError):
        get_weights(config, path)
    assert not path.exists()
    assert not path.with_suffix('.download').exists()


def test_missing_source_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match='drive_url'):
        get_weights({}, tmp_path/'missing.pth')
