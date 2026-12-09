"""Configuration paths are relative to the working directory; environment variables expand."""
import os
from pathlib import Path
import yaml


def load_config(path):
    value = yaml.safe_load(os.path.expandvars(Path(path).read_text()))
    
    if not isinstance(value, dict):
        raise ValueError('Configuration must be a mapping')
    
    if value['model']['type'] not in {'baseline_resnet18', 'se_resnet18'}:
        raise ValueError('Unknown model type')
    
    if value['training']['loss'] not in {'cross_entropy'}:
        raise ValueError('Unknown loss')
    
    for key in ('epochs', 'batch_size'):
        if value['training'][key] < 1:
            raise ValueError(f'{key} must be positive')
    
    return value
