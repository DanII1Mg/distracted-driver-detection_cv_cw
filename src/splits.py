"""Читает train.csv, val.csv и test.csv, строит пути к JPEG и проверяет, что водители и кадры не пересекаются между выборками."""
import hashlib
from itertools import combinations
from pathlib import Path
import pandas as pd
from .constants import CLASS_NAMES

EXPECTED = {'train': (14316, 16), 'val': (4105, 5), 'test': (4003, 5)}


def validate_splits(splits, strict=True):
    for name, df in splits.items():
        columns = ['subject', 'classname', 'img', 'label']
        if not set(columns).issubset(df.columns) or df.empty:
            raise ValueError(f'{name}: missing columns or empty split')
        if df[columns].isna().any().any() or df.duplicated(['classname', 'img']).any() or df['img'].duplicated().any():
            raise ValueError(f'{name}: null or duplicate rows')
        if not df.classname.isin(CLASS_NAMES).all():
            raise ValueError(f'{name}: invalid class')
        if not (df.label == df.classname.str[1:].astype(int)).all():
            raise ValueError(f'{name}: inconsistent label')
        for column in ('img', 'subject'):
            if not df[column].map(lambda x: isinstance(x, str) and x not in {'.', '..'} and '/' not in x and '\\' not in x).all():
                raise ValueError(f'{name}: unsafe identifier')
        if strict and (len(df), df.subject.nunique()) != EXPECTED[name]:
            raise ValueError(f'{name}: expected {EXPECTED[name]} rows/drivers')
        if strict and set(df.label) != set(range(10)):
            raise ValueError(f'{name}: expected all 10 classes')
    for (a, x), (b, y) in combinations(splits.items(), 2):
        if not set(x.subject).isdisjoint(y.subject) or not set(x.img).isdisjoint(y.img):
            raise ValueError(f'Leakage between {a} and {b}')


def read_splits(directory, data_dir, strict=True):
    splits, metadata = {}, {}
    for name in EXPECTED:
        path = Path(directory) / f'{name}.csv'
        if not path.is_file():
            raise FileNotFoundError(f'Restore original baseline CSV from Drive/ClearML: {path}')
        df = pd.read_csv(path)
        splits[name] = df
        metadata[name] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                          'images': len(df), 'drivers': sorted(df.subject.unique().tolist())}
    validate_splits(splits, strict)
    for df in splits.values():
        df['class_name'] = df.classname.map(CLASS_NAMES)
        df['image_path'] = [str(Path(data_dir) / 'imgs' / 'train' / c / i) for c, i in zip(df.classname, df.img)]
    return splits, metadata
