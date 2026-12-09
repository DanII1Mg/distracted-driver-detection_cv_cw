from pathlib import Path
from zipfile import ZipFile
import pandas as pd
import pytest
from src.prepare_data import prepare, ARCHIVE
from src.splits import read_splits


def test_restore_cache_and_keep_original_csv(tmp_path):
    splitdir=tmp_path/'splits';splitdir.mkdir()
    root=tmp_path/'data'
    cache=tmp_path/ARCHIVE
    before={}
    with ZipFile(cache,'w') as archive:
        archive.writestr('../../should_not_extract','unsafe')
        archive.writestr('imgs/test/unused.jpg','never extract')
        for name in ['train','val','test']:
            path=splitdir/f'{name}.csv'
            pd.DataFrame([dict(subject=name,classname='c0',img=f'{name}.jpg',label=0)]).to_csv(path,index=False)
            before[path]=path.read_bytes()
            archive.writestr(f'imgs/train/c0/{name}.jpg',b'fixture')
    prepare({'data':dict(root=str(root),splits=str(splitdir),strict_splits=False,archive_cache=str(cache))})
    for path, content in before.items():assert path.read_bytes()==content
    assert (root/'imgs/train/c0/test.jpg').is_file()
    assert not (root/'imgs/test').exists()
    assert not (tmp_path/'should_not_extract').exists()


def test_missing_original_split_rejected(tmp_path):
    with pytest.raises(FileNotFoundError,match='Restore original'):
        read_splits(tmp_path,tmp_path)
