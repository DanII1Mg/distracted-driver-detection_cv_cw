"""	По CSV определяет, какие фотографии нужны, и при необходимости восстанавливает их из архива Kaggle."""
import argparse
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile
from .config import load_config
from .splits import read_splits

ARCHIVE = 'state-farm-distracted-driver-detection.zip'


def prepare(config):
    data = config['data']
    root = Path(data['root'])
    root.mkdir(parents=True, exist_ok=True)
    splits, _ = read_splits(data['splits'], root, data['strict_splits'])
    required = [f'imgs/train/{c}/{i}' for df in splits.values() for c, i in zip(df.classname, df.img)]
    missing = [p for p in required if not (root / p).is_file()]
    if missing:
        archive = root / ARCHIVE
        if not archive.is_file():
            cache = Path(data['archive_cache'])
            if cache.is_file():
                shutil.copyfile(cache, archive)
            else:
                subprocess.check_call(['kaggle', 'competitions', 'download', '-c',
                                       'state-farm-distracted-driver-detection', '-p', str(root)])
        with ZipFile(archive) as z:
            if not set(missing).issubset(z.namelist()):
                raise ValueError('Archive does not contain required images')
            # Member names come from validated CSV identifiers, never from untrusted archive paths.
            for name in missing:
                z.extract(name, root)
    if not all((root / p).is_file() for p in required):
        raise FileNotFoundError('Dataset is incomplete')
    print('Images and immutable driver splits are ready.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    prepare(load_config(args.config))


if __name__ == '__main__':
    main()
