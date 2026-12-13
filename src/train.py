"""	Управляет всем обучением: собирает модель, данные и AdamW, 
запускает эпохи, сохраняет лучшие веса по Validation F1-macro."""
import argparse
import copy
import json
import platform
import uuid
from pathlib import Path
import pandas as pd
import torch
import torchvision
from torch.utils.data import DataLoader
from .config import load_config
from .constants import BASELINE_F1
from .dataset import DriverDataset
from .engine import train_one_epoch, validate
from .losses import create_loss
from .metrics import evaluate_model
from .models import create_model
from .splits import read_splits
from .tracking import Tracker
from .transforms import create_transforms
from .utils import seed_everything, select_device, atomic_save, rng_state, restore_rng


def resume_signature(config):
    c = copy.deepcopy(config)
    # Epoch limit, storage and tracker may change; scientific conditions must not.
    c['training'].pop('epochs', None)
    c['experiment'].pop('name', None)
    for key in ('output', 'tracking', 'inference'):
        c.pop(key, None)
    c['data'].pop('root', None)
    c['data'].pop('splits', None)
    c['data'].pop('archive_cache', None)
    return c


def train(config, resume=None):
    seed_everything(config['experiment']['seed'])
    device = select_device(config['training']['device'])
    data, t = config['data'], config['training']
    splits, metadata = read_splits(data['splits'], data['root'], data['strict_splits'])
    tr, ev = create_transforms(config['transforms'])
    loaders = {}
    # No test DataLoader is constructed; test images are never opened here.
    for name, transform in [('train', tr), ('val', ev)]:
        df = splits[name]
        if not all(Path(p).is_file() for p in df.image_path):
            raise FileNotFoundError('Run src.prepare_data before training')
        loaders[name] = DataLoader(DriverDataset(df, transform), batch_size=t['batch_size'],
                                  shuffle=name == 'train', num_workers=data['num_workers'],
                                  pin_memory=device.type == 'cuda')
    m = config['model']
    model = create_model(m['type'], m['reduction'], pretrained=m['pretrained'] and resume is None).to(device)
    criterion = create_loss(t)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t['learning_rate'], weight_decay=t['weight_decay'])
    # Preserve the shape check from the automatic experiment cell (eval mode, zero tensor).
    model.eval()
    with torch.no_grad():
        assert model(torch.zeros(2, 3, config['transforms']['height'], config['transforms']['width'], device=device)).shape == (2, 10)
    history, best_f1, start = [], -1.0, 1
    run_id = uuid.uuid4().hex
    best_state = None
    if resume:
        # Full checkpoints contain Python/NumPy RNG state. Load only your own trusted files.
        checkpoint = torch.load(resume, map_location='cpu', weights_only=False)
        if resume_signature(config) != resume_signature(checkpoint['config']) or metadata != checkpoint['split_metadata']:
            raise ValueError('Resume configuration or saved split hashes differ')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        history, best_f1, start = checkpoint['history'], checkpoint['best_f1'], checkpoint['epoch'] + 1
        best_state = checkpoint['best_model']
        run_id = checkpoint['run_id']
        restore_rng(checkpoint['rng'])
    result_dir = Path(config['output']['results']) / run_id
    result_dir.mkdir(parents=True, exist_ok=bool(resume))
    weights = Path(config['output']['weights'])
    weights.mkdir(parents=True, exist_ok=True)
    best_path = weights / f'{m["type"]}_{run_id}_best.pth'
    last_path = weights / f'{m["type"]}_{run_id}_last.pt'
    if best_state is not None:
        atomic_save(best_state, best_path)
    (result_dir / 'config.json').write_text(json.dumps(config, indent=2))
    (result_dir / 'splits.json').write_text(json.dumps(metadata, indent=2))
    (result_dir / 'environment.json').write_text(json.dumps(dict(python=platform.python_version(),
        torch=torch.__version__, torchvision=torchvision.__version__, device=str(device)), indent=2))
    tracker = None
    error = None
    try:
        tracker = Tracker(config, metadata)
        for epoch in range(start, t['epochs'] + 1):
            tr_metrics = train_one_epoch(model, loaders['train'], criterion, optimizer, device)
            va_metrics = validate(model, loaders['val'], criterion, device)
            history.append(dict(epoch=epoch, train_loss=tr_metrics[0], val_loss=va_metrics[0],
                                train_accuracy=tr_metrics[1], val_accuracy=va_metrics[1],
                                train_f1=tr_metrics[2], val_f1=va_metrics[2]))
            if va_metrics[2] > best_f1:
                best_f1 = va_metrics[2]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                atomic_save(best_state, best_path)
            pd.DataFrame(history).to_csv(result_dir / 'training_history.csv', index=False)
            atomic_save(dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                             best_model=best_state, best_f1=best_f1, history=history,
                             rng=rng_state(), config=config, split_metadata=metadata, run_id=run_id), last_path)
            tracker.epoch(epoch, tr_metrics, va_metrics)
            print(history[-1], flush=True)
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        summary, report, drivers, cm = evaluate_model(model, loaders['val'], splits['val'], device, result_dir)
        best_epoch = int(max(history, key=lambda row: row['val_f1'])['epoch'])
        summary.update(run_id=run_id, model_type=m['type'], best_epoch=best_epoch,
                       baseline_f1=BASELINE_F1, delta_f1=best_f1-BASELINE_F1,
                       weights=str(best_path), last_checkpoint=str(last_path))
        (result_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
        tracker.evaluation(report, drivers, cm, best_epoch)
        tracker.artifact('best_model', best_path)
        for path in sorted(result_dir.iterdir()):
            tracker.artifact(path.stem, path)
        return summary
    except BaseException as exc:
        error = exc
        raise
    finally:
        if tracker:
            tracker.close(error)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume', help='Trusted *_last.pt checkpoint; not a historical raw state_dict')
    args = parser.parse_args()
    print(json.dumps(train(load_config(args.config), args.resume), indent=2))


if __name__ == '__main__':
    main()
