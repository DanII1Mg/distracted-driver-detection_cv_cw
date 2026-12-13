"""	Загружает готовые веса и оценивает их на Validation или Test."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from .config import load_config
from .dataset import DriverDataset
from .metrics import evaluate_model
from .models import create_model
from .splits import read_splits
from .transforms import create_transforms
from .utils import select_device
from .tracking import log_evaluation


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--weights', required=True, help='Raw state_dict, including historical notebook .pth')
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--final-test', action='store_true', help='Explicitly unlock final test after model selection')
    p.add_argument('--output', required=True, help='New directory; existing results are not overwritten')
    args = p.parse_args()
    if args.split == 'test' and not args.final_test:
        p.error('Test is locked. Finish model selection on validation, then pass --final-test.')
    c = load_config(args.config)
    device = select_device(c['training']['device'])
    splits, metadata = read_splits(c['data']['splits'], c['data']['root'], c['data']['strict_splits'])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    m = c['model']
    model = create_model(m['type'], m['reduction'], pretrained=False).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True), strict=True)
    _, transform = create_transforms(c['transforms'])
    loader = DataLoader(DriverDataset(splits[args.split], transform), batch_size=c['training']['batch_size'],
                        shuffle=False, num_workers=c['data']['num_workers'], pin_memory=device.type=='cuda')
    summary, _, _, _ = evaluate_model(model, loader, splits[args.split], device, output, args.split)
    summary.update(weights=args.weights, config=c, split_metadata=metadata,
                   evaluated_at=datetime.now(timezone.utc).isoformat())
    (output / 'evaluation.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if c["tracking"]["enabled"]:
        print("ClearML:", log_evaluation(output))


if __name__ == '__main__':
    main()
