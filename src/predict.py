"""	Загружает веса и выдаёт предсказание для одной фотографии. Его используют и терминал, и FastAPI."""

import argparse
import json
import hashlib
from pathlib import Path
from urllib.parse import urlparse
from PIL import Image
import torch
from .config import load_config
from .constants import CLASS_NAMES
from .models import create_model
from .transforms import create_transforms
from .utils import select_device


def get_weights(config, weights=None):
    """Use local weights, or download the selected best.pth from a shared Drive link."""
    url = config.get('inference', {}).get('drive_url', '').strip()
    # A different link gets a different cache file, so runs cannot reuse old weights.
    version = hashlib.sha256(url.encode()).hexdigest()[:12]
    path = Path(weights) if weights else Path('weights') / f"{config['model']['type']}_{version}_best.pth"
    if path.is_file():
        return path
    if not url:
        raise FileNotFoundError('Provide --weights or set inference.drive_url in the YAML config.')
    if urlparse(url).hostname != 'drive.google.com':
        raise ValueError('inference.drive_url must be a Google Drive file link.')
    import gdown
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.download')
    try:
        result = gdown.download(url, str(temporary), fuzzy=True, use_cookies=False)
        if result is None:
            raise RuntimeError('Download failed. Check the Drive file link and sharing permissions.')
        # Reject error pages or incomplete files before placing them in the cache.
        torch.load(temporary, map_location='cpu', weights_only=True)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


class Predictor:
    def __init__(self, config, weights=None, device='cpu'):
        self.device = select_device(device)
        m = config['model']
        self.model = create_model(m['type'], m['reduction'], pretrained=False).to(self.device)
        self.model.load_state_dict(torch.load(get_weights(config, weights), map_location=self.device, weights_only=True), strict=True)
        self.model.eval()
        _, self.transform = create_transforms(config['transforms'])

    def predict(self, image):
        tensor = self.transform(image.convert('RGB')).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probabilities = self.model(tensor).softmax(1)[0].cpu().tolist()
        label = max(range(10), key=probabilities.__getitem__)
        return {'label': label, 'class_id': f'c{label}', 'class_name': CLASS_NAMES[f'c{label}'],
                'confidence': probabilities[label], 'probabilities': probabilities}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--weights', help='Optional local file; otherwise use inference.drive_url')
    p.add_argument('--image', required=True)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    predictor = Predictor(load_config(args.config), args.weights, args.device)
    with Image.open(args.image) as image:
        print(json.dumps(predictor.predict(image), indent=2))


if __name__ == '__main__':
    main()
