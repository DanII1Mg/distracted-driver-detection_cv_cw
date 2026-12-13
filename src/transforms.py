'''	Описывает подготовку картинки: размер 224 × 224, перевод в тензор и нормализация. 
При обучении добавляет случайный поворот и изменение яркости и контраста.'''
from torchvision import transforms


def create_transforms(config):
    size = (config['height'], config['width'])
    normalize = transforms.Normalize(mean=config['mean'], std=config['std'])
    # Исходный порядок и параметры аугментаций сохранены; отражение не применяется.
    train = transforms.Compose([
        transforms.Resize(size),
        transforms.RandomRotation(degrees=config['rotation']),
        transforms.ColorJitter(brightness=config['brightness'], contrast=config['contrast']),
        transforms.ToTensor(), normalize,
    ])
    evaluate = transforms.Compose([
        transforms.Resize(size), transforms.ToTensor(), normalize,
    ])
    return train, evaluate
