import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from ..constants import NUM_CLASSES
from .se import SEBlock


class AttentionBasicBlock(nn.Module):
    def __init__(self, original_block, attention):
        super().__init__()

        # Переиспользуем слои исходного блока вместе с их весами.
        self.conv1 = original_block.conv1
        self.bn1 = original_block.bn1
        self.relu = original_block.relu
        self.conv2 = original_block.conv2
        self.bn2 = original_block.bn2
        self.downsample = original_block.downsample
        self.attention = attention

    def forward(self, x):
        # Если форма меняется, приводим обходную ветку к форме основной.
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        # Вызов self.attention запускает forward из se.py.
        # SE меняет вклад каналов основной ветки, сохраняя её форму.
        out = self.attention(out)
        
        return self.relu(out + identity)


def create_model(model_type, reduction=16, pretrained=True):
    # Обе версии начинаются с обычной ResNet18.
    # При pretrained=True основа получает веса ImageNet.
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    
    # Новый классификатор получает 512 признаков и выдаёт 10 логитов.
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

    # Baseline сохраняет исходные блоки. Заменяем их только в версии SE.
    if model_type == "se_resnet18":
        # В каждой из четырёх стадий ResNet18 по два остаточных блока.
        for layer in (model.layer1, model.layer2, model.layer3, model.layer4):
            for index, block in enumerate(layer):
                
                # SE ставится после conv2 и получает столько же каналов.
                channels = block.conv2.out_channels
                attention = SEBlock(channels, reduction)
                
                # Заменяем блок на том же месте в стадии, сохраняя его слои.
                layer[index] = AttentionBasicBlock(block, attention)

        se_count = sum(isinstance(module, SEBlock) for module in model.modules())
        assert se_count == 8

    elif model_type != "baseline_resnet18":
        raise ValueError(f"Неизвестный тип модели: {model_type}")

    return model
