import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from .se import SEBlock
from ..constants import NUM_CLASSES

class AttentionBasicBlock(nn.Module):
    def __init__(self, original_block, attention):
        super().__init__()
        self.conv1, self.bn1, self.relu = original_block.conv1, original_block.bn1, original_block.relu
        self.conv2, self.bn2 = original_block.conv2, original_block.bn2
        self.downsample = original_block.downsample
        self.attention = attention
        
    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.attention(self.bn2(self.conv2(out)))
        return self.relu(out + identity)

def create_model(model_type, reduction=16, pretrained=True):
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    
    if model_type == "se_resnet18":
        
        attention_class = SEBlock
        
        for layer in (model.layer1, model.layer2, model.layer3, model.layer4):
            for i, block in enumerate(layer):
                layer[i] = AttentionBasicBlock(block, attention_class(block.conv2.out_channels, reduction))
        assert sum(isinstance(m, attention_class) for m in model.modules()) == 8
    
    elif model_type != "baseline_resnet18":
        raise ValueError(f"Неизвестный тип модели: {model_type}")
    return model
