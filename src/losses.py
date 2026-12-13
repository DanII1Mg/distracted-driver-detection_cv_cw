"""Создаёт CrossEntropyLoss, которой пользуются обе модели."""
import torch.nn as nn


def create_loss(config):
    if config["loss"] != "cross_entropy":
        raise ValueError("Only cross_entropy is supported")
    return nn.CrossEntropyLoss()
