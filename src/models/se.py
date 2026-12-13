import torch.nn as nn


class SEBlock(nn.Module):
    # SE вычисляет коэффициенты по картам признаков текущего изображения.
    def __init__(self, channels, reduction=16):
        super().__init__()

        # channels — число карт в тензоре 
        # Например, для 64 каналов и reduction=16 скрытый слой имеет ширину 4.
        hidden = max(1, channels // reduction)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),  # C → hidden
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),  # hidden → C
            nn.Sigmoid(),  # Каждый коэффициент приводится к диапазону от 0 до 1.
        )

    def forward(self, x):
        # x — выход основной ветки после второй свёртки и BatchNorm.
        # Его форма [B, C, H, W], где B — число изображений в батче.

        # Squeeze. После пуллинга получаем [B, C, 1, 1].
        # flatten(1) даёт [B, C], сохраняя измерение батча.
        channel_averages = self.avg_pool(x).flatten(1)

        # Excitation. Для каждого изображения рассчитываем C коэффициентов.
        # Коэффициенты зависят от входа, а параметры Linear учатся при обучении.
        channel_weights = self.fc(channel_averages)

        # Возвращаем две оси размера 1. [B, C] → [B, C, 1, 1].
        channel_weights = channel_weights[:, :, None, None]

        # Используем исходный x с длинной стрелки. Форма выхода [B, C, H, W].
        return x * channel_weights
