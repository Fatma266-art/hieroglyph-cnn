import torch.nn as nn


class BaselineCNN(nn.Module):
    def __init__(self, num_classes, in_channels=1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.output = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, num_classes),
        )

    def forward(self, images):
        return self.output(self.features(images))


def double_conv_block(in_channels, out_channels):
    return [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
    ]


class ImprovedCNN(nn.Module):
    def __init__(self, num_classes, in_channels=1, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            *double_conv_block(in_channels, 32),
            *double_conv_block(32, 64),
            *double_conv_block(64, 128),
        )
        self.output = nn.Sequential(
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128 * 4 * 4, num_classes),
        )

    def forward(self, images):
        return self.output(self.features(images))
