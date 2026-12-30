import torch.nn as nn
from torchvision.models import DenseNet121_Weights, densenet121


def build_densenet121(num_classes, in_channels=1, pretrained=False, drop_rate=0.0):
    if pretrained and in_channels != 3:
        raise ValueError("ImageNet weights require in_channels=3")

    weights = DenseNet121_Weights.DEFAULT if pretrained else None
    model = densenet121(weights=weights, drop_rate=drop_rate)

    if in_channels != 3:
        model.features.conv0 = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )

    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model
