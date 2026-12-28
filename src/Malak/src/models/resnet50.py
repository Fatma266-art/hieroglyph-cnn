import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50


def build_resnet50(num_classes, pretrained=True):
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
