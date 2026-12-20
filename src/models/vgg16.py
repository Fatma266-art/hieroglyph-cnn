import torch.nn as nn

def conv_block(i, o, n):
    layers = []
    for k in range(n):
        layers += [nn.Conv2d(i if k == 0 else o, o, 3, padding=1),
                   nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
    return layers + [nn.MaxPool2d(2)]

class VGG16(nn.Module):
    """VGG16 من الصفر: 13 conv layer (2-2-3-3-3). الدخل 1×64×64."""
    def __init__(self, num_classes, in_ch=1):
        super().__init__()
        cfg = [(in_ch, 64, 2), (64, 128, 2), (128, 256, 3), (256, 512, 3), (512, 512, 3)]
        self.features = nn.Sequential(*[l for c in cfg for l in conv_block(*c)])
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(512 * 2 * 2, 512), nn.ReLU(True),
            nn.Dropout(0.5), nn.Linear(512, num_classes))

    def forward(self, x): return self.classifier(self.features(x))
