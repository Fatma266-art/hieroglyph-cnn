"""Inception v3 للـ Transfer Learning.

ملاحظات مهمة:
1) الـ auxiliary classifier بيتشال (aux_logits=False)، لأن utils.train() بتعمل
   loss على out مباشرة، ولو الموديل رجّع (logits, aux_logits) في وضع train هتفشل.
2) transform_input=False لأن src/data.py بيعمل Normalize([0.5],[0.5])، وده نفس
   الـ scaling اللي أوزان Inception الأصلية (Google) متدربة عليه. لو سيبناها True
   torchvision هيحوّل الإدخال تاني ويبوّظ القيم.
3) الإدخال لازم 3 قنوات و size=299 (الحد الأدنى لـ Inception هو 75).
"""
import torch.nn as nn
from torchvision.models import Inception_V3_Weights, inception_v3

FINE_TUNE_BLOCKS = ("Mixed_7a", "Mixed_7b", "Mixed_7c")


def build_inception_v3(num_classes, dropout=0.5, pretrained=True, freeze_backbone=True):
    weights = Inception_V3_Weights.DEFAULT if pretrained else None
    model = inception_v3(weights=weights, aux_logits=True)

    model.transform_input = False
    model.aux_logits = False
    model.AuxLogits = None
    model.dropout = nn.Dropout(p=dropout)

    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False

    # الـ fc الجديدة trainable دايمًا (بتتعمل بعد التجميد)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def unfreeze_last_blocks(model, blocks=FINE_TUNE_BLOCKS):
    """Fine-tuning: فك تجميد آخر Inception blocks."""
    for name in blocks:
        for p in getattr(model, name).parameters():
            p.requires_grad = True
    return model
