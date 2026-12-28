import torch
from src.data import *
from src.utils import *
from src.models.vgg16 import VGG16

set_seed()
loaders, classes = get_loaders(batch_size=32, size=64)
model = VGG16(len(classes))
model.load_state_dict(torch.load("vgg16.pth", map_location="cpu"))
model.to(get_device())

res = evaluate(model, loaders["test"])
print("best test acc:", res["acc"])
